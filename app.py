"""局域网 USB 摄像头图传 (Flask + MJPEG)
工作目录: ~/cam_demo, 运行: .venv/bin/python app.py
PC 浏览器访问: http://192.168.11.62:5000/
三路流: /video_feed 原始画面, /debug_feed detector.py 的 Hough 5 格调试拼图,
        /yolo_feed yolo.py 的 YOLO26n onnx 检测画面 (纯 cv2.dnn).
--views both|yolo|hough 选择启用哪些调试图 (原始流始终开).
后续 OpenCV 调试: 改 detector.py / yolo.py 顶部参数, 或 frame_processor(frame).
"""
import argparse
import os
import threading
import time
import logging
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string

import camdev
import detector
import yolo

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cam_demo")

app = Flask(__name__)

# ---------------- 可调参数 (命令行覆盖) ----------------
CFG = {
    "cam": 3,          # 首选 /dev/video3; 编号会随 USB 重新枚举漂移,
                       # 打不开时按设备名自动换节点 (见 camdev.py)
    "width": 320,      # 与 MaixCAM 一致, detector 的 Hough 参数按 320x240 调好
    "height": 240,
    "fps": 20,
    "yolo_fps": 4,     # RK3566 上 320x320 YOLO 推理约 150-250ms/帧
    "jpeg_quality": 80,
    "port": 5000,
    "host": "0.0.0.0",
    "views": "both",
}

# ---------------- CPU 划分 ----------------
# 实测 (YOLO 视图约 4fps + Hough 视图 20fps 同时跑):
#   默认 4 线程不绑核      -> YOLO 14.0 fps, p95 96 ms
#   2 线程 + YOLO{0,1} Hough{2,3} -> YOLO 14.9 fps, p95 67 ms (采用)
#   1 线程 + 绑核          -> YOLO 12.9 fps
OPENCV_THREADS = 2
CPU_YOLO = {0, 1}
CPU_HOUGH = {2, 3}

# ---------------- 预留钩子: OpenCV 调试处理 ----------------
# 后续调试时只改这里, 比如:
#   cv2.rectangle(frame, (10,10), (200,200), (0,255,0), 2)
#   cv2.putText(frame, "debug", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
# 必须返回一帧 BGR image.
def frame_processor(frame):
    return frame


class Camera:
    def __init__(self, cam_ids, width, height, fps):
        # cam_ids: 候选节点列表 (camdev.candidates), 第一个是首选, 打不开就顺次试
        self.cam_ids = list(cam_ids) or ["/dev/video0"]
        self.cam_id = self.cam_ids[0]
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self.lock = threading.Lock()
        self.latest = None
        self.running = True
        self.frame_count = 0
        self.frame_id = 0        # 单调递增, 供处理线程判断是否是新帧
        self.last_time = time.time()
        self.measured_fps = 0.0
        self.reconnects = 0
        self._open()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _try_open(self, dev):
        """打开一个节点并设好参数; 打不开返回 None."""
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            cap.release()
            return None
        try:
            # 优先 V4L2 后端, MJPG 直通降低 CPU 和延迟
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception as e:
            log.warning("FOURCC MJPG 设置失败: %s", e)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # 缩短缓冲, 降低延迟
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _open(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        # 存在的节点优先 (设备号漂移/热插拔时, 别在废弃编号上白等)
        for dev in sorted(self.cam_ids, key=lambda d: not os.path.exists(d)):
            cap = self._try_open(dev)
            if cap is None:
                continue
            self.cap = cap
            if dev != self.cam_id:
                log.info("%s 打不开, 自动换用 %s", self.cam_id, dev)
            self.cam_id = dev
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            f = cap.get(cv2.CAP_PROP_FPS)
            log.info("摄像头打开: id=%s %sx%s @%s fps", self.cam_id, w, h, f)
            return
        log.error("摄像头打开失败: 已尝试 %s; 可用节点: %s",
                  ", ".join(self.cam_ids), camdev.describe())
        self.cap = None

    def _loop(self):
        fail = 0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1.0)
                self._open()
                self.reconnects += 1
                continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fail += 1
                if fail > 30:
                    log.warning("连续读帧失败, 重连摄像头...")
                    self._open()
                    self.reconnects += 1
                    fail = 0
                time.sleep(0.05)
                continue
            fail = 0
            if self.cam_ids[0] != self.cam_id:      # 读帧成功的节点固定为首选
                self.cam_ids.remove(self.cam_id)
                self.cam_ids.insert(0, self.cam_id)
            try:
                frame = frame_processor(frame)
            except Exception as e:
                log.exception("frame_processor 出错, 使用原帧: %s", e)
            with self.lock:
                self.latest = frame
                self.frame_id += 1
                self.frame_count += 1
                now = time.time()
                dt = now - self.last_time
                if dt >= 2.0:
                    self.measured_fps = self.frame_count / dt
                    self.frame_count = 0
                    self.last_time = now

    def get_frame(self):
        """返回 (frame_id, frame_copy); 还没有帧时返回 (-1, None)."""
        with self.lock:
            if self.latest is None:
                return -1, None
            return self.frame_id, self.latest.copy()

    def get_jpeg(self, quality=80):
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        return buf.tobytes()

    def stop(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


class ViewProcessor(threading.Thread):
    """独立视图线程: 取 Camera 最新原始帧 -> render -> 缓存编码好的 JPEG.

    采集线程只负责读帧, 算法与 JPEG 编码都在这里做 (编码结果缓存, 多个浏览器
    客户端共用一份, 不用每路重复编码). 线程起来后先绑核再调用 make_render(),
    这样 OpenCV 的并行线程池会建在指定核上; 目标帧率靠 sleep 节流.
    """

    def __init__(self, camera, view_name, make_render, target_fps, jpeg_quality, cpu_mask=None):
        super().__init__(daemon=True, name="view-" + view_name)
        self.camera = camera
        self.view_name = view_name
        self.make_render = make_render
        self.target_fps = max(1, target_fps)
        self.jpeg_quality = jpeg_quality
        self.cpu_mask = cpu_mask
        self.render = None
        self.error = False
        self.ready = threading.Event()      # 初始化完成 (成功或失败) 后置位
        self.lock = threading.Lock()
        self.running = True
        self.jpeg = None
        self.ms = 0.0
        self.extra = {}                     # 每视图自己的统计 (circles / dets)
        self.frames = 0
        self.measured_fps = 0.0
        self.last_frame_id = -1
        self._t_last = time.time()

    def _pin(self):
        if not self.cpu_mask:
            return
        try:
            os.sched_setaffinity(0, self.cpu_mask)
            log.info("[%s] 已绑定到 CPU%s", self.view_name, sorted(self.cpu_mask))
        except Exception as e:
            log.warning("[%s] 绑核失败 (%s), 继续不绑核运行", self.view_name, e)

    def run(self):
        self._pin()
        try:
            self.render = self.make_render()
        except Exception as e:
            self.error = True
            log.exception("[%s] 视图初始化失败, 该视图不可用: %s", self.view_name, e)
            self.ready.set()
            return
        self.ready.set()
        log.info("[%s] 视图就绪, 目标 %d fps", self.view_name, self.target_fps)
        period = 1.0 / self.target_fps
        while self.running:
            t0 = time.perf_counter()
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == self.last_frame_id:
                time.sleep(0.002)           # 没新帧就歇一下, 别空转
                continue
            self.last_frame_id = frame_id
            try:
                canvas, extra, ms = self.render(frame)
                ok, buf = cv2.imencode(".jpg", canvas,
                                       [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if not ok:
                    raise RuntimeError("JPEG 编码失败")
                jpg = buf.tobytes()
            except Exception as e:
                log.exception("[%s] 处理失败, 跳过该帧: %s", self.view_name, e)
                time.sleep(0.05)
                continue
            with self.lock:
                self.jpeg = jpg
                self.ms = ms
                self.extra = dict(extra)
                self.frames += 1
                now = time.time()
                dt = now - self._t_last
                if dt >= 2.0:
                    self.measured_fps = self.frames / dt
                    self.frames = 0
                    self._t_last = now
            time.sleep(max(0, period - (time.perf_counter() - t0)))

    def get_jpeg(self):
        with self.lock:
            return self.jpeg

    def stats(self):
        with self.lock:
            return {
                "alive": self.is_alive() and not self.error,
                "fps": round(self.measured_fps, 1),
                "ms": round(self.ms, 1),
                "extra": dict(self.extra),
            }

    def stop(self):
        self.running = False


def make_hough_render():
    """Hough 视图的 render 工厂 (在 Hough 视图线程里被调用)."""
    def render(frame):
        canvas, circles, ms = detector.process(frame)
        return canvas, {"circles": 0 if circles is None else int(len(circles))}, ms
    return render


def make_yolo_render():
    """YOLO 视图的 render 工厂: 模型在线程里(绑核后)加载, 让 cv2 线程池落在指定核上."""
    model = yolo.Yolo()
    def render(frame):
        canvas, dets, ms = model.process(frame)
        return canvas, {"dets": len(dets)}, ms
    return render


cam: Camera = None
proc: ViewProcessor = None         # Hough 调试图 (/debug_feed)
yolo_proc: ViewProcessor = None    # YOLO 检测图 (/yolo_feed)
VIEWS = set()                      # 实际启用的视图名, main() 里按 --views 填


def view_enabled(name):
    return name in VIEWS


def view_running(name):
    """返回已启用且初始化没失败的视图线程, 否则 None."""
    p = {"hough": proc, "yolo": yolo_proc}.get(name)
    if p is None or p.error:
        return None
    return p

INDEX_HTML = """
<!doctype html><html><head><meta charset="utf-8"><title>cam_demo 图传 + 检测</title>
<style>
body{font-family:monospace;background:#111;color:#0f0;text-align:center;margin:0;padding:8px}
img{border:2px solid #0f0;max-width:100%;display:block;margin:0 auto}
.row{display:flex;gap:12px;justify-content:center;align-items:flex-start;flex-wrap:wrap}
.col{flex:1 1 320px;max-width:520px}
h2{margin:8px 0}h3{margin:6px 0;font-weight:normal}
</style>
</head><body>
<h2>cam_demo USB 图传 (MJPEG)</h2>
<div class="row">{{ cols|safe }}</div>
<p>{{ links|safe }}</p>
<p id="s">loading...</p>
<script>setInterval(()=>fetch('/health').then(r=>r.json()).then(j=>{document.getElementById('s').innerText=JSON.stringify(j)}),2000)</script>
</body></html>
"""

@app.route("/")
def index():
    cols = [("原始画面 /video_feed", "/video_feed")]
    if view_enabled("hough"):
        cols.append(("Hough 调试 /debug_feed", "/debug_feed"))
    if view_enabled("yolo"):
        cols.append(("YOLO 检测 /yolo_feed", "/yolo_feed"))
    col_html = "".join('<div class="col"><h3>%s</h3><img src="%s" /></div>' % c for c in cols)
    snaps = [("snapshot 单帧", "/snapshot")]
    if view_enabled("hough"):
        snaps.append(("debug_snapshot", "/debug_snapshot"))
    if view_enabled("yolo"):
        snaps.append(("yolo_snapshot", "/yolo_snapshot"))
    snaps.append(("health", "/health"))
    link_html = " | ".join('<a href="%s" style="color:#0f0">%s</a>' % (u, t) for t, u in snaps)
    return render_template_string(INDEX_HTML, cols=col_html, links=link_html)

@app.route("/health")
def health():
    opened = bool(cam and cam.cap and cam.cap.isOpened())
    has_frame = bool(cam and cam.latest is not None)
    empty = {"alive": False, "fps": 0, "ms": 0, "extra": {}}
    p = proc.stats() if proc else empty
    y = yolo_proc.stats() if yolo_proc else empty
    return jsonify(ok=opened and has_frame, cam_opened=opened, has_frame=has_frame,
                   cam_id=CFG["cam"], cam_node=cam.cam_id if cam else None,
                   width=CFG["width"], height=CFG["height"],
                   target_fps=CFG["fps"], measured_fps=round(cam.measured_fps, 1) if cam else 0,
                   reconnects=cam.reconnects if cam else 0,
                   views=",".join(sorted(VIEWS)),
                   proc_alive=p["alive"], proc_fps=p["fps"], proc_ms=p["ms"],
                   circles=p["extra"].get("circles", 0),
                   yolo_alive=y["alive"], yolo_fps=y["fps"], yolo_ms=y["ms"],
                   yolo_dets=y["extra"].get("dets", 0))

@app.route("/snapshot")
def snapshot():
    jpg = cam.get_jpeg(CFG["jpeg_quality"]) if cam else None
    if jpg is None:
        return "no frame yet", 503
    return Response(jpg, mimetype="image/jpeg")

@app.route("/debug_snapshot")
def debug_snapshot():
    view = view_running("hough")
    if view is None:
        return "hough view disabled", 503
    jpg = view.get_jpeg()
    if jpg is None:
        return "no debug frame yet", 503
    return Response(jpg, mimetype="image/jpeg")

@app.route("/yolo_snapshot")
def yolo_snapshot():
    view = view_running("yolo")
    if view is None:
        return "yolo view disabled", 503
    jpg = view.get_jpeg()
    if jpg is None:
        return "no yolo frame yet", 503
    return Response(jpg, mimetype="image/jpeg")


def gen_mjpeg(get_jpeg):
    while True:
        jpg = get_jpeg()
        if jpg is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        # 按目标 fps 节流, 避免 busy loop
        time.sleep(max(0, 1.0 / max(1, CFG["fps"]) - 0.005))

@app.route("/video_feed")
def video_feed():
    return Response(gen_mjpeg(lambda: cam.get_jpeg(CFG["jpeg_quality"]) if cam else None),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/debug_feed")
def debug_feed():
    view = view_running("hough")
    if view is None:
        return "hough view disabled", 503
    # 调试图的 JPEG 已在视图线程里编码好, 这里直接转发
    return Response(gen_mjpeg(view.get_jpeg),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/yolo_feed")
def yolo_feed():
    view = view_running("yolo")
    if view is None:
        return "yolo view disabled", 503
    return Response(gen_mjpeg(view.get_jpeg),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


def parse_args():
    p = argparse.ArgumentParser(description="cam_demo 局域网图传")
    p.add_argument("--cam", type=int, default=3,
                   help="首选设备号 (不存在时自动按设备名找 USB 摄像头)")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--jpeg-quality", type=int, default=80)
    p.add_argument("--views", choices=("both", "yolo", "hough"), default="both",
                   help="启用哪些调试图 (原始流始终开启)")
    return p.parse_args()

def main():
    global cam, proc, yolo_proc
    a = parse_args()
    CFG.update(cam=a.cam, width=a.width, height=a.height, fps=a.fps,
               port=a.port, host=a.host, jpeg_quality=a.jpeg_quality, views=a.views)
    VIEWS.clear()
    VIEWS.update(("hough", "yolo") if a.views == "both" else (a.views,))
    log.info("配置: %s | 视图: %s", CFG, sorted(VIEWS))
    # 绑核 + 限制 OpenCV 并行线程数: 实测比默认 4 线程不绑核更稳 (YOLO p95 96ms -> 67ms)
    cv2.setNumThreads(OPENCV_THREADS)
    log.info("OpenCV 线程数: %d, YOLO->CPU%s, Hough->CPU%s",
             OPENCV_THREADS, sorted(CPU_YOLO), sorted(CPU_HOUGH))
    cam_ids = camdev.candidates(a.cam)
    cam = Camera(cam_ids, a.width, a.height, a.fps)
    # 等一帧, 提前暴露摄像头问题
    for _ in range(100):
        if cam.latest is not None:
            break
        time.sleep(0.05)
    if cam.latest is None:
        log.warning("10s 内未读到帧, 请检查 %s 是否被占用或设备号不对 (可用节点: %s)",
                    cam.cam_id, camdev.describe())
    # 先启动 YOLO 视图: 让 OpenCV 线程池建在 CPU_YOLO 上, 再起 Hough 视图
    if view_enabled("yolo"):
        yolo_proc = ViewProcessor(cam, "yolo", make_yolo_render, CFG["yolo_fps"],
                                  CFG["jpeg_quality"], CPU_YOLO)
        yolo_proc.start()
        if not yolo_proc.ready.wait(60):
            log.warning("YOLO 视图 60s 内未完成初始化")
    if view_enabled("hough"):
        proc = ViewProcessor(cam, "hough", make_hough_render, CFG["fps"],
                             CFG["jpeg_quality"], CPU_HOUGH)
        proc.start()
    try:
        app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)
    finally:
        for view in (proc, yolo_proc):
            if view is not None:
                view.stop()
        cam.stop()

if __name__ == "__main__":
    main()
