"""Dual-camera web service with fixed USB-port assignments.

The camera roles are bound to /dev/v4l/by-path symlinks, not /dev/videoN,
so Linux video-node renumbering cannot swap the ring and QR functions.
"""
import argparse
import logging
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string

import detector
import yolo

# Fixed physical USB-port assignments. Edit these two paths if cameras move.
# xhci-hcd.7.auto port -> original ring/Hough/YOLO camera
RING_CAMERA_DEVICE = (
    "/dev/v4l/by-path/"
    "platform-xhci-hcd.7.auto-usb-0:1:1.0-video-index0"
)
# fd880000.usb port -> QR camera
QR_CAMERA_DEVICE = (
    "/dev/v4l/by-path/"
    "platform-fd880000.usb-usb-0:1:1.0-video-index0"
)

RING_CAMERA_CONFIG = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 30,
    "jpeg_quality": 80,
    "hough_fps": 20,
    "yolo_fps": 4,
}
QR_CAMERA_CONFIG = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 30,
    "decode_fps": 8,
    "jpeg_quality": 80,
}

HOST = "0.0.0.0"
PORT = 5000
OPENCV_THREADS = 2
CPU_YOLO = {0, 1}
CPU_HOUGH = {2, 3}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dual_cam_demo")
app = Flask(__name__)


def _path_text(path):
    try:
        return os.path.realpath(path)
    except OSError:
        return path


class FixedCamera:
    """Read one fixed physical-port camera and retain only its newest frame."""

    def __init__(self, name, purpose, device, width, height, capture_fps):
        self.name = name
        self.purpose = purpose
        self.device = device
        self.width = width
        self.height = height
        self.capture_fps = capture_fps
        self.cap = None
        self.lock = threading.Lock()
        self.latest = None
        self.frame_id = 0
        self.frame_count = 0
        self.last_time = time.monotonic()
        self.measured_fps = 0.0
        self.negotiated_fps = 0.0
        self.negotiated_width = 0.0
        self.negotiated_height = 0.0
        self.reconnects = 0
        self.running = True
        self.open_error = ""
        self._validate_and_open()
        self.thread = threading.Thread(
            target=self._loop, daemon=True, name=name + "-camera"
        )
        self.thread.start()

    def _try_open(self):
        if not os.path.exists(self.device):
            self.open_error = "固定物理端口路径不存在: " + self.device
            return None
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            self.open_error = "固定物理端口无法打开，可能被占用: " + self.device
            return None
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.capture_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception as exc:
            log.warning("[%s] 设置摄像头参数时出现异常: %s", self.name, exc)
        self.negotiated_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.negotiated_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.negotiated_fps = cap.get(cv2.CAP_PROP_FPS)
        return cap

    def _validate_and_open(self):
        self.cap = self._try_open()
        if self.cap is None:
            log.error(
                "[%s] 用途=%s，固定物理端口打开失败：%s；不会自动切换摄像头",
                self.name,
                self.purpose,
                self.open_error,
            )
            return
        log.info(
            "[%s] 用途=%s，固定物理端口=%s，实际设备=%s，协商=%sx%s@%.1f FPS，请求=%d FPS",
            self.name,
            self.purpose,
            self.device,
            _path_text(self.device),
            self.negotiated_width,
            self.negotiated_height,
            self.negotiated_fps,
            self.capture_fps,
        )

    def _release_cap(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

    def _loop(self):
        fail = 0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1.0)
                self.cap = self._try_open()
                self.reconnects += 1
                continue
            ok, frame = self.cap.read()
            if not ok or frame is None:
                fail += 1
                if fail > 30:
                    log.warning(
                        "[%s] 连续读帧失败，重连固定物理端口 %s",
                        self.name,
                        self.device,
                    )
                    self._release_cap()
                    self.cap = self._try_open()
                    self.reconnects += 1
                    fail = 0
                time.sleep(0.01)
                continue
            fail = 0
            with self.lock:
                self.latest = frame
                self.frame_id += 1
                self.frame_count += 1
                now = time.monotonic()
                dt = now - self.last_time
                if dt >= 2.0:
                    self.measured_fps = self.frame_count / dt
                    self.frame_count = 0
                    self.last_time = now

    def get_frame(self):
        with self.lock:
            return self.frame_id, None if self.latest is None else self.latest.copy()

    def get_jpeg(self, quality=80):
        with self.lock:
            frame = None if self.latest is None else self.latest.copy()
        if frame is None:
            return None
        ok, buf = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        return buf.tobytes() if ok else None

    def status(self):
        with self.lock:
            has_frame = self.latest is not None
        return {
            "purpose": self.purpose,
            "device": self.device,
            "resolved_device": _path_text(self.device),
            "opened": bool(self.cap and self.cap.isOpened()),
            "has_frame": has_frame,
            "requested_capture_fps": self.capture_fps,
            "negotiated_fps": round(self.negotiated_fps, 1),
            "capture_fps": round(self.measured_fps, 1),
            "resolution": [int(self.negotiated_width), int(self.negotiated_height)],
            "reconnects": self.reconnects,
            "error": self.open_error,
        }

    def stop(self):
        self.running = False
        self._release_cap()


class ViewProcessor(threading.Thread):
    """Process newest camera frames at a bounded output/algorithm rate."""

    def __init__(self, name, camera, render_factory, target_fps, jpeg_quality, cpu_mask=None):
        super().__init__(daemon=True, name=name)
        self.name = name
        self.camera = camera
        self.render_factory = render_factory
        self.target_fps = max(1, target_fps)
        self.jpeg_quality = jpeg_quality
        self.cpu_mask = cpu_mask
        self.render = None
        self.error = ""
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.running = True
        self.jpeg = None
        self.ms = 0.0
        self.extra = {}
        self.frames = 0
        self.measured_fps = 0.0
        self.last_frame_id = -1
        self._t_last = time.monotonic()

    def _pin(self):
        if self.cpu_mask:
            try:
                os.sched_setaffinity(0, self.cpu_mask)
            except Exception as exc:
                log.warning("[%s] 绑核失败: %s", self.name, exc)

    def run(self):
        self._pin()
        try:
            self.render = self.render_factory()
        except Exception as exc:
            self.error = str(exc)
            log.exception("[%s] 初始化失败", self.name)
            self.ready.set()
            return
        self.ready.set()
        period = 1.0 / self.target_fps
        while self.running:
            t0 = time.perf_counter()
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == self.last_frame_id:
                time.sleep(0.002)
                continue
            self.last_frame_id = frame_id
            try:
                canvas, extra, ms = self.render(frame)
                ok, buf = cv2.imencode(
                    ".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
                )
                if not ok:
                    raise RuntimeError("JPEG编码失败")
            except Exception as exc:
                log.exception("[%s] 处理失败: %s", self.name, exc)
                time.sleep(0.05)
                continue
            with self.lock:
                self.jpeg = buf.tobytes()
                self.ms = ms
                self.extra = dict(extra)
                self.frames += 1
                now = time.monotonic()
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
                "target_fps": self.target_fps,
                "fps": round(self.measured_fps, 1),
                "ms": round(self.ms, 1),
                "extra": dict(self.extra),
                "error": self.error,
            }

    def stop(self):
        self.running = False


class QRState:
    def __init__(self):
        self.lock = threading.Lock()
        self.found = False
        self.decoded = False
        self.text = ""
        self.points = None
        self.decode_ms = 0.0
        self.decode_fps = 0.0
        self.last_decode_time = 0.0

    def update(self, found, text, points, elapsed_ms):
        with self.lock:
            self.found = bool(found)
            self.decoded = bool(text)
            self.text = text
            self.points = points
            self.decode_ms = elapsed_ms
            now = time.monotonic()
            if self.last_decode_time:
                dt = now - self.last_decode_time
                if dt > 0:
                    self.decode_fps = 1.0 / dt
            self.last_decode_time = now

    def snapshot(self):
        with self.lock:
            return {
                "found": self.found,
                "decoded": self.decoded,
                "text": self.text,
                "points": None if self.points is None else list(self.points),
                "decode_ms": self.decode_ms,
                "decode_fps": self.decode_fps,
            }


class QRDecoder(threading.Thread):
    """Decode QR at a bounded rate while the display refreshes separately."""

    def __init__(self, camera, state, target_fps, cpu_mask=None):
        super().__init__(daemon=True, name="qr-decoder")
        self.camera = camera
        self.state = state
        self.target_fps = max(1, target_fps)
        self.cpu_mask = cpu_mask
        self.running = True
        self.error = ""
        self.ready = threading.Event()
        self.last_frame_id = -1
        self.frames = 0
        self.measured_fps = 0.0
        self._t_last = time.monotonic()

    def _pin(self):
        if self.cpu_mask:
            try:
                os.sched_setaffinity(0, self.cpu_mask)
            except Exception as exc:
                log.warning("[%s] 绑核失败: %s", self.name, exc)

    def run(self):
        self._pin()
        detector_qr = cv2.QRCodeDetector()
        self.ready.set()
        period = 1.0 / self.target_fps
        while self.running:
            t0 = time.perf_counter()
            frame_id, frame = self.camera.get_frame()
            if frame is None or frame_id == self.last_frame_id:
                time.sleep(0.002)
                continue
            self.last_frame_id = frame_id
            try:
                text, points, _ = detector_qr.detectAndDecode(frame)
                found = points is not None and len(points) > 0
                pts = None
                if found:
                    pts = [(int(point[0]), int(point[1])) for point in points[0]]
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.state.update(found, text or "", pts, elapsed_ms)
                self.frames += 1
                now = time.monotonic()
                dt = now - self._t_last
                if dt >= 2.0:
                    self.measured_fps = self.frames / dt
                    self.frames = 0
                    self._t_last = now
            except Exception as exc:
                self.error = str(exc)
                log.exception("[qr_decoder] 处理失败: %s", self.error)
            time.sleep(max(0, period - (time.perf_counter() - t0)))

    def stats(self):
        state = self.state.snapshot()
        return {
            "alive": self.is_alive() and not self.error,
            "target_fps": self.target_fps,
            "fps": round(self.measured_fps, 1),
            "decode_ms": round(state["decode_ms"], 1),
            "extra": {
                "found": state["found"],
                "decoded": state["decoded"],
                "text": state["text"],
            },
            "error": self.error,
        }

    def stop(self):
        self.running = False


def make_hough_render():
    def render(frame):
        canvas, circles, ms = detector.process(frame)
        return canvas, {"circles": 0 if circles is None else int(len(circles))}, ms

    return render


def make_yolo_render():
    model = yolo.Yolo()

    def render(frame):
        canvas, dets, ms = model.process(frame)
        return canvas, {"dets": len(dets)}, ms

    return render


def make_qr_overlay_render(state):
    def render(frame):
        t0 = time.perf_counter()
        canvas = frame.copy()
        info = state.snapshot()
        points = info["points"]
        if points and len(points) >= 4:
            pts = np.array(points, dtype="int32").reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, (0, 255, 0), 2)
            shown = info["text"] if info["text"] else "QR detected"
            if not shown.isascii():
                shown = "QR detected"
            x, y = points[0]
            cv2.putText(
                canvas,
                shown[:45],
                (max(2, x), max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        status = "QR: " + ("DETECTED" if info["found"] else "NOT FOUND")
        cv2.putText(
            canvas,
            status,
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        return canvas, {
            "found": info["found"],
            "decoded": info["decoded"],
            "text": info["text"],
            "decode_fps": info["decode_fps"],
            "decode_ms": info["decode_ms"],
        }, ms

    return render


ring_camera = qr_camera = None
ring_hough = ring_yolo = qr_view = qr_decoder = None
qr_state = QRState()

INDEX_HTML = """
<!doctype html><html><head><meta charset="utf-8"><title>双摄像头检测</title>
<style>
body{font-family:Arial,"Microsoft YaHei",sans-serif;background:#111;color:#eee;margin:0;padding:14px}
h1{text-align:center;margin:0 0 14px}.layout{display:grid;grid-template-columns:1fr 1fr;gap:18px}.panel{background:#1d1d1d;padding:12px;border-radius:8px}h2{margin:0 0 8px;color:#5fd35f}h3{font-weight:normal;margin:12px 0 5px;color:#aaa}img{width:100%;max-width:640px;border:2px solid #555;display:block}.status{color:#ccc;white-space:pre-wrap;background:#111;padding:8px;margin-top:8px}@media(max-width:900px){.layout{grid-template-columns:1fr}}
</style></head><body><h1>双摄像头图传与识别</h1><div class="layout">
<div class="panel"><h2>原有圆环检测摄像头</h2><div>固定物理端口：{{ ring_device }}</div><h3>原始画面</h3><img src="/ring/video_feed">{{ ring_html|safe }}</div>
<div class="panel"><h2>二维码识别摄像头</h2><div>固定物理端口：{{ qr_device }}</div><h3>二维码识别画面</h3><img src="/qr/video_feed"><div id="qr-result" class="status">正在读取识别结果...</div></div>
</div><script>setInterval(()=>fetch('/qr/result').then(r=>r.json()).then(x=>{document.getElementById('qr-result').textContent='识别结果：'+(x.text||'未识别到二维码')+'\n状态：'+(x.found?'已定位':'未定位')+'\n二维码处理：'+x.decode_fps+' FPS\n解码耗时：'+x.decode_ms+' ms';}).catch(()=>{}),500);</script></body></html>
"""


def gen_mjpeg(get_jpeg, fps=30):
    while True:
        jpg = get_jpeg()
        if jpg is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(max(0, 1.0 / max(1, fps) - 0.005))


@app.route("/")
def index():
    ring_html = '<h3>Hough 调试</h3><img src="/ring/debug_feed">'
    ring_html += '<h3>YOLO 检测</h3><img src="/ring/yolo_feed">'
    return render_template_string(
        INDEX_HTML,
        ring_device=RING_CAMERA_DEVICE,
        qr_device=QR_CAMERA_DEVICE,
        ring_html=ring_html,
    )


@app.route("/health")
def health():
    return jsonify(
        ring_camera=ring_camera.status() if ring_camera else {},
        qr_camera=qr_camera.status() if qr_camera else {},
        hough=ring_hough.stats() if ring_hough else {},
        yolo=ring_yolo.stats() if ring_yolo else {},
        qr=qr_view.stats() if qr_view else {},
        qr_decoder=qr_decoder.stats() if qr_decoder else {},
    )


@app.route("/ring/video_feed")
def ring_feed():
    return Response(
        gen_mjpeg(
            lambda: ring_camera.get_jpeg(RING_CAMERA_CONFIG["jpeg_quality"]),
            RING_CAMERA_CONFIG["stream_fps"],
        ),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/ring/debug_feed")
def ring_debug_feed():
    return Response(
        gen_mjpeg(ring_hough.get_jpeg, RING_CAMERA_CONFIG["hough_fps"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/ring/yolo_feed")
def ring_yolo_feed():
    return Response(
        gen_mjpeg(ring_yolo.get_jpeg, RING_CAMERA_CONFIG["yolo_fps"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/qr/video_feed")
def qr_feed():
    return Response(
        gen_mjpeg(qr_view.get_jpeg, QR_CAMERA_CONFIG["stream_fps"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/qr/snapshot")
def qr_snapshot():
    jpg = qr_view.get_jpeg() if qr_view else None
    if jpg is None:
        return "no qr frame yet", 503
    return Response(jpg, mimetype="image/jpeg")


@app.route("/qr/result")
def qr_result():
    state = qr_state.snapshot()
    return jsonify(
        found=state["found"],
        decoded=state["decoded"],
        text=state["text"],
        decode_ms=round(state["decode_ms"], 1),
        decode_fps=round(state["decode_fps"], 1),
        device=QR_CAMERA_DEVICE,
        resolved_device=_path_text(QR_CAMERA_DEVICE),
    )


def parse_args():
    p = argparse.ArgumentParser(description="固定物理 USB 端口的双摄像头图传与识别")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--host", default=HOST)
    return p.parse_args()


def _stop_all():
    for processor in (ring_yolo, ring_hough, qr_view, qr_decoder):
        if processor is not None:
            processor.stop()
    for camera in (ring_camera, qr_camera):
        if camera is not None:
            camera.stop()


def main():
    global ring_camera, qr_camera, ring_hough, ring_yolo, qr_view, qr_decoder
    args = parse_args()
    ring_real = _path_text(RING_CAMERA_DEVICE)
    qr_real = _path_text(QR_CAMERA_DEVICE)
    if ring_real == qr_real:
        raise SystemExit("错误：RING_CAMERA_DEVICE 与 QR_CAMERA_DEVICE 指向同一个物理设备")
    cv2.setNumThreads(OPENCV_THREADS)
    log.info(
        "固定映射：ring_camera=%s -> 原有圆环/Hough/YOLO；qr_camera=%s -> 二维码识别",
        RING_CAMERA_DEVICE,
        QR_CAMERA_DEVICE,
    )
    ring_camera = FixedCamera(
        "ring_camera",
        "原有圆环/Hough/YOLO",
        RING_CAMERA_DEVICE,
        RING_CAMERA_CONFIG["width"],
        RING_CAMERA_CONFIG["height"],
        RING_CAMERA_CONFIG["capture_fps"],
    )
    qr_camera = FixedCamera(
        "qr_camera",
        "二维码识别",
        QR_CAMERA_DEVICE,
        QR_CAMERA_CONFIG["width"],
        QR_CAMERA_CONFIG["height"],
        QR_CAMERA_CONFIG["capture_fps"],
    )
    for camera, label in ((ring_camera, "ring_camera"), (qr_camera, "qr_camera")):
        for _ in range(100):
            if camera.latest is not None:
                break
            time.sleep(0.05)
        if camera.latest is None:
            _stop_all()
            raise SystemExit(
                "[%s] 5秒内未读到固定物理端口画面：%s；不会自动切换摄像头"
                % (label, camera.device)
            )

    qr_decoder = QRDecoder(qr_camera, qr_state, QR_CAMERA_CONFIG["decode_fps"], CPU_HOUGH)
    ring_yolo = ViewProcessor(
        "ring_yolo", ring_camera, make_yolo_render,
        RING_CAMERA_CONFIG["yolo_fps"], RING_CAMERA_CONFIG["jpeg_quality"], CPU_YOLO
    )
    ring_hough = ViewProcessor(
        "ring_hough", ring_camera, make_hough_render,
        RING_CAMERA_CONFIG["hough_fps"], RING_CAMERA_CONFIG["jpeg_quality"], CPU_HOUGH
    )
    qr_view = ViewProcessor(
        "qr_view", qr_camera, lambda: make_qr_overlay_render(qr_state),
        QR_CAMERA_CONFIG["stream_fps"], QR_CAMERA_CONFIG["jpeg_quality"], CPU_HOUGH
    )

    qr_decoder.start()
    if not qr_decoder.ready.wait(10):
        _stop_all()
        raise SystemExit("[qr_decoder] 初始化超时")
    ring_yolo.start()
    if not ring_yolo.ready.wait(60) or ring_yolo.error:
        _stop_all()
        raise SystemExit("[ring_yolo] 初始化失败：%s" % ring_yolo.error)
    ring_hough.start()
    qr_view.start()
    log.info(
        "运行参数：ring capture=%d/stream=%d/hough=%d/yolo=%d FPS；qr capture=%d/stream=%d/decode=%d FPS",
        RING_CAMERA_CONFIG["capture_fps"], RING_CAMERA_CONFIG["stream_fps"],
        RING_CAMERA_CONFIG["hough_fps"], RING_CAMERA_CONFIG["yolo_fps"],
        QR_CAMERA_CONFIG["capture_fps"], QR_CAMERA_CONFIG["stream_fps"],
        QR_CAMERA_CONFIG["decode_fps"],
    )
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        _stop_all()


if __name__ == "__main__":
    main()
