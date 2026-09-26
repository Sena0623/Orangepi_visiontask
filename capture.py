"""cam_demo 数据集采集工具 (独立功能, 不影响原圆环识别/YOLO 图传)

用途: 用同一颗 USB 摄像头实拍采数, 供 PC 上标注并训练新的 YOLO 模型.
运行: ./capture.sh   然后 PC 浏览器打开 http://<PI_IP>:5001/

与 app.py 正式运行配置逐项对齐 (存盘对象就是 cap.read() 的原始帧):
    摄像头节点自动识别 (camdev.py; 编号会随 USB 重新枚举漂移), 320x240, MJPG, cv2.CAP_V4L2 (失败回退默认后端), BUFFERSIZE=1,
    auto_exposure=3 (自动曝光, 与 app.py 一样不做任何曝光控制)
存盘图像不做缩放 / 不做裁剪 / 不叠加任何检测框或文字, 与 yolo.py 运行时
拿到的输入帧同源 (yolo.py 再自己 letterbox 到 128x128, pad 114).

默认 --save-format raw: 直存摄像头原始 MJPG 字节, 零二次编码且体积最小
(实测 14.2 KB/帧 vs q95 重编码 18.0 KB/帧); q95|png 仅作逃生开关.

注意: UVC 摄像头同一时刻只能被一个进程占用, 采集时请先停掉 app.py.
"""
import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request, send_file

import camdev

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("capture")

app = Flask(__name__)

HERE = os.path.dirname(os.path.abspath(__file__))
SESSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
OVERSAT_LEVEL = 250          # 单通道 >= 该值算过曝 (与实测口径一致)
PREVIEW_QUALITY = 80         # 只影响浏览器预览流, 与存盘质量无关
MIN_FREE_MB = 100            # 剩余空间低于该值拒绝采集

CFG = {
    "cam": 3,          # 首选 /dev/video3, 打不开时按设备名自动换 (见 camdev.py)
    "width": 320,
    "height": 240,
    "port": 5001,
    "host": "0.0.0.0",
    "dir": os.path.join(HERE, "datasets"),
    "save_format": "raw",    # raw | q95 | png
    "jpeg_quality": 95,      # 仅 q95 (以及 raw 回退) 使用
    "preview_fps": 15,
    "burst_interval": 1.0,   # 秒
    "burst_max": 0,          # 连拍上限, 0 = 不限
}


# ---------------- V4L2 小工具 ----------------
def dev_path():
    """当前使用的节点: 优先相机已打开的那个, 否则按设备名自动解析."""
    if cam is not None and getattr(cam, "dev", ""):
        return cam.dev
    return camdev.resolve(CFG["cam"])


def run_cmd(args, timeout=5):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           timeout=timeout)
        return p.returncode, p.stdout.decode("utf-8", "replace").strip()
    except Exception as e:
        return -1, str(e)


def device_holders(path):
    """扫描 /proc/*/fd, 返回持有该设备节点的 [{pid, comm}] (不依赖 fuser)."""
    out = []
    try:
        want = os.path.realpath(path)
    except OSError:
        return out
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        fddir = "/proc/%s/fd" % pid
        try:
            fds = os.listdir(fddir)
        except OSError:
            continue
        hit = False
        for fd in fds:
            try:
                target = os.readlink(os.path.join(fddir, fd))
            except OSError:
                continue
            if target == path or os.path.realpath(target) == want:
                hit = True
                break
        if not hit:
            continue
        try:
            with open("/proc/%s/comm" % pid) as f:
                comm = f.read().strip()
        except OSError:
            comm = "?"
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
        except OSError:
            cmd = ""
        out.append({"pid": int(pid), "comm": comm, "cmd": cmd})
    out.sort(key=lambda h: h["pid"])
    return out


# 图传 app.py 的停止方式 (占用提示里直接给出, 免得猜)
STOP_HINT = ("停法: pkill -f '\\.venv/bin/python app\\.py' 或到运行终端按 Ctrl+C;"
             " 停掉后本工具会自动接管")


def holders_text(holders):
    """把占用者列成 pid(命令行) —— 一眼能看出是不是 app.py."""
    out = []
    for h in holders:
        what = h.get("cmd") or h.get("comm") or "?"
        if len(what) > 64:
            what = what[:61] + "..."
        out.append("pid=%d(%s)" % (h["pid"], what))
    return ", ".join(out)


def set_auto_exposure(path):
    """开流前把曝光拉回自动 (这颗模组只在开流瞬间生效, 所以必须先设)."""
    rc, out = run_cmd(["v4l2-ctl", "-d", path, "-c", "auto_exposure=3"])
    if rc != 0:
        log.warning("v4l2-ctl 设置 auto_exposure=3 失败: %s", out)
        return False
    return True


def get_ctrls(path):
    rc, out = run_cmd(["v4l2-ctl", "-d", path, "--get-ctrl=auto_exposure,gain"])
    res = {}
    if rc != 0:
        return res
    for line in out.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            res[k.strip()] = v.strip()
    return res


def list_ctrls(path):
    """`v4l2-ctl -l` 原文, 作为本次采集的相机参数快照写进 meta.json."""
    rc, out = run_cmd(["v4l2-ctl", "-d", path, "-l"], timeout=8)
    return out if rc == 0 else ""


def describe_device(path):
    """打不开的设备节点给一句人话诊断 (依据 v4l2-ctl --info 的 Device Caps)."""
    if not os.path.exists(path):
        return "设备不存在: 设备号不对? 用 v4l2-ctl --list-devices 看有哪些节点"
    rc, out = run_cmd(["v4l2-ctl", "-d", path, "--info"], timeout=6)
    if rc != 0:
        first = out.splitlines()[0] if out else "无输出"
        return "打不开, 且 v4l2-ctl --info 也失败: %s (权限不足需加入 video 组)" % first
    caps = out.split("Device Caps", 1)[-1].split("Media Driver Info", 1)[0]
    if "Video Capture" not in caps:
        kind = "Metadata Capture (元数据)" if "Metadata Capture" in caps else "非采集"
        return ("该节点是 %s 节点, 不能采集, 请换设备号"
                " (能采集的节点 Device Caps 里带 'Video Capture')" % kind)
    return "设备支持采集但仍打不开: 通常是被占用或权限不足"


def by_id_links(path):
    links = []
    base = "/dev/v4l/by-id"
    try:
        want = os.path.realpath(path)
        for name in sorted(os.listdir(base)):
            p = os.path.join(base, name)
            if os.path.realpath(p) == want:
                links.append(p)
    except OSError:
        pass
    return links


# ---------------- 摄像头 ----------------
def raw_bytes_from(arr, height):
    """把 V4L2 后端返回的原始 MJPG 缓冲切成干净 JPEG 字节; 不是原始缓冲则 None."""
    if arr.ndim == 3 and arr.shape[0] == height:
        return None                      # 这是已解码的 BGR 帧
    data = np.ascontiguousarray(arr).reshape(-1).tobytes()
    if not data.startswith(b"\xff\xd8\xff"):
        return None
    eoi = data.rfind(b"\xff\xd9")        # 实测尾部有 4-7 字节填充, 必须截到 EOI
    if eoi < 0:
        return None
    return data[:eoi + 2]


class Camera:
    def __init__(self, cam_ids, width, height, save_format):
        # cam_ids: 候选节点列表 (camdev.candidates), 第一个是首选, 打不开就顺次试
        self.cam_ids = list(cam_ids) or ["/dev/video0"]
        self.cam_id = self.cam_ids[0]
        self.width = width
        self.height = height
        self.save_format = save_format
        self.dev = self.cam_id
        self.cap = None
        self.lock = threading.Lock()
        self.latest_bgr = None
        self.latest_raw = None
        self.frame_id = 0
        self.measured_fps = 0.0
        self.reconnects = 0
        self.read_fail = 0
        self.negotiated_fps = 0.0
        self.opened = False
        self.holder = []
        self.last_error = ""
        self.running = True
        self.frames = 0
        self._t_last = time.time()
        self._warned_no_raw = False
        self._logged_error = None
        self._retry_wait = 1.0
        self._logged_fps_note = False
        self._open()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="cam-read")
        self.thread.start()

    def _open(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        # 存在的节点优先 (设备号漂移/热插拔时, 别在废弃编号上白等)
        for dev in sorted(self.cam_ids, key=lambda d: not os.path.exists(d)):
            cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap = cv2.VideoCapture(dev)
            if not cap.isOpened():
                cap.release()
                continue
            self.opened = True
            self.dev = dev
            self.cam_id = dev
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if self.save_format == "raw":
                    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)   # 不做解码, 直接拿 MJPG 字节
            except Exception as e:
                log.warning("摄像头参数设置失败: %s", e)
            w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            self.negotiated_fps = cap.get(cv2.CAP_PROP_FPS)
            recovering = self._logged_error is not None
            self.holder = []
            self.last_error = ""
            self._logged_error = None
            self._retry_wait = 1.0
            self.cap = cap
            if recovering:
                log.info("摄像头已恢复: %s %sx%s @%s fps (重新协商)",
                         self.dev, w, h, self.negotiated_fps)
            else:
                log.info("摄像头打开: %s %sx%s @%s fps | MJPG | 存盘=%s",
                         self.dev, w, h, self.negotiated_fps, self.save_format)
            if not self._logged_fps_note:
                self._logged_fps_note = True
                log.info("设备协商帧率由 UVC 固件决定 (320x240 MJPG 只有 120fps 一档),"
                         " 与 app.py 线上运行一致, 不影响采集")
            return
        self._report_open_failure()

    def _report_open_failure(self):
        """所有候选都打不开: 逐节点给出人话诊断 (设备不存在 / 被占用 / 是元数据节点)."""
        self.opened = False
        parts, holders = [], []
        for dev in self.cam_ids:
            held = device_holders(dev) if os.path.exists(dev) else []
            if held:
                parts.append("%s 被 %s 占用" % (dev, holders_text(held)))
                holders = holders or held
            else:
                parts.append("%s: %s" % (dev, describe_device(dev)))
        self.holder = holders
        self.last_error = "; ".join(parts) + (("; " + STOP_HINT) if holders else "")
        if self.last_error != self._logged_error:      # 同样的原因只报一次, 避免刷屏
            self._logged_error = self.last_error
            log.error("摄像头打开失败: %s", self.last_error)
        else:
            log.debug("摄像头打开失败(原因未变): %s", self.last_error)

    def _loop(self):
        fail = 0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                # 打不开时退避重试 (1s -> 最多 10s), 打开后立刻恢复 1s
                time.sleep(self._retry_wait)
                self._open()
                self.reconnects += 1
                if not self.opened:
                    self._retry_wait = min(self._retry_wait * 2.0, 10.0)
                continue
            ok, arr = self.cap.read()
            if not ok or arr is None:
                fail += 1
                self.read_fail += 1
                if fail == 30:
                    log.warning("连续读帧失败 %d 次, 重连摄像头...", fail)
                    self._open()
                    self.reconnects += 1
                    fail = 0
                time.sleep(0.05)
                continue
            fail = 0
            if self.cam_ids[0] != self.cam_id:     # 读帧成功的节点固定为首选
                self.cam_ids.remove(self.cam_id)
                self.cam_ids.insert(0, self.cam_id)
            raw = None
            bgr = None
            if self.save_format == "raw":
                cand = raw_bytes_from(arr, self.height)
                if cand is not None:
                    dec = cv2.imdecode(np.frombuffer(cand, np.uint8), cv2.IMREAD_COLOR)
                    if dec is not None:
                        raw, bgr = cand, dec
                elif not self._warned_no_raw:
                    self._warned_no_raw = True
                    log.warning("后端未返回原始 MJPG 字节 (收到 %s), raw 模式将回退为 q95 重编码",
                                arr.shape)
                    bgr = arr
            else:
                bgr = arr
            if bgr is None:
                continue
            with self.lock:
                self.latest_bgr = bgr
                self.latest_raw = raw
                self.frame_id += 1
                self.frames += 1
                now = time.time()
                dt = now - self._t_last
                if dt >= 2.0:
                    self.measured_fps = self.frames / dt
                    self.frames = 0
                    self._t_last = now

    def get_snapshot(self):
        """返回 (frame_id, bgr 副本, raw 字节); 还没有帧时 (0, None, None)."""
        with self.lock:
            bgr = None if self.latest_bgr is None else self.latest_bgr.copy()
            return self.frame_id, bgr, self.latest_raw

    def stop(self):
        self.running = False
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


# ---------------- 会话 (datasets/<name>/images/NNNNNN.jpg) ----------------
class Session:
    def __init__(self, root, name, meta_extra):
        self.name = name
        self.dir = os.path.join(root, name)
        self.img_dir = os.path.join(self.dir, "images")
        self.meta_path = os.path.join(self.dir, "meta.json")
        os.makedirs(self.img_dir, exist_ok=True)
        self.count = 0
        for fn in os.listdir(self.img_dir):      # 同名会话复用时接着编号, 不覆盖
            if fn.endswith((".jpg", ".png")):
                self.count += 1
        self.meta = {
            "session": name,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "images": 0,
            "save_format": CFG["save_format"],
            "jpeg_quality": CFG["jpeg_quality"] if CFG["save_format"] == "q95" else None,
            "width": CFG["width"],
            "height": CFG["height"],
            "device_node": meta_extra.get("device_node"),
            "device_by_id": meta_extra.get("device_by_id"),
            "fourcc": "MJPG",
            "negotiated_fps": meta_extra.get("negotiated_fps"),
            "auto_exposure": meta_extra.get("auto_exposure"),
            "gain": meta_extra.get("gain"),
            "v4l2_controls": meta_extra.get("v4l2_controls"),
            "note": ("图像为 cap.read() 原始 320x240 帧, 未缩放/未裁剪/未叠加; "
                     "训练建议 imgsz=128 且 letterbox pad=114 (与 yolo.py 部署一致)"),
        }
        self._write_meta()

    def _write_meta(self):
        self.meta["images"] = self.count
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.meta_path)

    def save(self, data, used_format):
        fmt = "png" if used_format == "png" else "jpg"
        path = os.path.join(self.img_dir, "%06d.%s" % (self.count + 1, fmt))
        with open(path, "wb") as f:
            f.write(data)
        self.count += 1
        self._write_meta()
        return path


SESSION = None
SESSION_LOCK = threading.Lock()
CAP_LOCK = threading.Lock()
BURST = {"on": False, "done": 0}
BURST_LOCK = threading.Lock()
PREVIEW = {"jpeg": None, "brightness": 0.0, "oversat": 0.0, "fps": 0.0, "frame_id": 0}
PREVIEW_LOCK = threading.Lock()
CTRLS = {"auto_exposure": None, "gain": None}


def session_meta_extra():
    c = get_ctrls(dev_path())
    return {
        "device_node": dev_path(),
        "device_by_id": ", ".join(by_id_links(dev_path())) or None,
        "negotiated_fps": round(cam.negotiated_fps, 2) if cam else None,
        "auto_exposure": c.get("auto_exposure"),
        "gain": c.get("gain"),
        "v4l2_controls": list_ctrls(dev_path()),
    }


def new_session(name=None):
    global SESSION
    name = (name or time.strftime("%Y%m%d-%H%M%S")).strip()
    if not SESSION_RE.match(name):
        return None, "会话名只能包含字母/数字/._- (最长 64)"
    path = os.path.join(CFG["dir"], name)
    if os.path.exists(os.path.join(path, "meta.json")):
        return None, "会话已存在: %s (换一个名字或在页面新开一个)" % name
    with SESSION_LOCK:
        SESSION = Session(CFG["dir"], name, session_meta_extra())
        log.info("新会话: %s (%s)", SESSION.dir, SESSION.count)
        return SESSION, None


def encode_bgr(bgr, fmt):
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr)
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, CFG["jpeg_quality"]])
    if not ok:
        return None
    return buf.tobytes()


def do_capture(reason="manual"):
    """按当前存盘格式落一帧; 返回结果字典 (供页面/连拍线程共用)."""
    with CAP_LOCK:
        with SESSION_LOCK:
            session = SESSION
        if session is None:
            return {"ok": False, "error": "还没有会话"}
        if cam is None or cam.latest_bgr is None:
            return {"ok": False, "error": cam.last_error if cam else "摄像头未就绪"}
        try:
            free_mb = shutil.disk_usage(CFG["dir"]).free // (1024 * 1024)
        except OSError:
            free_mb = 1 << 30
        if free_mb < MIN_FREE_MB:
            return {"ok": False, "error": "剩余空间不足 (%d MB), 已停止采集" % free_mb}
        fid, bgr, raw = cam.get_snapshot()
        fmt = CFG["save_format"]
        used = fmt
        data = None
        if fmt == "raw":
            data = raw
            if data is None:                 # 后端没给原始字节/解码失败 -> 回退, 不丢这次采集
                data = encode_bgr(bgr, "q95")
                used = "q95-fallback"
                cam.last_error = "raw 直存不可用, 本次回退 q95 重编码"
        else:
            data = encode_bgr(bgr, fmt)
        if not data:
            return {"ok": False, "error": "编码失败"}
        try:
            path = session.save(data, used)
        except OSError as e:
            cam.last_error = "写盘失败: %s" % e
            log.error("写盘失败: %s", e)
            return {"ok": False, "error": "写盘失败: %s" % e}
        return {"ok": True, "count": session.count, "session": session.name,
                "file": os.path.relpath(path, session.dir), "format": used,
                "bytes": len(data), "frame_id": fid, "reason": reason}


# ---------------- 后台线程 ----------------
def ctrl_loop():
    """每 2s 刷新一次相机控制项 (只读, 对正在推流的持有者无影响)."""
    while True:
        c = get_ctrls(dev_path())
        if c:
            CTRLS.update(c)
        time.sleep(2.0)


def preview_loop():
    period = 1.0 / max(1, CFG["preview_fps"])
    n = 0
    t_last = time.time()
    while True:
        t0 = time.perf_counter()
        _, bgr, _ = cam.get_snapshot()
        if bgr is not None:
            brightness = float(bgr.mean())
            oversat = float((bgr >= OVERSAT_LEVEL).mean() * 100.0)
            canvas = bgr.copy()
            cv2.putText(canvas, "#%06d lum=%.1f over=%.1f%%" % (cam.frame_id, brightness, oversat),
                        (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
            if ok:
                with PREVIEW_LOCK:
                    PREVIEW["jpeg"] = buf.tobytes()
                    PREVIEW["brightness"] = round(brightness, 1)
                    PREVIEW["oversat"] = round(oversat, 2)
                    PREVIEW["frame_id"] = cam.frame_id
                    n += 1
                    dt = time.time() - t_last
                    if dt >= 2.0:
                        PREVIEW["fps"] = round(n / dt, 1)
                        n = 0
                        t_last = time.time()
        time.sleep(max(0, period - (time.perf_counter() - t0)))


def burst_loop():
    last = 0.0
    while True:
        with BURST_LOCK:
            on, interval, maxn = BURST["on"], CFG["burst_interval"], CFG["burst_max"]
        if not on:
            last = 0.0
            time.sleep(0.1)
            continue
        if last == 0.0 or time.time() - last >= interval:
            r = do_capture("burst")
            last = time.time()
            with BURST_LOCK:
                if r.get("ok"):
                    BURST["done"] += 1
                    if maxn and BURST["done"] >= maxn:
                        BURST["on"] = False
                        log.info("[burst] 达到 --burst-max=%d, 自动停止", maxn)
                else:
                    log.warning("[burst] 采集失败: %s", r.get("error"))
        time.sleep(0.05)


# ---------------- 页面 ----------------
INDEX_HTML = """
<!doctype html><html><head><meta charset="utf-8"><title>cam_demo 数据集采集</title>
<style>
body{font-family:monospace;background:#111;color:#0f0;text-align:center;margin:0;padding:8px}
img{border:2px solid #0f0;max-width:100%;display:block;margin:0 auto}
.row{display:flex;gap:12px;justify-content:center;align-items:flex-start;flex-wrap:wrap}
.col{flex:1 1 340px;max-width:560px;text-align:left}
h2{margin:8px 0}h3{margin:6px 0;font-weight:normal;color:#9f9}
input{background:#000;color:#0f0;border:1px solid #0f0;font-family:monospace;padding:2px}
button{background:#000;color:#0f0;border:1px solid #0f0;font-family:monospace;padding:4px 8px;cursor:pointer}
button:hover{background:#033}
a{color:#0f0}
b{color:#ff0}
#err{color:#f55}
</style>
</head><body>
<h2>cam_demo 数据集采集 (与线上推理同参)</h2>
<p>预览叠加的文字只在预览流上, 存盘图像不含任何叠加 (不缩放/不裁剪)</p>
<div class="row">
  <div class="col" style="text-align:center">
    <img src="/preview_feed" />
  </div>
  <div class="col">
    <h3>会话 / 统计</h3>
    <p>当前会话: <b id="sess">-</b> | 已采集 <b id="cnt">0</b> 帧 | 格式 <b id="fmt">-</b></p>
    <p>目录: <span id="dir">-</span></p>
    <p>采集参数: <span id="caminfo">-</span></p>
    <p>平均亮度 <b id="lum">-</b>/255 | 过曝 <b id="ov">-</b>% | 采帧 <b id="fps">-</b> fps (预览)</p>
    <p>曝光 <span id="exp">-</span> | 剩余空间 <b id="disk">-</b> MB</p>
    <h3>操作</h3>
    <p><button onclick="cap()">采集一帧</button>
       <button id="bbtn" onclick="toggleBurst()">开始连拍</button>
       间隔 <input id="iv" size="4" value="1.0"> 秒</p>
    <p>新会话名 <input id="name" size="18" placeholder="留空=时间戳">
       <button onclick="newSession()">新建会话</button></p>
    <p><a href="/download">下载当前会话 zip</a> | <a href="/snapshot">snapshot</a> |
       <a href="/state">/state</a> | <a href="/preview_feed">preview_feed</a></p>
    <p id="msg"></p>
    <p id="err"></p>
  </div>
</div>
<p id="s">loading...</p>
<script>
function post(u,b){return fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})}).then(r=>r.json())}
function msg(t,e){document.getElementById('msg').innerText=t||'';document.getElementById('err').innerText=e||''}
function cap(){post('/capture').then(j=>{msg(j.ok?('已保存 '+j.file+' ('+j.format+', '+j.bytes+' B)'):'',j.ok?'':j.error);refresh()})}
function newSession(){post('/session',{name:document.getElementById('name').value}).then(j=>{msg(j.ok?('新会话 '+j.session):'',j.ok?'':j.error);refresh()})}
function toggleBurst(){
  var on=document.getElementById('bbtn').innerText.indexOf('开始')>=0;
  post('/burst',{on:on,interval:parseFloat(document.getElementById('iv').value)||1}).then(j=>{refresh()})
}
function refresh(){
  fetch('/state').then(r=>r.json()).then(j=>{
    document.getElementById('sess').innerText=j.session||'-';
    document.getElementById('cnt').innerText=j.count;
    document.getElementById('fmt').innerText=j.save_format+(j.raw_mode?' (直存原始MJPG)':'');
    document.getElementById('dir').innerText=j.dir||'-';
    document.getElementById('caminfo').innerText=j.width+'x'+j.height+' MJPG @'+(j.negotiated_fps||'-')+'fps, 设备 '+j.device;
    document.getElementById('lum').innerText=j.brightness_mean;
    document.getElementById('ov').innerText=j.oversat_pct;
    document.getElementById('fps').innerText=j.measured_fps;
    document.getElementById('exp').innerText='auto_exposure='+j.auto_exposure+' gain='+j.gain;
    document.getElementById('disk').innerText=j.disk_free_mb;
    document.getElementById('bbtn').innerText=j.burst_on?'停止连拍':'开始连拍';
    var e=j.last_error||'';
    if(!j.ok&&j.cam_error)e=(e?e+' | ':'')+j.cam_error;
    if(!j.ok){msg('',e||'摄像头未就绪')}else{document.getElementById('err').innerText=''}
    document.getElementById('s').innerText=JSON.stringify(j);
  })
}
refresh();setInterval(refresh,1000);
</script>
</body></html>
"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/state")
def state():
    with SESSION_LOCK:
        session = SESSION
    with PREVIEW_LOCK:
        pv = dict(PREVIEW)
    try:
        free_mb = shutil.disk_usage(CFG["dir"]).free // (1024 * 1024)
    except OSError:
        free_mb = -1
    try:
        sessions = sorted(d for d in os.listdir(CFG["dir"])
                          if os.path.isdir(os.path.join(CFG["dir"], d)))
    except OSError:
        sessions = []
    with BURST_LOCK:
        burst_on = BURST["on"]
    return jsonify(
        ok=bool(cam and cam.opened and cam.latest_bgr is not None),
        cam_opened=bool(cam and cam.opened),
        cam_error=cam.last_error if cam else "摄像头未初始化",
        holder=cam.holder if cam else [],
        device=dev_path(),
        width=CFG["width"], height=CFG["height"], fourcc="MJPG",
        negotiated_fps=round(cam.negotiated_fps, 1) if cam else 0,
        measured_fps=pv["fps"],
        reconnects=cam.reconnects if cam else 0,
        read_fail_count=cam.read_fail if cam else 0,
        session=session.name if session else None,
        count=session.count if session else 0,
        dir=session.dir if session else None,
        sessions=sessions,
        save_format=CFG["save_format"],
        raw_mode=CFG["save_format"] == "raw",
        jpeg_quality=CFG["jpeg_quality"],
        auto_exposure=CTRLS.get("auto_exposure"),
        gain=CTRLS.get("gain"),
        brightness_mean=pv["brightness"],
        oversat_pct=pv["oversat"],
        burst_on=burst_on,
        burst_interval=CFG["burst_interval"],
        burst_max=CFG["burst_max"],
        disk_free_mb=free_mb,
        last_error=cam.last_error if cam else "",
    )


@app.route("/preview_feed")
def preview_feed():
    def gen():
        while True:
            with PREVIEW_LOCK:
                jpg = PREVIEW["jpeg"]
            if jpg is None:
                time.sleep(0.05)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            time.sleep(max(0, 1.0 / max(1, CFG["preview_fps"]) - 0.005))
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/snapshot")
def snapshot():
    _, bgr, raw = cam.get_snapshot() if cam else (0, None, None)
    fmt = CFG["save_format"]
    if fmt == "raw" and raw is not None:
        return Response(raw, mimetype="image/jpeg")
    if bgr is None:
        return "no frame yet", 503
    data = encode_bgr(bgr, "png" if fmt == "png" else "q95")
    if data is None:
        return "encode failed", 500
    return Response(data, mimetype="image/png" if fmt == "png" else "image/jpeg")


@app.route("/capture", methods=["POST"])
def capture():
    return jsonify(do_capture("manual"))


@app.route("/burst", methods=["POST"])
def burst():
    body = request.get_json(silent=True) or {}
    with BURST_LOCK:
        if "interval" in body:
            try:
                CFG["burst_interval"] = max(0.05, float(body["interval"]))
            except (TypeError, ValueError):
                pass
        if "on" in body:
            BURST["on"] = bool(body["on"])
            if BURST["on"]:
                BURST["done"] = 0
        out = {"burst_on": BURST["on"], "burst_interval": CFG["burst_interval"]}
    log.info("[burst] %s (间隔 %.2fs)", "开始" if out["burst_on"] else "停止", out["burst_interval"])
    return jsonify(out)


@app.route("/session", methods=["POST"])
def session():
    body = request.get_json(silent=True) or {}
    s, err = new_session(body.get("name"))
    if s is None:
        return jsonify(ok=False, error=err), 409
    return jsonify(ok=True, session=s.name, dir=s.dir, count=s.count)


@app.route("/download")
def download():
    name = request.args.get("session")
    with SESSION_LOCK:
        session = SESSION
    if name:
        if not SESSION_RE.match(name):
            return "bad session name", 400
        root = CFG["dir"]
        if session is not None and session.name == name:
            sdir = session.dir
        else:
            sdir = os.path.join(root, name)
    elif session is not None:
        sdir = session.dir
        name = session.name
    else:
        return "no session", 400
    if not os.path.isdir(sdir):
        return "session not found: %s" % name, 404
    tmp = tempfile.NamedTemporaryFile(prefix="cam_demo_%s_" % name, suffix=".zip",
                                      delete=False, dir="/tmp")
    tmp.close()
    n = 0
    with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_STORED) as zf:
        for dirpath, _, files in os.walk(sdir):
            for fn in sorted(files):
                full = os.path.join(dirpath, fn)
                zf.write(full, os.path.relpath(full, sdir))
                n += 1
    log.info("打包下载: %s -> %s (%d 个文件, %.1f MB)",
             name, tmp.name, n, os.path.getsize(tmp.name) / 1e6)
    return send_file(tmp.name, as_attachment=True, download_name="%s.zip" % name,
                     mimetype="application/zip")


def parse_args():
    p = argparse.ArgumentParser(description="cam_demo 数据集采集 (与线上推理同参)")
    p.add_argument("--cam", type=int, default=3,
                   help="首选设备号 (不存在时自动按设备名找 USB 摄像头)")
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--port", type=int, default=5001)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--dir", default="datasets", help="数据集根目录 (相对本目录)")
    p.add_argument("--save-format", choices=("raw", "q95", "png"), default="raw",
                   help="raw=直存摄像头原始 MJPG 字节 (推荐); q95=重编码 JPEG; png=无损")
    p.add_argument("--jpeg-quality", type=int, default=95, help="仅 save-format=q95 使用")
    p.add_argument("--preview-fps", type=int, default=15)
    p.add_argument("--burst-interval", type=float, default=1.0, help="连拍间隔秒")
    p.add_argument("--burst-max", type=int, default=0, help="连拍上限帧数, 0=不限")
    return p.parse_args()


cam = None


def main():
    global cam
    # OpenCV 自己也会打 'can't open camera by index' 之类的 WARN, 内容重复且刷屏,
    # 这里只留 ERROR 级; 失败原因由本工具自己的日志给出 (含占用者 pid).
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    a = parse_args()
    d = a.dir if os.path.isabs(a.dir) else os.path.join(HERE, a.dir)
    CFG.update(cam=a.cam, width=a.width, height=a.height, port=a.port, host=a.host,
               dir=d, save_format=a.save_format, jpeg_quality=a.jpeg_quality,
               preview_fps=a.preview_fps, burst_interval=a.burst_interval,
               burst_max=a.burst_max)
    os.makedirs(CFG["dir"], exist_ok=True)
    log.info("配置: %s", CFG)
    log.info("数据集目录: %s", CFG["dir"])
    dev = dev_path()
    holders = device_holders(dev)
    if holders:
        log.warning("%s 已被占用: %s; UVC 摄像头同一时刻只能给一个进程用. %s",
                    dev, holders_text(holders), STOP_HINT)
    set_auto_exposure(dev)
    log.info("相机控制项: %s", get_ctrls(dev))
    cam = Camera(camdev.candidates(a.cam), a.width, a.height, a.save_format)
    for _ in range(200):                      # 最多等 10s 出第一帧
        if cam.latest_bgr is not None:
            break
        if not cam.opened and cam.last_error:  # 已确定打不开: 别再空等, 尽快把页面起起来
            break
        time.sleep(0.05)
    if cam.latest_bgr is None and cam.opened:
        log.warning("10s 内未读到帧, 请检查设备号/占用/权限 (节点: %s)", cam.dev)
    if not cam.opened:
        log.warning("页面仍可正常打开 (http://<PI_IP>:%d/), 但采集前必须先释放摄像头",
                    CFG["port"])
    threading.Thread(target=ctrl_loop, daemon=True, name="ctrls").start()
    threading.Thread(target=preview_loop, daemon=True, name="preview").start()
    threading.Thread(target=burst_loop, daemon=True, name="burst").start()
    s, err = new_session()
    if s is None:
        log.error("创建默认会话失败: %s", err)
    try:
        app.run(host=a.host, port=a.port, threaded=True, use_reloader=False)
    finally:
        if cam is not None:
            cam.stop()


if __name__ == "__main__":
    main()
