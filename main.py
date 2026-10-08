"""单入口网页服务：显示当前状态对应的一个摄像头。"""
import argparse
import logging
import time

import cv2
from flask import Flask, Response, jsonify, render_template_string

import runtime_config
import system_config
from state_machine import StateController, StateError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cam_demo")
app = Flask(__name__)
controller = StateController()


# 后续业务流程可直接调用 main.set_state(0x01/0x02)，不需要网页写接口。
def set_state(state):
    controller.set_state(state)


INDEX_HTML = """
<!doctype html>
<html><head><meta charset="utf-8"><title>摄像头当前状态</title>
<style>
body{font-family:Arial,"Microsoft YaHei",sans-serif;background:#111;color:#eee;margin:0;padding:14px}
h1{text-align:center;margin:0 0 14px}.panel{max-width:960px;margin:0 auto;background:#1d1d1d;padding:14px;border-radius:8px}
h2{color:#5fd35f;margin:0 0 8px}h3{font-weight:normal;color:#aaa;margin:12px 0 6px}
img{width:100%;max-width:960px;border:2px solid #555;display:block}.status{white-space:pre-wrap;background:#111;padding:9px;margin-top:10px;color:#ccc}
.error{color:#ff7777}@media(max-width:900px){body{padding:6px}}
</style></head>
<body><div class="panel">
<h1>摄像头当前状态</h1>
<h2>{{ title }}</h2>
<div>状态码：{{ state }}</div>
<div>固定物理端口：{{ device }}</div>
{% if state_code == 1 %}
<h3>原始画面</h3><img src="/ring/video_feed">
<h3>圆环检测画面</h3><img src="/ring/contour_feed">
<h3>数字模型（YOLO）检测画面</h3><img src="/ring/yolo_feed">
{% elif state_code == 2 %}
<h3>二维码识别画面</h3><img src="/qr/video_feed">
<div id="qr-result" class="status">正在读取识别结果...</div>
{% elif state_code == 3 %}
<h3>六色圆形物块识别画面</h3><img src="/color/video_feed">
{% else %}
<div class="status error">当前状态未启动：{{ error }}</div>
{% endif %}
</div>
<script>
let currentState={{ state_code }};
setInterval(()=>fetch('/health').then(r=>r.json()).then(x=>{
  if(x.state_code!==currentState){location.reload();}
  const el=document.getElementById('qr-result');
  if(el && x.pipeline && x.pipeline.result){
    const q=x.pipeline.result;
    el.textContent='识别结果：'+(q.text||'未识别到二维码')+'\\n状态：'+(q.found?'已定位':'未定位')+'\\n解码：'+q.decode_fps+' FPS / '+q.decode_ms+' ms';
  }
}).catch(()=>{}),500);
</script></body></html>
"""


def mjpeg_stream(get_jpeg, fps):
    while True:
        jpeg = get_jpeg()
        if jpeg is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(max(0.0, 1.0 / max(1, fps) - 0.005))


def inactive_response(expected_state):
    return jsonify(
        ok=False,
        error="inactive_state",
        expected_state="0x%02X" % expected_state,
        current_state=controller.status()["state"],
    ), 409


@app.route("/")
def index():
    status = controller.status()
    state_code = status["state_code"]
    pipeline = status["pipeline"]
    if state_code == runtime_config.STATE_RING:
        title = "圆环圆心检测与数字模型检测"
        device = pipeline.get("camera", {}).get("device", system_config.RING_CAMERA_DEVICE)
    elif state_code == runtime_config.STATE_QR:
        title = "二维码识别状态"
        device = pipeline.get("camera", {}).get("device", system_config.QR_CAMERA_DEVICE)
    else:
        title = "六色圆形物块识别状态"
        device = pipeline.get("camera", {}).get("device", system_config.RING_CAMERA_DEVICE)
    return render_template_string(
        INDEX_HTML,
        title=title,
        state=status["state"],
        state_code=state_code,
        device=device,
        error=status["error"],
    )


@app.route("/health")
def health():
    return jsonify(controller.status())


@app.route("/video_feed")
def current_video_feed():
    pipeline = controller.get_pipeline()
    if pipeline is None:
        return jsonify(ok=False, error="no_active_pipeline"), 503
    fps = runtime_config.RING_RUNTIME["stream_fps"] if controller.get_state() == runtime_config.STATE_RING else runtime_config.QR_RUNTIME["stream_fps"]
    return Response(mjpeg_stream(pipeline.main_jpeg, fps), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/snapshot")
def current_snapshot():
    pipeline = controller.get_pipeline()
    if pipeline is None:
        return "no active pipeline", 503
    jpeg = pipeline.main_jpeg()
    if jpeg is None:
        return "no frame yet", 503
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/ring/video_feed")
def ring_video_feed():
    if not controller.is_active(runtime_config.STATE_RING):
        return inactive_response(runtime_config.STATE_RING)
    pipeline = controller.get_pipeline()
    return Response(mjpeg_stream(pipeline.raw_jpeg, runtime_config.RING_RUNTIME["stream_fps"]), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/ring/contour_feed")
def ring_contour_feed():
    if not controller.is_active(runtime_config.STATE_RING):
        return inactive_response(runtime_config.STATE_RING)
    pipeline = controller.get_pipeline()
    return Response(
        mjpeg_stream(pipeline.contour_jpeg, runtime_config.RING_RUNTIME["contour_fps"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/ring/yolo_feed")
def ring_yolo_feed():
    if not controller.is_active(runtime_config.STATE_RING):
        return inactive_response(runtime_config.STATE_RING)
    pipeline = controller.get_pipeline()
    return Response(
        mjpeg_stream(pipeline.yolo_jpeg, runtime_config.RING_RUNTIME["yolo_fps"]),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/qr/video_feed")
def qr_video_feed():
    if not controller.is_active(runtime_config.STATE_QR):
        return inactive_response(runtime_config.STATE_QR)
    pipeline = controller.get_pipeline()
    return Response(mjpeg_stream(pipeline.display_jpeg, runtime_config.QR_RUNTIME["stream_fps"]), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/qr/snapshot")
def qr_snapshot():
    if not controller.is_active(runtime_config.STATE_QR):
        return inactive_response(runtime_config.STATE_QR)
    pipeline = controller.get_pipeline()
    jpeg = pipeline.display_jpeg()
    if jpeg is None:
        return "no frame yet", 503
    return Response(jpeg, mimetype="image/jpeg")


@app.route("/qr/result")
def qr_result():
    if not controller.is_active(runtime_config.STATE_QR):
        return inactive_response(runtime_config.STATE_QR)
    return jsonify(controller.get_pipeline().result_json())


@app.route("/color/video_feed")
def color_video_feed():
    if not controller.is_active(runtime_config.STATE_COLOR):
        return inactive_response(runtime_config.STATE_COLOR)
    pipeline = controller.get_pipeline()
    return Response(mjpeg_stream(pipeline.main_jpeg, runtime_config.COLOR_RUNTIME["stream_fps"]), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/color/snapshot")
def color_snapshot():
    if not controller.is_active(runtime_config.STATE_COLOR):
        return inactive_response(runtime_config.STATE_COLOR)
    jpeg = controller.get_pipeline().main_jpeg()
    if jpeg is None:
        return "no frame yet", 503
    return Response(jpeg, mimetype="image/jpeg")


def parse_args():
    parser = argparse.ArgumentParser(description="单状态双摄像头网页服务")
    parser.add_argument("--port", type=int, default=system_config.PORT)
    parser.add_argument("--host", default=system_config.HOST)
    return parser.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(system_config.OPENCV_THREADS)
    log.info("默认状态：0x%02X", runtime_config.DEFAULT_STATE)
    try:
        controller.start()
    except Exception:
        log.exception("状态机启动异常")
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        controller.stop()


if __name__ == "__main__":
    main()


