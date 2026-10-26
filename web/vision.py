"""Main-vision HTTP routes; controller lifecycle belongs to main.py."""
from flask import Flask, jsonify, render_template

import runtime_config
import system_config
from .responses import video_response, jpeg_response

def create_app(controller):
    app = Flask(__name__)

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
        elif state_code == runtime_config.STATE_COLOR:
            title = "六色圆形物块识别状态"
            device = pipeline.get("camera", {}).get("device", system_config.RING_CAMERA_DEVICE)
        elif state_code == runtime_config.STATE_COLOR_YOLO:
            title = "六色物料 YOLO 识别状态"
            device = pipeline.get("camera", {}).get("device", system_config.RING_CAMERA_DEVICE)
        elif state_code == runtime_config.STATE_BLACK_CYLINDER:
            title = "黑色圆柱识别状态"
            device = pipeline.get("camera", {}).get("device", system_config.QR_CAMERA_DEVICE)
        else:
            title = "未知状态"
            device = system_config.RING_CAMERA_DEVICE
        return render_template(
            "main.html",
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
        settings = {
            runtime_config.STATE_RING: runtime_config.RING_RUNTIME,
            runtime_config.STATE_QR: runtime_config.QR_RUNTIME,
            runtime_config.STATE_COLOR: runtime_config.COLOR_RUNTIME,
            runtime_config.STATE_COLOR_YOLO: runtime_config.COLOR_YOLO_RUNTIME,
            runtime_config.STATE_BLACK_CYLINDER: runtime_config.BLACK_CYLINDER_RUNTIME,
        }[controller.get_state()]
        fps = settings["stream_fps"]
        return video_response(pipeline.main_jpeg, fps)

    @app.route("/snapshot")
    def current_snapshot():
        pipeline = controller.get_pipeline()
        if pipeline is None:
            return "no active pipeline", 503
        jpeg = pipeline.main_jpeg()
        return jpeg_response(jpeg)

    @app.route("/ring/video_feed")
    def ring_video_feed():
        if not controller.is_active(runtime_config.STATE_RING):
            return inactive_response(runtime_config.STATE_RING)
        pipeline = controller.get_pipeline()
        return video_response(pipeline.raw_jpeg, runtime_config.RING_RUNTIME["stream_fps"])

    @app.route("/ring/contour_feed")
    def ring_contour_feed():
        if not controller.is_active(runtime_config.STATE_RING):
            return inactive_response(runtime_config.STATE_RING)
        pipeline = controller.get_pipeline()
        return video_response(pipeline.contour_jpeg, runtime_config.RING_RUNTIME["contour_fps"])

    @app.route("/ring/yolo_feed")
    def ring_yolo_feed():
        if not controller.is_active(runtime_config.STATE_RING):
            return inactive_response(runtime_config.STATE_RING)
        pipeline = controller.get_pipeline()
        return video_response(pipeline.yolo_jpeg, runtime_config.RING_RUNTIME["yolo_fps"])

    @app.route("/qr/video_feed")
    def qr_video_feed():
        if not controller.is_active(runtime_config.STATE_QR):
            return inactive_response(runtime_config.STATE_QR)
        pipeline = controller.get_pipeline()
        return video_response(pipeline.display_jpeg, runtime_config.QR_RUNTIME["stream_fps"])

    @app.route("/qr/snapshot")
    def qr_snapshot():
        if not controller.is_active(runtime_config.STATE_QR):
            return inactive_response(runtime_config.STATE_QR)
        pipeline = controller.get_pipeline()
        jpeg = pipeline.display_jpeg()
        return jpeg_response(jpeg)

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
        return video_response(pipeline.main_jpeg, runtime_config.COLOR_RUNTIME["stream_fps"])

    @app.route("/color/snapshot")
    def color_snapshot():
        if not controller.is_active(runtime_config.STATE_COLOR):
            return inactive_response(runtime_config.STATE_COLOR)
        jpeg = controller.get_pipeline().main_jpeg()
        return jpeg_response(jpeg)

    @app.route("/color_yolo/video_feed")
    def color_yolo_video_feed():
        if not controller.is_active(runtime_config.STATE_COLOR_YOLO):
            return inactive_response(runtime_config.STATE_COLOR_YOLO)
        pipeline = controller.get_pipeline()
        return video_response(pipeline.main_jpeg, runtime_config.COLOR_YOLO_RUNTIME["stream_fps"])

    @app.route("/color_yolo/snapshot")
    def color_yolo_snapshot():
        if not controller.is_active(runtime_config.STATE_COLOR_YOLO):
            return inactive_response(runtime_config.STATE_COLOR_YOLO)
        return jpeg_response(controller.get_pipeline().main_jpeg())

    @app.route("/color_yolo/result")
    def color_yolo_result():
        if not controller.is_active(runtime_config.STATE_COLOR_YOLO):
            return inactive_response(runtime_config.STATE_COLOR_YOLO)
        return jsonify(controller.get_pipeline().result_json())

    return app
