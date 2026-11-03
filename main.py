"""Main vision entry: Qt touch terminal, serial worker and background HTTP diagnostics."""
import argparse
import logging
import signal
import sys
import threading

import cv2
import runtime_config
import system_config
import yolo
from camera import close_shared_cameras, open_shared_cameras
from capture_debug import CaptureDebugger
from qt_app import create as create_qt_app
from scanner_uart import ScannerReader
from serial_responder import SerialWorker
from state_machine import StateController
from stm32_serial import close_uart
from web.vision import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cam_demo")
controller = StateController()
capture_debugger = CaptureDebugger(controller)
serial_worker = SerialWorker(controller, scanner=ScannerReader(), capture=capture_debugger)
app = create_app(controller)


def set_state(state):
    """Business callers select one of the four supported state codes."""
    controller.set_state(state)


def parse_args():
    parser = argparse.ArgumentParser(description="单状态视觉识别触摸终端")
    parser.add_argument("--port", type=int, default=system_config.PORT)
    parser.add_argument("--host", default=system_config.HOST)
    return parser.parse_args()


def _run_http(host, port):
    """Serve the existing diagnostics API without owning pipeline resources."""
    try:
        app.run(host=host, port=port, threaded=True, use_reloader=False)
    except Exception:
        log.exception("后台诊断 HTTP 服务启动或运行失败")


def preload_models():
    """Load and warm up each YOLO model once; a failure only logs and the state loads it later."""
    specs = (
        (system_config.MODEL_PATH, yolo.CLASS_NAMES, runtime_config.DIGIT_INPUT_SIZE),
        (system_config.COLOR_YOLO_MODEL_PATH, runtime_config.COLOR_YOLO_CLASS_NAMES, 128),
        (system_config.BLACK_CYLINDER_MODEL_PATH, runtime_config.BLACK_CYLINDER_CLASS_NAMES, runtime_config.BLACK_CYLINDER_INPUT_SIZE),
    )
    for path, class_names, input_size in specs:
        try:
            if class_names is None:
                yolo.get_yolo(path)
            else:
                yolo.get_yolo(path, class_names, input_size=input_size)
        except Exception:
            log.exception("模型预加载失败：%s", path)


def main():
    args = parse_args()
    cv2.setNumThreads(system_config.OPENCV_THREADS)
    # 白屏模式开机待机：不启动任何 pipeline，首个任务请求到达时才启动对应功能。
    log.info("启动状态：白屏待机，等待 32 端任务请求")
    # 两个摄像头开机即打开并保持打开；模型开机即加载一次，之后切换功能不再重复加载。
    open_shared_cameras([
        (system_config.RING_CAMERA_DEVICE, "ring_camera", "圆环与颜色识别", runtime_config.RING_RUNTIME),
        (system_config.QR_CAMERA_DEVICE, "qr_camera", "二维码识别", runtime_config.QR_RUNTIME),
    ])
    preload_models()

    serial_worker.start()
    http_thread = threading.Thread(
        target=_run_http,
        args=(args.host, args.port),
        name="vision-http",
        daemon=True,
    )
    http_thread.start()

    qt_app, window = create_qt_app(controller, sys.argv, serial_worker=serial_worker)
    signal.signal(signal.SIGINT, lambda *_: qt_app.quit())
    signal.signal(signal.SIGTERM, lambda *_: qt_app.quit())
    window.show_fullscreen()
    try:
        return qt_app.exec()
    finally:
        serial_worker.stop()
        capture_debugger.stop()
        controller.stop()
        close_shared_cameras()
        close_uart()


if __name__ == "__main__":
    raise SystemExit(main())
