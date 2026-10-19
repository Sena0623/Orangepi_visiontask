"""Main vision entry: Qt touch terminal, serial worker and background HTTP diagnostics."""
import argparse
import logging
import signal
import sys
import threading

import cv2
import hid_scanner
import runtime_config
import system_config
from qt_app import create as create_qt_app
from serial_responder import SerialWorker
from state_machine import StateController
from stm32_serial import close_uart
from web.vision import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cam_demo")
controller = StateController()
serial_worker = SerialWorker(controller)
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


def main():
    args = parse_args()
    cv2.setNumThreads(system_config.OPENCV_THREADS)
    log.info("启动状态：0x%02X（扫码显示）", runtime_config.SCAN_STATE)

    hid_scanner.start_shared_reader(grab=True)
    controller.start(initial_state=runtime_config.SCAN_STATE)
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
        controller.stop()
        hid_scanner.stop_shared_reader()
        close_uart()


if __name__ == "__main__":
    raise SystemExit(main())
