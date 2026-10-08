"""Main vision entry: config -> controller -> HTTP service, one active state."""
import argparse
import logging

import cv2

import runtime_config
import system_config
from state_machine import StateController, StateError
from web.vision import create_app

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("cam_demo")
controller = StateController()
app = create_app(controller)


def set_state(state):
    """Business callers select 0x01 ring, 0x02 QR or 0x03 color."""
    controller.set_state(state)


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


