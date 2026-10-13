"""长期不变的硬件和系统配置。运行参数请修改 runtime_config.py。"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 固定物理 USB 端口：不要改成 /dev/videoN。
RING_CAMERA_DEVICE = (
    "/dev/v4l/by-path/"
    "platform-xhci-hcd.0.auto-usb-0:1:1.0-video-index0"
)
QR_CAMERA_DEVICE = (
    "/dev/v4l/by-path/"
    "platform-xhci-hcd.0.auto-usb-0:1:1.0-video-index0"
)

HOST = "0.0.0.0"
PORT = 5000
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.onnx")
COLOR_YOLO_MODEL_PATH = os.path.join(BASE_DIR, "model", "color_best128.onnx")

OPENCV_THREADS = 2
RING_YOLO_CPU = {0, 1}
RING_CONTOUR_CPU = {2, 3}
QR_CPU = {0, 1, 2, 3}

COLOR_CPU = {0, 1, 2, 3}
COLOR_YOLO_CPU = {0, 1, 2, 3}

# Services and USB-TTL. Environment overrides retain the old deployment API.
CAPTURE_PORT = 5001
CALIBRATION_PORT = 5002
STM32_SERIAL_PORT = os.environ.get("STM32_SERIAL_PORT", "/dev/ttyUSB0")
STM32_SERIAL_BAUD = int(os.environ.get("STM32_SERIAL_BAUD", "115200"))

