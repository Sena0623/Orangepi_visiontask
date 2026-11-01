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
    "platform-xhci-hcd.3.auto-usb-0:1:1.0-video-index0"
)

HOST = "0.0.0.0"
PORT = 5000
# RKNN models (NPU only). Produced by rknn_export/export_rknn.py in the training environment.
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.fp16.rknn")
COLOR_YOLO_MODEL_PATH = os.path.join(BASE_DIR, "model", "color_best128.fp16.rknn")
BLACK_CYLINDER_MODEL_PATH = os.path.join(BASE_DIR, "model", "black_best.fp16.rknn")

OPENCV_THREADS = 2
RING_YOLO_CPU = {0, 1}
RING_CONTOUR_CPU = {2, 3}
QR_CPU = {0, 1, 2, 3}

COLOR_CPU = {0, 1, 2, 3}
COLOR_YOLO_CPU = {0, 1, 2, 3}
BLACK_CYLINDER_CPU = {0, 1, 2, 3}

# Services and STM32 UART3-M0 (RK3566, 40-pin 27/28). Environment overrides retain the old deployment API.
CAPTURE_PORT = 5001
CALIBRATION_PORT = 5002
STM32_SERIAL_PORT = os.environ.get("STM32_SERIAL_PORT", "/dev/ttyS3")
STM32_SERIAL_BAUD = int(os.environ.get("STM32_SERIAL_BAUD", "115200"))
# UART2-M0 扫码模块（40-pin 8/10）。需要 overlay uart2-m0 才会出现 /dev/ttyS2。
SCANNER_SERIAL_PORT = os.environ.get("SCANNER_SERIAL_PORT", "/dev/ttyS2")
SCANNER_SERIAL_BAUD = int(os.environ.get("SCANNER_SERIAL_BAUD", "115200"))

# MCU 遥测日志：状态与事件经 STM32 串口回传，按发车保存到 VISION_LOG_DIR。
VISION_LOG_DIR = os.environ.get("VISION_LOG_DIR", os.path.join(BASE_DIR, "vision_logs"))
# 超过该秒数收不到任何 @S/@L 行，判定当前发车结束。
RUN_SILENCE_TIMEOUT_S = float(os.environ.get("RUN_SILENCE_TIMEOUT_S", "5"))
# 最多保留的发车目录数，超出删除最旧的。
RUN_KEEP_COUNT = int(os.environ.get("RUN_KEEP_COUNT", "50"))

