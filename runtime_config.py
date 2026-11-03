"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
STATE_COLOR = 0x03
STATE_COLOR_YOLO = 0x04
STATE_MANUAL_PLAN = 0x05           # 路径规划：锁定后持续发送障碍坐标，规划在 32 位端完成，没有摄像头 pipeline
MANUAL_PLAN_MAX_OBSTACLES = 16
MANUAL_PLAN_SEND_INTERVAL_S = 0.1  # 锁定期间每 100 ms 发送一次完整障碍列表（10 次/秒）
DEFAULT_STATE = STATE_RING
DEBUG_DEFAULT_STATE = DEFAULT_STATE  # 本地调试模式进入时使用的识别状态
LONG_PRESS_SECONDS = 1.0
LONG_PRESS_MOVE_TOLERANCE_PX = 20
DISPLAY_REFRESH_MS = 33  # 本地屏幕刷新间隔（约 30 Hz）
SERIAL_RESULT_TIMEOUT_S = 3.0  # request mode: wait this long for the next processed frame
SCANNER_WINDOW_S = 2.0  # 白屏 0x02：扫码模块与二维码摄像头共用的取结果窗口

# Ring algorithm and task-2 output. Coordinates are CURRENT-FRAME pixels.
RING_DETECTOR_METHOD = "contour"  # "contour" | "hough"
RING_TARGET_CENTER_RATIO = (0.5, 0.5)
RING_CENTER_MARKER_RADIUS = 4  # display-only, pixels

# Contour method: area is px^2; kernel sizes and coordinates are pixels.
RING_CONTOUR_BLUR_KERNEL = (5, 5)
RING_CONTOUR_CANNY_LOW = 50
RING_CONTOUR_CANNY_HIGH = 150
RING_CONTOUR_MIN_AREA = 300
RING_CONTOUR_MAX_AREA = 50000
RING_CONTOUR_MIN_CIRCULARITY = 0.65
RING_CONTOUR_MIN_AXIS_RATIO = 0.55

# Original Hough method parameters. Pixel thresholds do not scale silently.
RING_HOUGH_KERNEL_SIZE = (3, 3)
RING_HOUGH_MORPH_OPS = ("dilate", "erode", "erode")
RING_HOUGH_BLUR_KERNEL = (5, 5)
RING_HOUGH_BLUR_SIGMA = 1.0
RING_HOUGH_DP = 1.0
RING_HOUGH_MIN_DIST = 10
RING_HOUGH_PARAM1 = 100
RING_HOUGH_PARAM2 = 25
RING_HOUGH_MIN_RADIUS = 20
RING_HOUGH_MAX_RADIUS = 40

# 摄像头曝光：auto=1 为手动（使用 absolute），auto=3 为光圈优先自动；设为 None 则不设置，保持摄像头默认。
# absolute 单位为 100 µs，范围 1–5000（0.1–500 ms），仅手动模式生效。圆环与二维码摄像头各自设置。
RING_EXPOSURE = {"auto": 3, "absolute": 100}
QR_EXPOSURE = {"auto": 3, "absolute": 157}

RING_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 60,
    "contour_fps": 60,  # both contour and Hough processing; key kept for API compatibility
    "yolo_fps": 60,
    "jpeg_quality": 80,
    "exposure": RING_EXPOSURE,
}

QR_RUNTIME = {
    "width": 640,
    "height": 480,
    "capture_fps": 60,
    "stream_fps": 60,
    "decode_fps": 8,
    "jpeg_quality": 80,
    "exposure": QR_EXPOSURE,
}

COLOR_RUNTIME = {
    "stream_fps": 60,
    "jpeg_quality": 80,
    "process_fps": 60,
}

COLOR_YOLO_RUNTIME = {
    "stream_fps": 30,
    "process_fps": 30,
    "jpeg_quality": 80,
}

COLOR_YOLO_CLASS_NAMES = (
    "BLACK", "BLUE", "GREEN", "LIGHT BLUE", "RED", "YELLOW",
)
COLOR_YOLO_CLASS_TO_TASK1_ID = (5, 3, 4, 6, 1, 2)
COLOR_TASK_IDS = (1, 2, 3, 4, 5, 6)  # same object IDs as COLOR_YOLO_CLASS_TO_TASK1_ID

COLOR_NAMES = ("RED", "YELLOW", "BLUE", "GREEN", "BLACK", "LIGHT BLUE")
COLOR_THRESHOLDS_LAB = (
    (0, 100, 16, 127, -26, 127),
    (0, 100, -20, 26, 14, 127),
    (0, 100, 1, 127, -128, -21),
    (0, 100, -128, -22, -128, 127),
    (0, 60, -9, 127, -21, 5),
    (0, 100, 1, 127, -128, -22),
)

COLOR_PIXELS_THRESHOLD = 1000
COLOR_AREA_THRESHOLD = 1500
MIN_COLOR_ASPECT = 0.80
MIN_COLOR_FILL = 0.30


# Standalone tools: CLI arguments override these defaults.
CAPTURE_RUNTIME = {
    "cam": 3, "width": 320, "height": 240,
    "dir": "datasets", "save_format": "raw", "jpeg_quality": 95,
    "preview_fps": 15, "burst_interval": 1.0, "burst_max": 0,
}
CAPTURE_OVERSAT_LEVEL = 250
CAPTURE_PREVIEW_QUALITY = 80
CAPTURE_MIN_FREE_MB = 100

# 串口请求后的调试抓拍（默认关闭）：回包之后，只抓本次请求所启动 pipeline 的摄像头；未选中的不抓拍。
CAPTURE_DEBUG_ENABLED = False
CAPTURE_DEBUG_CAMERAS = ("ring", "qr")  # 可选 ("ring",)、("qr",)、("ring", "qr")；ring=0x01/0x03/0x04，qr=0x02/0x06
CAPTURE_DEBUG_INTERVAL_S = 1             # 抓拍间隔（秒）
CAPTURE_DEBUG_COUNT = 2                   # 每次串口请求抓拍的张数
CAPTURE_DEBUG_JPEG_QUALITY = 90

CALIBRATION_RUNTIME = {
    "width": 640, "height": 480, "fps": 30, "known_size_mm": 120.0,
}
CALIBRATION_MIN_CONTOUR_AREA = 1200.0
CALIBRATION_MIN_RECTANGULARITY = 0.45
CALIBRATION_MIN_SQUARE_ASPECT = 0.55
CALIBRATION_APPROX_EPSILON_RATIO = 0.04
CALIBRATION_BLUR_KERNEL = (5, 5)
CALIBRATION_CANNY_LOW = 50
CALIBRATION_CANNY_HIGH = 150
CALIBRATION_MORPH_KERNEL_SIZE = (5, 5)
CALIBRATION_MORPH_CLOSE_ITERATIONS = 2
CALIBRATION_STABLE_HISTORY_SIZE = 12
CALIBRATION_JPEG_QUALITY = 85

# 黑色圆柱模型识别（0x06）：仅本地显示，结果不经串口发送。
STATE_BLACK_CYLINDER = 0x06

# YOLO 推理后端："rknn"（NPU，已部署）或 "opencv"（CPU，回退用）。
# RKNN 产物精度，决定加载 model/<stem>.<quant>.rknn
DIGIT_INPUT_SIZE = 128            # best.fp16.rknn 固定输入尺寸（train.py imgsz=128）
BLACK_CYLINDER_INPUT_SIZE = 128   # black_best.fp16.rknn 固定输入尺寸
BLACK_CYLINDER_CLASS_NAMES = ("BLACK_CYLINDER",)
BLACK_CYLINDER_RUNTIME = {
    "stream_fps": 30,
    "process_fps": 30,
    "jpeg_quality": 80,
}
