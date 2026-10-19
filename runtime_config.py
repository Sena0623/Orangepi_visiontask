"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
STATE_COLOR = 0x03
STATE_COLOR_YOLO = 0x04
# 手动规划状态：给定该状态时发送障碍坐标（mm），规划在 32 位端完成，没有摄像头 pipeline。
STATE_MANUAL_PLAN = 0x05
TASK_MANUAL_PLAN = STATE_MANUAL_PLAN  # 串口帧中的任务编号
# 0x06 自动观察：编号保留，本阶段尚未实现。
MANUAL_PLAN_MAX_OBSTACLES = 16
DEFAULT_STATE = STATE_RING
SCAN_STATE = STATE_QR              # 本地扫码显示模式使用的后台 pipeline
DEBUG_DEFAULT_STATE = DEFAULT_STATE  # 本地调试模式进入时使用的识别状态
LONG_PRESS_SECONDS = 1.0
LONG_PRESS_MOVE_TOLERANCE_PX = 20

# Ring algorithm and task-2 output. Coordinates are CURRENT-FRAME pixels.
RING_DETECTOR_METHOD = "contour"  # "contour" | "hough"
RING_TARGET_CENTER_RATIO = (0.5, 0.5)
RING_CENTER_MARKER_RADIUS = 4  # display-only, pixels
TASK2_NUMBER_ID = 1           # manual number ID: 1..3
RING_INDEX = 0                # candidate list index, not a persistent target ID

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

RING_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 60,
    "contour_fps": 60,  # both contour and Hough processing; key kept for API compatibility
    "yolo_fps": 60,
    "jpeg_quality": 80,
}

QR_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 60,
    "decode_fps": 8,
    "jpeg_quality": 80,
}

COLOR_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 60,
    "jpeg_quality": 80,
    "process_fps": 60,
}

COLOR_YOLO_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 30,
    "stream_fps": 30,
    "process_fps": 4,
    "jpeg_quality": 80,
}

COLOR_YOLO_CLASS_NAMES = (
    "BLACK", "BLUE", "GREEN", "LIGHT BLUE", "RED", "YELLOW",
)
COLOR_YOLO_CLASS_TO_TASK1_ID = (1, 2, 3, 4, 5, 6)
COLOR_YOLO_STABLE_FRAMES = 1
COLOR_YOLO_STABLE_TOLERANCE = 50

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

STABILITY_WINDOW = 5
STABILITY_TOLERANCE = 4
STABILITY_EXIT_WINDOW = 5
STABILITY_EXIT_TOLERANCE = 4
STABILITY_EXIT_FRAMES = 2

# Task-1 preserves its own pixel target, mm/px conversion and lock radius.
TASK1_TARGET_CENTER = (154, 117)
TASK1_MM_PER_PIXEL = 98.0 / 112.0
TASK1_LOCK_RADIUS = 15

# Standalone tools: CLI arguments override these defaults.
CAPTURE_RUNTIME = {
    "cam": 3, "width": 320, "height": 240,
    "dir": "datasets", "save_format": "raw", "jpeg_quality": 95,
    "preview_fps": 15, "burst_interval": 1.0, "burst_max": 0,
}
CAPTURE_OVERSAT_LEVEL = 250
CAPTURE_PREVIEW_QUALITY = 80
CAPTURE_MIN_FREE_MB = 100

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
