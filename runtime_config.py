"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
STATE_COLOR = 0x03
DEFAULT_STATE = STATE_RING

# YOLO task-2 serial coordinate/stability settings.
VISION_BASE_SIZE = (320, 240)
VISION_TARGET_CENTER = (160, 120)
RING_NUMBER_STABLE_FRAMES = 5
RING_NUMBER_STABLE_TOLERANCE = 50


# Reference ring_detector.py parameters.
RING_CONTOUR_MIN_AREA = 300
RING_CONTOUR_MAX_AREA = 50000
RING_CONTOUR_MIN_CIRCULARITY = 0.65
RING_CONTOUR_MIN_AXIS_RATIO = 0.55
RING_CONCENTRIC_CENTER_TOLERANCE = 20


RING_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_width": 320,
    "capture_height": 240,
    "capture_fps": 30,
    "stream_fps": 30,
    "contour_fps": 20,
    "yolo_fps": 4,
    "jpeg_quality": 80,
}

QR_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_fps": 60,
    "stream_fps": 30,
    "decode_fps": 8,
    "jpeg_quality": 80,
}

COLOR_RUNTIME = {
    "width": 320,
    "height": 240,
    "capture_width": 320,
    "capture_height": 240,
    "capture_fps": 60,
    "stream_fps": 30,
    "jpeg_quality": 80,
    "process_fps": 20,
}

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
