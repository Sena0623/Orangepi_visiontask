"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
STATE_COLOR = 0x03
DEFAULT_STATE = STATE_COLOR

# Ring algorithm and task-2 output. Coordinates are CURRENT-FRAME pixels.
RING_DETECTOR_METHOD = "hough"  # "contour" | "hough"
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
    "width": 640,
    "height": 480,
    "capture_fps": 30,
    "stream_fps": 30,
    "contour_fps": 20,  # both contour and Hough processing; key kept for API compatibility
    "yolo_fps": 10,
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
    "capture_fps": 60,
    "stream_fps": 30,
    "jpeg_quality": 80,
    "process_fps": 20,
}

COLOR_NAMES = ("RED", "YELLOW", "BLUE", "GREEN", "BLACK", "LIGHT BLUE")
COLOR_THRESHOLDS_LAB = (
    (0, 100, 20, 127, -3, 127),
    (0, 100, -17, -1, 19, 127),
    (0, 100, 3, 46, -72, -6),
    (0, 100, -128, -21, -128, 127),
    (0, 27, -128, 7, -12, 127),
    (0, 100, 3, 46, -72, -6),
)

COLOR_PIXELS_THRESHOLD_MAX = 1000
COLOR_PIXELS_THRESHOLD_MIN = 200
COLOR_AREA_THRESHOLD_MAX = 1000
COLOR_AREA_THRESHOLD_MIN = 100
MIN_COLOR_ASPECT = 0.80
MIN_COLOR_FILL = 0.30

STABILITY_WINDOW = 5
STABILITY_TOLERANCE = 4
STABILITY_EXIT_WINDOW = 5
STABILITY_EXIT_TOLERANCE = 4
STABILITY_EXIT_FRAMES = 2

# Task-1 preserves its own pixel target, mm/px conversion and lock radius.
TASK1_TARGET_CENTER = (160, 120)
TASK1_MM_PER_PIXEL = 1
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
