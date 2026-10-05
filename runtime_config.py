"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
STATE_COLOR = 0x03
DEFAULT_STATE = STATE_RING

# Shared vision coordinate system. Camera-specific coordinates are normalized
# back to this base resolution before calculating STM32 offsets.
VISION_BASE_SIZE = (320, 240)
VISION_TARGET_CENTER = (154, 117)
RING_NUMBER_STABLE_FRAMES = 5
RING_NUMBER_STABLE_TOLERANCE = 50

RING_RUNTIME = {
    "width": 640,
    "height": 480,
    "capture_width": 640,
    "capture_height": 480,
    "capture_fps": 60,
    "stream_fps": 30,
    "hough_fps": 20,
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

# OpenCV LAB ranges. The reference MaixPy thresholds used signed A/B values;
# those values were shifted by +128 for OpenCV's unsigned A/B channels.
# Exact values copied from the OpenMV threshold editor.
# OpenMV: L=0..100, A/B=-128..127. color_pipeline.py converts these
# values to OpenCV's 8-bit LAB representation at runtime.
COLOR_THRESHOLDS_LAB = (
    (0, 100, 16, 127, -26, 127),       # RED
    (0, 100, -20, 26, 14, 127),        # YELLOW
    (0, 100, 1, 127, -128, -21),       # BLUE
    (0, 100, -128, -22, -128, 127),    # GREEN
    (0, 60, -9, 127, -21, 5),          # BLACK
    (0, 100, 1, 127, -128, -22),       # LIGHT BLUE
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

