"""实际运行参数：日常调参只修改这个文件。"""

STATE_RING = 0x01
STATE_QR = 0x02
DEFAULT_STATE = STATE_QR

RING_RUNTIME = {
    "width": 320,
    "height": 240,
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
