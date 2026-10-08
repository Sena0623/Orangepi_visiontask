"""Shared HTTP output; callers retain ownership of frames and processing."""
import time

from flask import Response


MJPEG_TYPE = "multipart/x-mixed-replace; boundary=frame"


def mjpeg_stream(get_image, interval, idle_interval=0.05):
    while True:
        image = get_image()
        if image is None:
            time.sleep(idle_interval)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + image + b"\r\n"
        time.sleep(max(0.0, interval))


def video_response(get_image, fps):
    return Response(mjpeg_stream(get_image, 1.0 / max(1, fps) - 0.005),
                    mimetype=MJPEG_TYPE)


def jpeg_response(image):
    if image is None:
        return "no frame yet", 503
    return Response(image, mimetype="image/jpeg")
