"""Standalone rectangle-shape scale calibrator for the Orange Pi camera."""
import argparse
from collections import deque
import math
import os
import statistics
import threading
import time

import cv2
import numpy as np
from web.calibration import create_app as make_app
from image_output import encode_jpeg
import runtime_config

import system_config

KNOWN_RECTANGLE_SIZE_MM = runtime_config.CALIBRATION_RUNTIME["known_size_mm"]
DEFAULT_HOST = system_config.HOST
DEFAULT_PORT = system_config.CALIBRATION_PORT
DEFAULT_WIDTH = runtime_config.CALIBRATION_RUNTIME["width"]
DEFAULT_HEIGHT = runtime_config.CALIBRATION_RUNTIME["height"]
DEFAULT_FPS = runtime_config.CALIBRATION_RUNTIME["fps"]

# Shape-only detection parameters. No color threshold is used.
MIN_CONTOUR_AREA = runtime_config.CALIBRATION_MIN_CONTOUR_AREA
MIN_RECTANGULARITY = runtime_config.CALIBRATION_MIN_RECTANGULARITY
MIN_SQUARE_ASPECT = runtime_config.CALIBRATION_MIN_SQUARE_ASPECT
APPROX_EPSILON_RATIO = runtime_config.CALIBRATION_APPROX_EPSILON_RATIO
CANNY_LOW = runtime_config.CALIBRATION_CANNY_LOW
CANNY_HIGH = runtime_config.CALIBRATION_CANNY_HIGH
MORPH_KERNEL_SIZE = runtime_config.CALIBRATION_MORPH_KERNEL_SIZE
MORPH_CLOSE_ITERATIONS = runtime_config.CALIBRATION_MORPH_CLOSE_ITERATIONS
STABLE_HISTORY_SIZE = runtime_config.CALIBRATION_STABLE_HISTORY_SIZE
JPEG_QUALITY = runtime_config.CALIBRATION_JPEG_QUALITY


def order_box_points(points):
    points = np.asarray(points, dtype=np.float32)
    center = points.mean(axis=0)
    order = sorted(
        range(len(points)),
        key=lambda i: math.atan2(
            float(points[i][1] - center[1]),
            float(points[i][0] - center[0]),
        ),
    )
    return points[order]


def edge_lengths(corners):
    return [
        float(np.linalg.norm(corners[(i + 1) % 4] - corners[i]))
        for i in range(4)
    ]


def measure_corners(corners, known_size_mm):
    lengths = edge_lengths(corners)
    average_pixels = sum(lengths) / 4.0
    if average_pixels <= 0:
        return None
    return {
        "edges_px": lengths,
        "average_px": average_pixels,
        "pixels_per_mm": average_pixels / known_size_mm,
        "mm_per_pixel": known_size_mm / average_pixels,
    }


def _candidate_from_contour(contour, frame_shape, known_size_mm=KNOWN_RECTANGLE_SIZE_MM):
    area = float(cv2.contourArea(contour))
    if area < MIN_CONTOUR_AREA:
        return None
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return None

    polygon = cv2.approxPolyDP(
        contour, APPROX_EPSILON_RATIO * perimeter, True
    )
    if len(polygon) < 4 or not cv2.isContourConvex(polygon):
        return None

    rectangle = cv2.minAreaRect(contour)
    (cx, cy), (width, height), angle = rectangle
    if width <= 1 or height <= 1:
        return None
    rect_area = float(width * height)
    rectangularity = area / rect_area
    aspect = min(width, height) / max(width, height)
    if rectangularity < MIN_RECTANGULARITY or aspect < MIN_SQUARE_ASPECT:
        return None

    corners = order_box_points(cv2.boxPoints(rectangle))
    measurement = measure_corners(corners, known_size_mm)
    if measurement is None:
        return None

    frame_height, frame_width = frame_shape[:2]
    center_distance2 = (
        (cx - frame_width / 2.0) ** 2
        + (cy - frame_height / 2.0) ** 2
    )
    return {
        "contour_area": area,
        "rectangularity": rectangularity,
        "aspect": aspect,
        "angle": float(angle),
        "center": (float(cx), float(cy)),
        "corners": corners,
        "center_distance2": center_distance2,
        "measurement": measurement,
    }


def detect_rectangle(frame, known_size_mm=KNOWN_RECTANGLE_SIZE_MM):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, runtime_config.CALIBRATION_BLUR_KERNEL, 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, MORPH_KERNEL_SIZE
    )
    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel,
        iterations=MORPH_CLOSE_ITERATIONS,
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    for contour in contours:
        candidate = _candidate_from_contour(contour, frame.shape, known_size_mm)
        if candidate is not None:
            candidates.append(candidate)

    if not candidates:
        return None, edges

    candidates.sort(
        key=lambda item: (
            -item["contour_area"],
            item["center_distance2"],
        )
    )
    return candidates[0], edges


def annotate(frame, candidate, stable_average_px, known_size_mm):
    canvas = frame.copy()
    if candidate is None:
        cv2.putText(
            canvas, "NO VALID RECTANGLE", (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
            cv2.LINE_AA,
        )
        return canvas

    corners = candidate["corners"]
    measurement = candidate["measurement"]
    color = (0, 220, 0)
    points = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(canvas, [points], True, color, 2, cv2.LINE_AA)
    for point in corners.astype(np.int32):
        cv2.circle(canvas, tuple(point), 5, (0, 0, 255), -1)

    for i, length in enumerate(measurement["edges_px"]):
        p1 = corners[i]
        p2 = corners[(i + 1) % 4]
        mid = ((p1 + p2) / 2.0).astype(np.int32)
        cv2.putText(
            canvas, "%.1f px" % length,
            (int(mid[0]) + 4, int(mid[1]) - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1,
            cv2.LINE_AA,
        )

    lines = [
        "avg: %.2f px" % measurement["average_px"],
        "px/mm: %.5f" % measurement["pixels_per_mm"],
        "mm/px: %.6f" % measurement["mm_per_pixel"],
    ]
    if stable_average_px is not None:
        lines.extend([
            "stable avg: %.2f px" % stable_average_px,
            "stable px/mm: %.5f" % (stable_average_px / known_size_mm),
            "stable mm/px: %.6f" % (known_size_mm / stable_average_px),
        ])
    for index, line in enumerate(lines):
        cv2.putText(
            canvas, line, (10, 28 + index * 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
            cv2.LINE_AA,
        )
    return canvas


class CalibrationStream:
    def __init__(self, camera_device, width, height, fps, known_size_mm):
        self.camera_device = camera_device
        self.width = width
        self.height = height
        self.fps = fps
        self.known_size_mm = known_size_mm
        self.cap = None
        self.thread = None
        self.running = False
        self.lock = threading.Lock()
        self.jpeg = None
        self.metrics = {
            "ok": False,
            "status": "not_started",
            "camera": camera_device,
            "known_size_mm": known_size_mm,
        }
        self.history = deque(maxlen=STABLE_HISTORY_SIZE)

    def start(self):
        if not os.path.exists(self.camera_device):
            raise RuntimeError("camera path does not exist: " + self.camera_device)
        self.cap = cv2.VideoCapture(self.camera_device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise RuntimeError(
                "camera cannot be opened (it may be occupied by cam_demo): "
                + self.camera_device
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.running = True
        self.thread = threading.Thread(
            target=self._read_loop,
            name="scale-calibrator-camera",
            daemon=True,
        )
        self.thread.start()

    def _read_loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                with self.lock:
                    self.metrics = {
                        "ok": False,
                        "status": "camera_read_failed",
                        "camera": self.camera_device,
                        "known_size_mm": self.known_size_mm,
                    }
                time.sleep(0.05)
                continue

            candidate, _ = detect_rectangle(frame, self.known_size_mm)
            stable_average = None
            if candidate is not None:
                average_px = candidate["measurement"]["average_px"]
                self.history.append(average_px)
                stable_average = statistics.fmean(self.history)
                metrics = {
                    "ok": True,
                    "status": "rectangle_detected",
                    "camera": self.camera_device,
                    "known_size_mm": self.known_size_mm,
                    "edges_px": [round(x, 2) for x in candidate["measurement"]["edges_px"]],
                    "average_px": round(average_px, 3),
                    "pixels_per_mm": round(average_px / self.known_size_mm, 6),
                    "mm_per_pixel": round(self.known_size_mm / average_px, 8),
                    "stable_average_px": round(stable_average, 3),
                    "stable_pixels_per_mm": round(stable_average / self.known_size_mm, 6),
                    "stable_mm_per_pixel": round(self.known_size_mm / stable_average, 8),
                    "rectangularity": round(candidate["rectangularity"], 3),
                    "aspect": round(candidate["aspect"], 3),
                }
            else:
                metrics = {
                    "ok": False,
                    "status": "NO VALID RECTANGLE",
                    "camera": self.camera_device,
                    "known_size_mm": self.known_size_mm,
                }

            display = annotate(
                frame, candidate, stable_average, self.known_size_mm
            )
            jpeg = encode_jpeg(display, JPEG_QUALITY)
            if jpeg is None:
                raise RuntimeError("Calibration JPEG encoding failed")
            with self.lock:
                self.jpeg = jpeg
                self.metrics = metrics

    def get_jpeg(self):
        with self.lock:
            return self.jpeg

    def get_metrics(self):
        with self.lock:
            return dict(self.metrics)

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def run_self_test():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    rectangle = ((320, 240), (240, 240), 23.0)
    corners = cv2.boxPoints(rectangle).astype(np.int32)
    cv2.fillConvexPoly(frame, corners, (255, 255, 255))
    candidate, _ = detect_rectangle(frame, KNOWN_RECTANGLE_SIZE_MM)
    if candidate is None:
        raise AssertionError("synthetic rectangle was not detected")
    measured = candidate["measurement"]
    if max(measured["edges_px"]) - min(measured["edges_px"]) > 3.0:
        raise AssertionError("synthetic edge lengths are inconsistent")
    if abs(measured["average_px"] - 240.0) > 4.0:
        raise AssertionError(
            "unexpected synthetic edge length: %.2f" % measured["average_px"]
        )
    if abs(
        measured["pixels_per_mm"] * measured["mm_per_pixel"] - 1.0
    ) > 1e-6:
        raise AssertionError("scale values are not reciprocal")

    empty = np.zeros_like(frame)
    missing, _ = detect_rectangle(empty, KNOWN_RECTANGLE_SIZE_MM)
    if missing is not None:
        raise AssertionError("empty frame produced a rectangle")
    print("scale calibrator self-test: PASS")


def parse_args():
    parser = argparse.ArgumentParser(description="Rectangle scale calibrator")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--camera", default=system_config.RING_CAMERA_DEVICE)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--known-size-mm", type=float, default=KNOWN_RECTANGLE_SIZE_MM)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return 0

    stream = CalibrationStream(
        args.camera, args.width, args.height, args.fps, args.known_size_mm
    )
    try:
        stream.start()
    except Exception as exc:
        print("scale calibrator startup failed: %s" % exc)
        return 1

    app = make_app(stream)
    try:
        print("scale calibrator: http://%s:%d" % (args.host, args.port))
        app.run(
            host=args.host,
            port=args.port,
            threaded=True,
            use_reloader=False,
        )
    finally:
        stream.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
