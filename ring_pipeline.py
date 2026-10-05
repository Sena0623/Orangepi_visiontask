"""状态 0x01：原有圆环/Hough/YOLO处理。"""
import logging
import threading
import time

import cv2

import detector
import yolo
from camera import CameraSession
from view import LatestFrameView
import system_config
import runtime_config
from stm32_serial import close_uart, uart

log = logging.getLogger("ring_pipeline")
RING_MM_PER_PIXEL = 0.85


class RingPipeline:
    state_name = "ring"

    def __init__(self):
        self.camera = CameraSession(
            "ring_camera",
            "原有圆环/Hough/YOLO",
            system_config.RING_CAMERA_DEVICE,
            runtime_config.RING_RUNTIME,
        )
        self.hough_view = None
        self.yolo_view = None
        self.yolo_model = None
        self._number_history = []
        self._last_uart_error_time = 0.0
        self._raw_overlay_jpeg = None
        self._raw_overlay_lock = threading.Lock()

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到原有圆环摄像头第一帧")

            self.yolo_model = yolo.Yolo(system_config.MODEL_PATH)
            settings = runtime_config.RING_RUNTIME
            self.hough_view = LatestFrameView(
                "ring-hough",
                self.camera,
                self._render_hough,
                settings["hough_fps"],
                settings["jpeg_quality"],
                system_config.RING_HOUGH_CPU,
            )
            self.yolo_view = LatestFrameView(
                "ring-yolo",
                self.camera,
                self._render_yolo,
                settings["yolo_fps"],
                settings["jpeg_quality"],
                system_config.RING_YOLO_CPU,
            )
            self.hough_view.start()
            self.yolo_view.start()
        except Exception:
            self.stop()
            raise

    def _stable_number(self, detections, frame_shape):
        if not detections:
            self._number_history = []
            return None

        frame_height, frame_width = frame_shape[:2]
        base_width, base_height = runtime_config.VISION_BASE_SIZE
        target_x, target_y = runtime_config.VISION_TARGET_CENTER

        def base_center(detection):
            x1, y1, x2, y2, _confidence, _class_id = detection
            return (
                ((x1 + x2) / 2.0) * base_width / float(frame_width),
                ((y1 + y2) / 2.0) * base_height / float(frame_height),
            )

        selected = min(
            detections,
            key=lambda detection: (
                (base_center(detection)[0] - target_x) ** 2
                + (base_center(detection)[1] - target_y) ** 2
            ),
        )
        class_id = int(selected[5])
        base_x, base_y = base_center(selected)
        tolerance = runtime_config.RING_NUMBER_STABLE_TOLERANCE

        if self._number_history:
            last_class, last_x, last_y = self._number_history[-1]
            if (
                class_id != last_class
                or abs(base_x - last_x) > tolerance
                or abs(base_y - last_y) > tolerance
            ):
                self._number_history = []

        self._number_history.append((class_id, base_x, base_y))
        self._number_history = self._number_history[
            -runtime_config.RING_NUMBER_STABLE_FRAMES:
        ]
        if len(self._number_history) < runtime_config.RING_NUMBER_STABLE_FRAMES:
            return None

        classes = [item[0] for item in self._number_history]
        xs = [item[1] for item in self._number_history]
        ys = [item[2] for item in self._number_history]
        if (
            len(set(classes)) != 1
            or max(xs) - min(xs) > tolerance
            or max(ys) - min(ys) > tolerance
        ):
            return None

        return class_id, base_x, base_y

    def _send_task2_result(self, detections, frame_shape):
        stable = self._stable_number(detections, frame_shape)
        if stable is None:
            return

        class_id, base_x, base_y = stable
        try:
            number_id = int(yolo.CLASS_NAMES[class_id])
        except (IndexError, TypeError, ValueError):
            return
        if not 1 <= number_id <= 3:
            return

        target_x, target_y = runtime_config.VISION_TARGET_CENTER
        dx = base_x - target_x
        dy = base_y - target_y
        x_mm = round(dx * RING_MM_PER_PIXEL)
        y_mm = round(-dy * RING_MM_PER_PIXEL)
        try:
            uart(number_id, x_mm, y_mm, task_id=2)
            # uart(number_id, 150, -100, task_id=2)
        except Exception as exc:
            now = time.monotonic()
            if now - self._last_uart_error_time >= 5.0:
                log.warning("STM32 USB serial send failed: %s", exc)
                self._last_uart_error_time = now

    def _update_raw_overlay(self, frame):
        canvas = frame.copy()
        base_width, base_height = runtime_config.VISION_BASE_SIZE
        target_x, target_y = runtime_config.VISION_TARGET_CENTER
        frame_height, frame_width = frame.shape[:2]
        guide_center = (
            int(round(target_x * frame_width / float(base_width))),
            int(round(target_y * frame_height / float(base_height))),
        )
        guide_radius = max(
            1,
            int(round(
                runtime_config.STABILITY_TOLERANCE
                * min(
                    frame_width / float(base_width),
                    frame_height / float(base_height),
                )
            )),
        )
        guide_color = (0, 255, 255)
        cv2.circle(canvas, guide_center, guide_radius, guide_color, 1)
        cv2.drawMarker(
            canvas, guide_center, guide_color,
            cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA,
        )
        encoded, buffer = cv2.imencode(
            ".jpg", canvas,
            [cv2.IMWRITE_JPEG_QUALITY, runtime_config.RING_RUNTIME["jpeg_quality"]],
        )
        if encoded:
            with self._raw_overlay_lock:
                self._raw_overlay_jpeg = buffer.tobytes()

    def _render_hough(self, frame):
        started = time.perf_counter()
        self._update_raw_overlay(frame)
        canvas, circles, _ = detector.process(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"circles": 0 if circles is None else len(circles)}, elapsed_ms

    def _render_yolo(self, frame):
        started = time.perf_counter()
        canvas, detections, _ = self.yolo_model.process(frame)
        self._send_task2_result(detections, frame.shape)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"detections": len(detections)}, elapsed_ms

    def raw_jpeg(self):
        with self._raw_overlay_lock:
            jpeg = self._raw_overlay_jpeg
        if jpeg is not None:
            return jpeg
        return self.camera.get_jpeg(runtime_config.RING_RUNTIME["jpeg_quality"])

    def main_jpeg(self):
        return self.raw_jpeg()

    def hough_jpeg(self):
        return self.hough_view.get_jpeg() if self.hough_view else None

    def yolo_jpeg(self):
        return self.yolo_view.get_jpeg() if self.yolo_view else None

    def status(self):
        return {
            "state": runtime_config.STATE_RING,
            "name": self.state_name,
            "camera": self.camera.status(),
            "hough": self.hough_view.status() if self.hough_view else {},
            "yolo": self.yolo_view.status() if self.yolo_view else {},
        }

    def stop(self):
        for view in (self.hough_view, self.yolo_view):
            if view:
                view.stop()
        self.hough_view = None
        self.yolo_view = None
        self.yolo_model = None
        self._number_history = []
        self.camera.stop()
        with self._raw_overlay_lock:
            self._raw_overlay_jpeg = None
        close_uart()


