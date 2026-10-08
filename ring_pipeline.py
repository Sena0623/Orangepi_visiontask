"""Ring page pipeline: reference contour view plus independent YOLO view."""
import logging
import threading
import time

import cv2

import detector
import runtime_config
import system_config
import yolo
from camera import CameraSession
from view import LatestFrameView
from stm32_serial import close_uart, uart

log = logging.getLogger("ring_pipeline")
RING_MM_PER_PIXEL = 0.57
TASK2_NUMBER_ID = 1   # 手动指定要发送的数字对象编号：1、2 或 3
RING_INDEX = 0        # 手动指定圆环索引：0 表示第一个候选圆环


class RingPipeline:
    state_name = "ring_contour_yolo"

    def __init__(self):
        self.camera = CameraSession(
            "ring_camera",
            "圆环圆心检测与数字模型检测",
            system_config.RING_CAMERA_DEVICE,
            runtime_config.RING_RUNTIME,
        )
        self.contour_view = None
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
                raise RuntimeError("5秒内未读到圆环摄像头第一帧")
            self.yolo_model = yolo.Yolo(system_config.MODEL_PATH)
            settings = runtime_config.RING_RUNTIME
            self.contour_view = LatestFrameView(
                "ring-contour",
                self.camera,
                self._render_contour,
                settings["contour_fps"],
                settings["jpeg_quality"],
                system_config.RING_CONTOUR_CPU,
            )
            self.yolo_view = LatestFrameView(
                "ring-yolo",
                self.camera,
                self._render_yolo,
                settings["yolo_fps"],
                settings["jpeg_quality"],
                system_config.RING_YOLO_CPU,
            )
            self.contour_view.start()
            self.yolo_view.start()
        except Exception:
            self.stop()
            raise

    def _send_task2_ring_center(self, detection):
        """Send the selected ring center as task-2 coordinates."""
        centers = detection.get("centers", [])
        if not centers:
            return
        if RING_INDEX < 0 or RING_INDEX >= len(centers):
            return

        center_x, center_y = centers[RING_INDEX]
        target_x, target_y = runtime_config.VISION_TARGET_CENTER
        x_mm = round((center_x - target_x) * 1)
        y_mm = round(-(center_y - target_y) * 1)

        try:
            uart(TASK2_NUMBER_ID, x_mm, y_mm, task_id=2)
        except Exception as exc:
            now = time.monotonic()
            if now - self._last_uart_error_time >= 5.0:
                log.warning("STM32 USB serial send failed: %s", exc)
                self._last_uart_error_time = now

    def _update_raw_overlay(self, frame):
        """Draw the configurable target center on the raw camera stream."""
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
                * min(frame_width / float(base_width), frame_height / float(base_height))
            )),
        )
        guide_color = (0, 255, 255)
        cv2.circle(canvas, guide_center, guide_radius, guide_color, 1)
        cv2.drawMarker(canvas, guide_center, guide_color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        encoded, buffer = cv2.imencode(
            ".jpg", canvas,
            [cv2.IMWRITE_JPEG_QUALITY, runtime_config.RING_RUNTIME["jpeg_quality"]],
        )
        if encoded:
            with self._raw_overlay_lock:
                self._raw_overlay_jpeg = buffer.tobytes()

    def _render_contour(self, frame):
        started = time.perf_counter()
        self._update_raw_overlay(frame)
        canvas, detection, _ = detector.process(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {
            "detector": detection["detector"],
            "center": detection["center"],
            "ellipse": detection["ellipse"],
            "candidates": detection["candidate_count"],
            "group_support": detection["group_support"],
            "detection": detection,
        }, elapsed_ms

    def _render_yolo(self, frame):
        started = time.perf_counter()
        canvas, detections, _ = self.yolo_model.process(frame)

        # YOLO 只负责保持数字识别画面；串口发送使用圆环检测得到的圆心。
        _, ring_detection, _ = detector.process(frame)
        self._send_task2_ring_center(ring_detection)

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

    def contour_jpeg(self):
        return self.contour_view.get_jpeg() if self.contour_view else None

    def yolo_jpeg(self):
        return self.yolo_view.get_jpeg() if self.yolo_view else None

    def status(self):
        return {
            "state": runtime_config.STATE_RING,
            "name": self.state_name,
            "camera": self.camera.status(),
            "contour": self.contour_view.status() if self.contour_view else {},
            "yolo": self.yolo_view.status() if self.yolo_view else {},
        }

    def stop(self):
        for view in (self.contour_view, self.yolo_view):
            if view:
                view.stop()
        self.contour_view = None
        self.yolo_view = None
        self.yolo_model = None
        self._number_history = []
        self.camera.stop()
        with self._raw_overlay_lock:
            self._raw_overlay_jpeg = None
        close_uart()
