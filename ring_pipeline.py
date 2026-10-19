"""Ring page pipeline: reference contour view plus independent YOLO view."""
import threading
import time

import cv2

import detector
import runtime_config
import system_config
import yolo
from camera import CameraSession
from view import LatestFrameView
from stm32_serial import SerialOutput, target_offset
from image_output import encode_jpeg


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
        self._raw_overlay_jpeg = None
        self._raw_overlay_lock = threading.Lock()
        self.serial_output = SerialOutput()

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

    @staticmethod
    def target_center(frame_shape):
        """Shared center for the display marker and serial pixel offsets."""
        height, width = frame_shape[:2]
        ratio_x, ratio_y = runtime_config.RING_TARGET_CENTER_RATIO
        return width * ratio_x, height * ratio_y

    def _update_raw_overlay(self, frame):
        """Draw the configurable target center on the raw camera stream."""
        canvas = frame.copy()
        target_x, target_y = self.target_center(frame.shape)
        guide_center = (int(round(target_x)), int(round(target_y)))
        guide_radius = runtime_config.RING_CENTER_MARKER_RADIUS
        guide_color = (0, 255, 255)
        cv2.circle(canvas, guide_center, guide_radius, guide_color, 1)
        cv2.drawMarker(canvas, guide_center, guide_color, cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
        jpeg = encode_jpeg(canvas, runtime_config.RING_RUNTIME["jpeg_quality"])
        if jpeg is None:
            raise RuntimeError("Center overlay JPEG encoding failed")
        with self._raw_overlay_lock:
            self._raw_overlay_jpeg = jpeg

    def _render_contour(self, frame, captured_at_ns):
        started = time.perf_counter()
        self._update_raw_overlay(frame)
        canvas, detection, _ = detector.process(frame)
        targets = [
            (index, *target_offset(center, frame.shape))
            for index, center in enumerate(detection["centers"], 1)
        ]
        self.serial_output.publish(targets, captured_at_ns=captured_at_ns)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {
            "detector": detection["detector"],
            "center": detection["center"],
            "ellipse": detection["ellipse"],
            "candidates": detection["candidate_count"],
            "group_support": detection["group_support"],
            "detection": detection,
        }, elapsed_ms

    def _render_yolo(self, frame, _captured_at_ns):
        started = time.perf_counter()
        canvas, detections, _ = self.yolo_model.process(frame)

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

    def serial_result(self):
        return self.serial_output.snapshot()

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
        self.camera.stop()
        with self._raw_overlay_lock:
            self._raw_overlay_jpeg = None
