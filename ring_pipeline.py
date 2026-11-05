"""Ring page pipeline: reference contour view plus independent YOLO view."""
import threading
import time

import cv2

import detector
import runtime_config
import system_config
import yolo
from camera import shared_camera
from view import LatestFrameView
from stm32_serial import SerialOutput, target_offset
from image_output import encode_jpeg


class RingPipeline:
    state_name = "ring_contour_yolo"

    def __init__(self):
        self.camera = shared_camera(device=system_config.RING_CAMERA_DEVICE, name="ring_camera", purpose="圆环圆心检测与数字模型检测", settings=runtime_config.RING_RUNTIME)
        self.contour_view = None
        self.yolo_view = None
        self.yolo_model = None
        self._raw_overlay_jpeg = None
        self._raw_overlay_lock = threading.Lock()
        self.serial_output = SerialOutput()
        # 数字模型结果与圆环结果异步发布；回包时各取最新一份，圆环 seq 仍是唯一的等待条件。
        self.model_output = SerialOutput()

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到圆环摄像头第一帧")
            self.yolo_model = yolo.get_yolo(system_config.MODEL_PATH, input_size=runtime_config.DIGIT_INPUT_SIZE)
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

    def _render_yolo(self, frame, captured_at_ns):
        started = time.perf_counter()
        canvas, detections, _ = self.yolo_model.process(frame)
        self._publish_models(detections, frame.shape, captured_at_ns)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"detections": len(detections)}, elapsed_ms

    def _publish_models(self, detections, frame_shape, captured_at_ns):
        """Box centres as pixel offsets with class = digit label (1..3); empty list clears old results."""
        class_names = self.yolo_model.class_names
        targets = []
        for x1, y1, x2, y2, _conf, cls_id in detections:
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            targets.append((*target_offset(center, frame_shape), int(class_names[cls_id])))
        self.model_output.publish(targets, captured_at_ns=captured_at_ns)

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
        """Ring snapshot (drives the request wait) plus the latest digit-model targets as ``models``."""
        ring = self.serial_output.snapshot()
        models = self.model_output.snapshot()
        return {**ring, "models": models["targets"], "models_captured_at_ns": models["captured_at_ns"]}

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
        with self._raw_overlay_lock:
            self._raw_overlay_jpeg = None
