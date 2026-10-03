"""状态 0x01：原有圆环/Hough/YOLO处理。"""
import time

import cv2

import detector
import yolo
from camera import CameraSession
from view import LatestFrameView
import system_config
import runtime_config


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

    def _render_hough(self, frame):
        started = time.perf_counter()
        canvas, circles, _ = detector.process(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"circles": 0 if circles is None else len(circles)}, elapsed_ms

    def _render_yolo(self, frame):
        started = time.perf_counter()
        canvas, detections, _ = self.yolo_model.process(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"detections": len(detections)}, elapsed_ms

    def raw_jpeg(self):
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
        self.camera.stop()


