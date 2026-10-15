"""状态 0x03：六色圆形物块识别。"""
import logging
import time

import cv2
import numpy as np

import runtime_config
import system_config
from camera import CameraSession
from view import LatestFrameView
from stm32_serial import SerialOutput, target_offset

log = logging.getLogger("color_pipeline")


def openmv_lab_to_opencv_bounds(threshold):
    """Convert OpenMV LAB editor values to OpenCV 8-bit LAB bounds."""
    l_min, l_max, a_min, a_max, b_min, b_max = threshold
    return (
        int(round(l_min * 255.0 / 100.0)),
        int(round(l_max * 255.0 / 100.0)),
        int(a_min + 128),
        int(a_max + 128),
        int(b_min + 128),
        int(b_max + 128),
    )


class ColorPipeline:
    state_name = "color"

    def __init__(self):
        self.camera = CameraSession(
            "color_camera",
            "六色圆形物块识别（复用原有圆环摄像头）",
            system_config.RING_CAMERA_DEVICE,
            runtime_config.COLOR_RUNTIME,
        )
        self.lab_bounds = tuple(
            openmv_lab_to_opencv_bounds(threshold)
            for threshold in runtime_config.COLOR_THRESHOLDS_LAB
        )
        self.display_view = None
        self.objects = []
        self.serial_output = SerialOutput()

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到六色物块摄像头第一帧")
            settings = runtime_config.COLOR_RUNTIME
            self.display_view = LatestFrameView(
                "color-display",
                self.camera,
                self._render,
                settings["process_fps"],
                settings["jpeg_quality"],
                system_config.COLOR_CPU,
            )
            self.display_view.start()
        except Exception:
            self.stop()
            raise

    @staticmethod
    def _candidate(mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, width, height = cv2.boundingRect(contour)
            if width <= 0 or height <= 0 or area < runtime_config.COLOR_AREA_THRESHOLD:
                continue
            pixel_count = cv2.countNonZero(mask[y:y + height, x:x + width])
            if pixel_count < runtime_config.COLOR_PIXELS_THRESHOLD:
                continue
            aspect = min(width, height) / float(max(width, height))
            fill = pixel_count / float(width * height)
            if aspect < runtime_config.MIN_COLOR_ASPECT or fill < runtime_config.MIN_COLOR_FILL:
                continue
            candidates.append({
                "rect": (x, y, width, height),
                "center": (x + width // 2, y + height // 2),
                "pixels": int(pixel_count),
                "aspect": aspect,
                "fill": fill,
            })
        return candidates

    def _detect(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        objects = []
        for index, threshold in enumerate(self.lab_bounds):
            l_min, l_max, a_min, a_max, b_min, b_max = threshold
            lower = np.array((l_min, a_min, b_min), dtype=np.uint8)
            upper = np.array((l_max, a_max, b_max), dtype=np.uint8)
            mask = cv2.inRange(lab, lower, upper)
            for candidate in self._candidate(mask):
                candidate["color_index"] = index
                candidate["color"] = runtime_config.COLOR_NAMES[index]
                objects.append(candidate)
        return objects

    def _render(self, frame, captured_at_ns):
        started = time.perf_counter()
        canvas = frame.copy()
        objects = self._detect(frame)
        self.objects = objects
        self.serial_output.publish(
            [
                (runtime_config.COLOR_TASK_IDS[item["color_index"]], *target_offset(item["center"], frame.shape))
                for item in objects
            ],
            captured_at_ns=captured_at_ns,
        )
        for item in objects:
            x, y, width, height = item["rect"]
            cx, cy = item["center"]
            draw_color = (0, 255, 0)
            cv2.rectangle(canvas, (x, y), (x + width, y + height), draw_color, 2)
            cv2.drawMarker(canvas, (cx, cy), draw_color, cv2.MARKER_CROSS, 12, 2)
            label = "%s center=(%d,%d)" % (item["color"], cx, cy)
            label_y = max(18, y - 6)
            cv2.putText(
                canvas, label[:70], (x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, draw_color, 1, cv2.LINE_AA,
            )
        cv2.putText(
            canvas,
            "COLOR OBJECTS: %d  PROCESS: %.1f FPS"
            % (len(objects), runtime_config.COLOR_RUNTIME["process_fps"]),
            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, {"objects": self._public_objects(objects)}, elapsed_ms

    @staticmethod
    def _public_objects(objects):
        return [
            {
                "color_index": item["color_index"],
                "color": item["color"],
                "rect": list(item["rect"]),
                "center": list(item["center"]),
                "aspect": round(item["aspect"], 3),
                "fill": round(item["fill"], 3),
            }
            for item in objects
        ]

    def main_jpeg(self):
        return self.display_view.get_jpeg() if self.display_view else None

    def serial_result(self):
        return self.serial_output.snapshot()

    def status(self):
        return {
            "state": runtime_config.STATE_COLOR,
            "name": self.state_name,
            "camera": self.camera.status(),
            "display": self.display_view.status() if self.display_view else {},
            "objects": self._public_objects(self.objects),
        }

    def stop(self):
        if self.display_view:
            self.display_view.stop()
        self.display_view = None
        self.camera.stop()
