"""Black cylinder state 0x06: single-class YOLO on the QR camera, shown locally only.

The result is kept for the debug window and /health; it is never published to the serial worker.
"""
import time

import runtime_config
import system_config
import yolo
from camera import shared_camera
from stm32_serial import SerialOutput
from view import LatestFrameView


class BlackCylinderPipeline:
    state_name = "black_cylinder"

    def __init__(self):
        self.camera = shared_camera(
            device=system_config.QR_CAMERA_DEVICE,
            name="black_cylinder_camera",
            purpose="黑色圆柱模型识别",
            settings=runtime_config.BLACK_CYLINDER_RUNTIME,
        )
        self.model = None
        self.display_view = None
        self.serial_output = SerialOutput()
        self.last_result = {"detections": []}

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到黑色圆柱摄像头第一帧")
            self.model = yolo.get_yolo(
                system_config.BLACK_CYLINDER_MODEL_PATH,
                runtime_config.BLACK_CYLINDER_CLASS_NAMES,
                input_size=runtime_config.BLACK_CYLINDER_INPUT_SIZE,
            )
            settings = runtime_config.BLACK_CYLINDER_RUNTIME
            self.display_view = LatestFrameView(
                "black-cylinder-display",
                self.camera,
                self._render,
                settings["process_fps"],
                settings["jpeg_quality"],
                system_config.BLACK_CYLINDER_CPU,
            )
            self.display_view.start()
        except Exception:
            self.stop()
            raise

    def _render(self, frame, _captured_at_ns):
        started = time.perf_counter()
        canvas, detections, _ = self.model.process(frame)
        names = runtime_config.BLACK_CYLINDER_CLASS_NAMES
        self.last_result = {
            "detections": [
                {
                    "class_id": int(class_id),
                    "label": names[class_id],
                    "center": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
                    "confidence": round(float(confidence), 4),
                    "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                }
                for x1, y1, x2, y2, confidence, class_id in detections
            ],
        }
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, self.last_result, elapsed_ms

    def main_jpeg(self):
        return self.display_view.get_jpeg() if self.display_view else None

    def serial_result(self):
        return self.serial_output.snapshot()

    def result_json(self):
        return self.last_result

    def status(self):
        return {
            "state": runtime_config.STATE_BLACK_CYLINDER,
            "name": self.state_name,
            "camera": self.camera.status(),
            "display": self.display_view.status() if self.display_view else {},
            "detection_count": len(self.last_result["detections"]),
        }

    def stop(self):
        if self.display_view:
            self.display_view.stop()
        self.display_view = None
        self.model = None
        self.camera.stop()
