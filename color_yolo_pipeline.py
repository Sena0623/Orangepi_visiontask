"""Six-color YOLO state: display every detection and publish them for the serial worker."""
import time

import cv2

import runtime_config
import system_config
import yolo
from camera import shared_camera
from stm32_serial import SerialOutput, target_offset
from view import LatestFrameView


class ColorYoloPipeline:
    state_name = "color_yolo"

    def __init__(self):
        self.camera = shared_camera(device=system_config.RING_CAMERA_DEVICE, name="color_yolo_camera", purpose="六色物料YOLO识别", settings=runtime_config.COLOR_YOLO_RUNTIME)
        self.model = None
        self.display_view = None
        self.serial_output = SerialOutput()
        self.last_result = {"detections": []}

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到六色YOLO摄像头第一帧")
            self.model = yolo.get_yolo(system_config.COLOR_YOLO_MODEL_PATH, runtime_config.COLOR_YOLO_CLASS_NAMES, input_size=128)
            settings = runtime_config.COLOR_YOLO_RUNTIME
            self.display_view = LatestFrameView("color-yolo-display", self.camera, self._render, settings["process_fps"], settings["jpeg_quality"], system_config.COLOR_YOLO_CPU)
            self.display_view.start()
        except Exception:
            self.stop()
            raise

    def _render(self, frame, captured_at_ns):
        started = time.perf_counter()
        # Use inference only here. The generic Yolo.process() already draws a
        # complete overlay; calling it and drawing again caused double boxes.
        inference_started = time.perf_counter()
        detections = self.model.infer(frame)
        inference_ms = (time.perf_counter() - inference_started) * 1000.0
        canvas = cv2.resize(
            frame, None, fx=self.model.upscale, fy=self.model.upscale,
            interpolation=cv2.INTER_LINEAR,
        )
        targets = []
        for x1, y1, x2, y2, _confidence, class_id in detections:
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            item_id = runtime_config.COLOR_YOLO_CLASS_TO_TASK1_ID[class_id]
            targets.append((item_id, *target_offset(center, frame.shape)))
        self.serial_output.publish(targets, captured_at_ns=captured_at_ns)

        self.last_result = {"detections": []}
        for x1, y1, x2, y2, confidence, class_id in detections:
            p1 = (int(x1 * self.model.upscale), int(y1 * self.model.upscale))
            p2 = (int(x2 * self.model.upscale), int(y2 * self.model.upscale))
            color = (255, 128, 0)
            cv2.rectangle(canvas, p1, p2, color, 2)
            label = "%s %.2f" % (runtime_config.COLOR_YOLO_CLASS_NAMES[class_id], confidence)
            cv2.putText(canvas, label, (p1[0], max(18, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            self.last_result["detections"].append({
                "class_id": int(class_id),
                "color": runtime_config.COLOR_YOLO_CLASS_NAMES[class_id],
                "center": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
                "confidence": round(float(confidence), 4),
                "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            })
        cv2.putText(
            canvas,
            "det:%d ms:%.1f fps:%.1f"
            % (len(detections), inference_ms, 1000.0 / max(inference_ms, 0.001)),
            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, self.last_result, elapsed_ms

    def main_jpeg(self):
        return self.display_view.get_jpeg() if self.display_view else None

    def serial_result(self):
        return self.serial_output.snapshot()

    def status(self):
        return {"state": runtime_config.STATE_COLOR_YOLO, "name": self.state_name, "camera": self.camera.status(), "display": self.display_view.status() if self.display_view else {}, **self.last_result}

    def result_json(self):
        return self.last_result

    def stop(self):
        if self.display_view:
            self.display_view.stop()
        self.display_view = None
        self.model = None
