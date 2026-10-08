"""Six-color YOLO state: display detections and drive task-1 serial output."""
import logging
import time

import cv2

import runtime_config
import system_config
import yolo
from camera import CameraSession
from stm32_serial import close_uart, uart
from view import LatestFrameView

log = logging.getLogger("color_yolo_pipeline")


class ColorYoloPipeline:
    state_name = "color_yolo"

    def __init__(self):
        self.camera = CameraSession("color_yolo_camera", "六色物料YOLO识别", system_config.RING_CAMERA_DEVICE, runtime_config.COLOR_YOLO_RUNTIME)
        self.model = None
        self.display_view = None
        self._history = []
        self._last_uart_error_time = 0.0
        self.last_result = {"detections": [], "selected": None, "serial": None}

    def start(self):
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到六色YOLO摄像头第一帧")
            self.model = yolo.Yolo(system_config.COLOR_YOLO_MODEL_PATH,
                                runtime_config.COLOR_YOLO_CLASS_NAMES,
                                input_size=128,
                                conf_thres=runtime_config.COLOR_YOLO_CONF_THRES,
                                iou_thres=runtime_config.COLOR_YOLO_IOU_THRES
                                   )
            settings = runtime_config.COLOR_YOLO_RUNTIME
            self.display_view = LatestFrameView("color-yolo-display", self.camera, self._render, settings["process_fps"], settings["jpeg_quality"], system_config.COLOR_YOLO_CPU)
            self.display_view.start()
        except Exception:
            self.stop()
            raise

    @staticmethod
    def _center(detection):
        x1, y1, x2, y2, confidence, class_id = detection
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, confidence, class_id)

    def _target_center(self, frame_shape):
        h, w = frame_shape[:2]
        rx, ry = runtime_config.RING_TARGET_CENTER_RATIO
        return w * rx, h * ry

    def _stable_selection(self, detections, frame_shape):
        if not detections:
            self._history = []
            return None
        tx, ty = self._target_center(frame_shape)
        selected = min((self._center(d) for d in detections), key=lambda c: (c[0] - tx) ** 2 + (c[1] - ty) ** 2)
        cx, cy, confidence, class_id = selected
        tolerance = runtime_config.COLOR_YOLO_STABLE_TOLERANCE
        if self._history:
            last_class, last_x, last_y = self._history[-1]
            if class_id != last_class or abs(cx - last_x) > tolerance or abs(cy - last_y) > tolerance:
                self._history = []
        self._history.append((class_id, cx, cy))
        self._history = self._history[-runtime_config.COLOR_YOLO_STABLE_FRAMES:]
        if len(self._history) < runtime_config.COLOR_YOLO_STABLE_FRAMES:
            return None
        classes = [x[0] for x in self._history]
        xs, ys = [x[1] for x in self._history], [x[2] for x in self._history]
        if len(set(classes)) != 1 or max(xs) - min(xs) > tolerance or max(ys) - min(ys) > tolerance:
            return None
        return {"class_id": int(class_id), "color": runtime_config.COLOR_YOLO_CLASS_NAMES[class_id], "center": [round(cx, 2), round(cy, 2)], "confidence": round(float(confidence), 4)}

    def _send_task1(self, selected, frame_shape):
        if selected is None:
            self.last_result["serial"] = None
            return
        tx, ty = self._target_center(frame_shape)
        cx, cy = selected["center"]
        item_id = runtime_config.COLOR_YOLO_CLASS_TO_TASK1_ID[selected["class_id"]]
        x = round(cx - tx)
        y = round(-(cy - ty))
        try:
            uart(item_id, x, y, task_id=1)
            self.last_result["serial"] = {"task_id": 1, "item_id": item_id, "x": x, "y": y}
        except Exception as exc:
            self.last_result["serial"] = {"task_id": 1, "item_id": item_id, "x": x, "y": y, "error": str(exc)}
            now = time.monotonic()
            if now - self._last_uart_error_time >= 5.0:
                log.warning("STM32 USB serial send failed: %s", exc)
                self._last_uart_error_time = now

    def _render(self, frame):
        started = time.perf_counter()
        # Use inference only here. The generic Yolo.process() already draws a
        # complete overlay; calling it and drawing again caused double boxes.
        detections = self.model.infer(frame)
        canvas = cv2.resize(
            frame, None, fx=self.model.upscale, fy=self.model.upscale,
            interpolation=cv2.INTER_LINEAR,
        )
        selected = self._stable_selection(detections, frame.shape)
        self.last_result = {"detections": [], "selected": selected, "serial": None}
        self._send_task1(selected, frame.shape)
        for x1, y1, x2, y2, confidence, class_id in detections:
            color = (0, 255, 0) if selected and class_id == selected["class_id"] else (255, 128, 0)
            p1 = (int(x1 * self.model.upscale), int(y1 * self.model.upscale))
            p2 = (int(x2 * self.model.upscale), int(y2 * self.model.upscale))
            cv2.rectangle(canvas, p1, p2, color, 2)
            center = (
                int(round((x1 + x2) * 0.5 * self.model.upscale)),
                int(round((y1 + y2) * 0.5 * self.model.upscale)),
            )
            marker_size = max(8, int(round(12 * self.model.upscale)))
            cv2.drawMarker(canvas, center, color, cv2.MARKER_CROSS,
                           marker_size, 2, cv2.LINE_AA)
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
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, self.last_result, elapsed_ms

    def main_jpeg(self):
        return self.display_view.get_jpeg() if self.display_view else None

    def status(self):
        return {"state": runtime_config.STATE_COLOR_YOLO, "name": self.state_name, "camera": self.camera.status(), "display": self.display_view.status() if self.display_view else {}, **self.last_result}

    def result_json(self):
        return self.last_result

    def stop(self):
        if self.display_view:
            self.display_view.stop()
        self.display_view = None
        self.model = None
        self._history = []
        self.camera.stop()
        close_uart()
