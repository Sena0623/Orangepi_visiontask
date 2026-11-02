"""Black cylinder state 0x06: single-class YOLO on the QR camera.

Each detection's bottom-centre is mapped to car coordinates (mm, x right, y forward) and
published for the serial worker; the debug window draws the same values.
"""
import time

import cv2
import numpy as np

import runtime_config
import system_config
import yolo
from camera import shared_camera
from stm32_serial import SerialOutput
from view import LatestFrameView

# 标定逆矩阵：检测点原图像素 -> BEV 像素。只用于检测框底边中点，不对全图做透视变换。
_H_INV = np.linalg.inv(np.array(runtime_config.BLACK_BEV_HOMOGRAPHY, dtype=np.float64))
# 车前边界中点（原点）在 BEV 中的像素：参考点减去其相对原点的偏移（cm 换算为 px）。
_BEV_ORIGIN_PX = (
    runtime_config.BLACK_BEV_REF_PX[0] - runtime_config.BLACK_BEV_REF_CM[0] * runtime_config.BLACK_BEV_PX_PER_CM,
    runtime_config.BLACK_BEV_REF_PX[1] + runtime_config.BLACK_BEV_REF_CM[1] * runtime_config.BLACK_BEV_PX_PER_CM,
)


def bottom_centre_to_car_mm(x_mid, y_bottom):
    """检测框底边中点（原图像素）→ BEV → 车体毫米（x 右正，y 前正）。保留负值。"""
    u, v, w = _H_INV @ np.array([x_mid, y_bottom, 1.0])
    mm_per_px = 10.0 / runtime_config.BLACK_BEV_PX_PER_CM
    x_mm = (u / w - _BEV_ORIGIN_PX[0]) * mm_per_px
    y_mm = (_BEV_ORIGIN_PX[1] - v / w) * mm_per_px
    return int(round(x_mm)), int(round(y_mm))


class BlackCylinderPipeline:
    state_name = "black_cylinder"

    def __init__(self):
        self.camera = shared_camera(
            device=system_config.QR_CAMERA_DEVICE,
            name="black_cylinder_camera",
            purpose="黑色圆柱模型识别",
            settings=runtime_config.QR_RUNTIME,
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

    def _render(self, frame, captured_at_ns):
        started = time.perf_counter()
        canvas, detections, _ = self.model.process(frame)
        names = runtime_config.BLACK_CYLINDER_CLASS_NAMES
        cars = [bottom_centre_to_car_mm((x1 + x2) / 2, y2) for x1, y1, x2, y2, _, _ in detections]
        self.last_result = {
            "detections": [
                {
                    "class_id": int(class_id),
                    "label": names[class_id],
                    "center": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
                    "confidence": round(float(confidence), 4),
                    "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                    "car_mm": list(car),
                }
                for (x1, y1, x2, y2, confidence, class_id), car in zip(detections, cars)
            ],
        }
        self._draw_car_mm(canvas, detections, cars)
        # 串口只发送毫米坐标；ID 从 1 开始，与 ring/color 管线的编号习惯一致。
        self.serial_output.publish(
            [(index, *car) for index, car in enumerate(cars, 1)],
            captured_at_ns=captured_at_ns,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, self.last_result, elapsed_ms

    def _draw_car_mm(self, canvas, detections, cars):
        """调试画面：在检测框底边中点上标出换算后的车体坐标（mm）。"""
        scale = self.model.upscale
        for (x1, y1, x2, y2, _, _), car in zip(detections, cars):
            anchor = (int((x1 + x2) / 2 * scale), int(y2 * scale))
            cv2.circle(canvas, anchor, 3, (0, 255, 255), -1)
            cv2.putText(canvas, "x=%d y=%d mm" % car, (anchor[0] + 4, anchor[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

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
            "detections": self.last_result["detections"],
        }

    def stop(self):
        if self.display_view:
            self.display_view.stop()
        self.display_view = None
        self.model = None
        self.camera.stop()
