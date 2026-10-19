"""状态 0x02：二维码图传和解码。"""
import logging
import os
import threading
import time

import cv2
import numpy as np

import hid_scanner
import runtime_config
import system_config
from camera import CameraSession
from stm32_serial import SerialOutput
from view import LatestFrameView

log = logging.getLogger("qr_pipeline")


class QRResult:
    def __init__(self):
        self.lock = threading.Lock()
        self.found = False
        self.decoded = False
        self.text = ""
        self.points = None
        self.decode_ms = 0.0
        self.decode_fps = 0.0
        self._last_decode_time = 0.0
        self.serial_output = SerialOutput()

    def update(self, found, text, points, decode_ms):
        with self.lock:
            self.found = bool(found)
            self.decoded = bool(text)
            self.text = text
            self.points = points
            self.decode_ms = decode_ms
            now = time.monotonic()
            if self._last_decode_time:
                delta = now - self._last_decode_time
                if delta > 0:
                    self.decode_fps = 1.0 / delta
            self._last_decode_time = now
        self.serial_output.publish(text=text)

    def snapshot(self):
        with self.lock:
            return {
                "found": self.found,
                "decoded": self.decoded,
                "text": self.text,
                "points": None if self.points is None else list(self.points),
                "decode_ms": self.decode_ms,
                "decode_fps": self.decode_fps,
            }


class QRDecodeWorker(threading.Thread):
    def __init__(self, camera, result, target_fps):
        super().__init__(name="qr-decoder", daemon=True)
        self.camera = camera
        self.result = result
        self.target_fps = max(1, target_fps)
        self.running = True
        self.ready = threading.Event()
        self.error = ""
        self.process_fps = 0.0
        self._last_frame_id = -1
        self._count = 0
        self._last_fps_time = time.monotonic()

    def _bind_cpu(self):
        try:
            os.sched_setaffinity(0, system_config.QR_CPU)
        except Exception as exc:
            log.warning("[qr-decoder] 绑核失败：%s", exc)

    def run(self):
        self._bind_cpu()
        detector = cv2.QRCodeDetector()
        self.ready.set()
        period = 1.0 / self.target_fps
        while self.running:
            started = time.perf_counter()
            frame_id, frame, _captured_at_ns = self.camera.get_frame()
            if frame is None or frame_id == self._last_frame_id:
                time.sleep(0.002)
                continue
            self._last_frame_id = frame_id
            try:
                text, points, _ = detector.detectAndDecode(frame)
                found = points is not None and len(points) > 0
                polygon = None
                if found:
                    polygon = [
                        (int(point[0]), int(point[1]))
                        for point in points[0]
                    ]
                decode_ms = (time.perf_counter() - started) * 1000.0
                self.result.update(found, text or "", polygon, decode_ms)
                self._count += 1
                elapsed = time.monotonic() - self._last_fps_time
                if elapsed >= 2.0:
                    self.process_fps = self._count / elapsed
                    self._count = 0
                    self._last_fps_time = time.monotonic()
            except Exception as exc:
                self.error = str(exc)
                log.exception("[qr-decoder] 解码失败")
            time.sleep(max(0.0, period - (time.perf_counter() - started)))

    def status(self):
        result = self.result.snapshot()
        return {
            "alive": self.is_alive() and not self.error,
            "target_fps": self.target_fps,
            "process_fps": round(self.process_fps, 1),
            "decode_ms": round(result["decode_ms"], 1),
            "error": self.error,
        }

    def stop(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)


class QRPipeline:
    state_name = "qr"

    def __init__(self):
        self.camera = CameraSession(
            "qr_camera",
            "二维码识别",
            system_config.QR_CAMERA_DEVICE,
            runtime_config.QR_RUNTIME,
        )
        self.result = QRResult()
        self.decoder = None
        self.display_view = None
        self.scanner = None
        self._scanner_baseline = 0
        self._camera_error = ""

    def start(self):
        self._start_scanner()
        try:
            self.camera.start()
            if not self.camera.wait_for_frame():
                raise RuntimeError("5秒内未读到二维码摄像头第一帧")

            settings = runtime_config.QR_RUNTIME
            self.decoder = QRDecodeWorker(
                self.camera,
                self.result,
                settings["decode_fps"],
            )
            self.display_view = LatestFrameView(
                "qr-display",
                self.camera,
                self._render_display,
                settings["stream_fps"],
                settings["jpeg_quality"],
                system_config.QR_CPU,
            )
            self.decoder.start()
            self.display_view.start()
        except Exception as exc:
            log.exception("二维码摄像头不可用，扫码模块继续运行")
            self._camera_error = str(exc)
            self._stop_camera()

    def _stop_camera(self):
        if self.decoder:
            self.decoder.stop()
        if self.display_view:
            self.display_view.stop()
        self.decoder = None
        self.display_view = None
        self.camera.stop()

    def _start_scanner(self):
        self.scanner = hid_scanner.shared_reader()
        self._scanner_baseline = self.scanner.scan_count if self.scanner else 0

    def _scanner_text_value(self):
        """Only scans read after this pipeline started count, so a restart clears old text."""
        scanner = self.scanner
        if scanner is None or scanner.scan_count <= self._scanner_baseline:
            return ""
        return scanner.last_scan

    def _render_display(self, frame, _captured_at_ns):
        started = time.perf_counter()
        canvas = frame.copy()
        result = self.result.snapshot()
        points = result["points"]
        if points and len(points) >= 4:
            polygon = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [polygon], True, (0, 255, 0), 2)
            label = result["text"] if result["text"] else "QR detected"
            if not label.isascii():
                label = "QR detected"
            x, y = points[0]
            cv2.putText(
                canvas,
                label[:45],
                (max(2, x), max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        status = "QR: " + ("DETECTED" if result["found"] else "NOT FOUND")
        cv2.putText(
            canvas,
            status,
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return canvas, result, elapsed_ms

    def display_jpeg(self):
        return self.display_view.get_jpeg() if self.display_view else None

    def main_jpeg(self):
        return self.display_jpeg()

    def serial_result(self):
        return self.result.serial_output.snapshot()

    def result_json(self):
        result = self.result.snapshot()
        return {
            "found": result["found"],
            "decoded": result["decoded"],
            "text": result["text"],
            "decode_ms": round(result["decode_ms"], 1),
            "decode_fps": round(result["decode_fps"], 1),
            "device": system_config.QR_CAMERA_DEVICE,
            "resolved_device": os.path.realpath(system_config.QR_CAMERA_DEVICE),
            "scanner_text": self._scanner_text_value(),
            "scanner": self.scanner.status() if self.scanner else {},
        }

    def status(self):
        camera_status = self.camera.status()
        if self._camera_error and not camera_status.get("error"):
            camera_status = {**camera_status, "error": self._camera_error}
        return {
            "state": runtime_config.STATE_QR,
            "name": self.state_name,
            "camera": camera_status,
            "display": self.display_view.status() if self.display_view else {},
            "decoder": self.decoder.status() if self.decoder else {},
            "result": self.result_json(),
        }

    def stop(self):
        if self.decoder:
            self.decoder.stop()
        if self.display_view:
            self.display_view.stop()
        self.scanner = None
        self.decoder = None
        self.display_view = None
        self.camera.stop()


