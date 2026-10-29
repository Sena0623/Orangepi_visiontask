"""按最新帧运行的网页/算法视图线程。"""
import logging
import os
import threading
import time

import cv2

from image_output import encode_jpeg

log = logging.getLogger("view")


class LatestFrameView(threading.Thread):
    def __init__(self, name, camera, render_frame, target_fps, jpeg_quality, cpu_set=None):
        super().__init__(name=name, daemon=True)
        self.camera = camera
        self.render_frame = render_frame
        self.target_fps = max(1, target_fps)
        self.jpeg_quality = jpeg_quality
        self.cpu_set = cpu_set
        self.running = True
        self.ready = threading.Event()
        self.lock = threading.Lock()
        self.jpeg = None
        self.render_ms = 0.0
        self.process_fps = 0.0
        self.extra = {}
        self.error = ""
        self._last_frame_id = -1
        self._count = 0
        self._last_fps_time = time.monotonic()

    def _bind_cpu(self):
        if self.cpu_set is None:
            return
        try:
            os.sched_setaffinity(0, self.cpu_set)
        except Exception as exc:
            log.warning("[%s] 绑核失败：%s", self.name, exc)

    def run(self):
        self._bind_cpu()
        self.ready.set()
        period = 1.0 / self.target_fps
        while self.running:
            started = time.perf_counter()
            frame_id, frame, captured_at_ns = self.camera.get_frame()
            if frame is None or frame_id == self._last_frame_id:
                time.sleep(0.002)
                continue
            self._last_frame_id = frame_id
            try:
                canvas, extra, render_ms = self.render_frame(frame, captured_at_ns)
                self._stamp_rate(canvas)
                jpeg = encode_jpeg(canvas, self.jpeg_quality)
                if jpeg is None:
                    raise RuntimeError("JPEG编码失败")
            except Exception as exc:
                self.error = str(exc)
                log.exception("[%s] 处理失败", self.name)
                time.sleep(0.05)
                continue

            with self.lock:
                self.jpeg = jpeg
                self.render_ms = render_ms
                self.extra = dict(extra)
                self._count += 1
                elapsed = time.monotonic() - self._last_fps_time
                if elapsed >= 2.0:
                    self.process_fps = self._count / elapsed
                    self._count = 0
                    self._last_fps_time = time.monotonic()

            time.sleep(max(0.0, period - (time.perf_counter() - started)))

    def _stamp_rate(self, canvas):
        """Stamp the real output rate of this view and the camera's capture rate (both measured over 2 s)."""
        with self.lock:
            rate = self.process_fps
        text = "OUT %.1f FPS  CAM %.1f FPS" % (rate, self.camera.capture_fps)
        cv2.putText(canvas, text, (6, canvas.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    def get_jpeg(self):
        with self.lock:
            return self.jpeg

    def status(self):
        with self.lock:
            return {
                "alive": self.is_alive() and not self.error,
                "target_fps": self.target_fps,
                "process_fps": round(self.process_fps, 1),
                "render_ms": round(self.render_ms, 1),
                "extra": dict(self.extra),
                "error": self.error,
            }

    def stop(self):
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)
