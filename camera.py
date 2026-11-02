"""固定物理端口摄像头：只缓存最新帧，不自动换设备。"""
import logging
import os
import subprocess
import threading
import time

import cv2
import numpy as np

from image_output import encode_jpeg

log = logging.getLogger("camera")
# 有人取帧后，这段时间内读取线程才逐帧解码；空闲时只 grab 不解码，设备保持打开。
DEMAND_HOLD_S = 0.5


class CameraError(RuntimeError):
    pass


class CameraSession:
    def __init__(self, name, purpose, device, settings, calibration=None):
        self.name = name
        self.purpose = purpose
        self.device = device
        self.width = settings["width"]
        self.height = settings["height"]
        self.capture_width = settings.get("capture_width", self.width)
        self.capture_height = settings.get("capture_height", self.height)
        self.resize_output = (self.capture_width, self.capture_height) != (self.width, self.height)
        self.requested_fps = settings["capture_fps"]
        self.exposure = settings.get("exposure")
        self.calibration = calibration
        self.undistort_maps = None
        self.undistort_input_size = None

        self.cap = None
        self.thread = None
        self.running = False
        self.lock = threading.Lock()
        self.latest = None
        self.latest_captured_at_ns = 0
        self.frame_id = 0
        self.frame_count = 0
        self.last_fps_time = time.monotonic()
        self.capture_fps = 0.0
        self.negotiated_fps = 0.0
        self.negotiated_width = 0.0
        self.negotiated_height = 0.0
        self.reconnects = 0
        self.error = ""
        self._demand_until = 0.0

    def start(self):
        if self.running:
            return
        self._open_or_raise()
        self.running = True
        self.thread = threading.Thread(
            target=self._read_loop,
            name=self.name + "-camera",
            daemon=True,
        )
        self.thread.start()

    def _open_or_raise(self):
        if not os.path.exists(self.device):
            self.error = "固定物理端口路径不存在: " + self.device
            raise CameraError(self.error)

        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            self.error = "固定物理端口无法打开，可能被占用: " + self.device
            raise CameraError(self.error)

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)
        cap.set(cv2.CAP_PROP_FPS, self.requested_fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._apply_exposure()

        self.cap = cap
        self.negotiated_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.negotiated_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.negotiated_fps = cap.get(cv2.CAP_PROP_FPS)
        self.error = ""
        log.info(
            "[%s] %s -> %s, 协商 %sx%s@%.1f FPS，请求 %d FPS",
            self.name,
            self.purpose,
            self.device,
            self.negotiated_width,
            self.negotiated_height,
            self.negotiated_fps,
            self.requested_fps,
        )

    def _apply_exposure(self):
        """用 v4l2-ctl 设置曝光。打开或重连设备时都会调用；失败只记日志，不影响取帧。"""
        if not self.exposure:
            return
        args = ["v4l2-ctl", "-d", self.device, "-c", "exposure_auto=%d" % self.exposure["auto"]]
        if self.exposure["auto"] == 1:
            args += ["-c", "exposure_absolute=%d" % self.exposure["absolute"]]
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=3)
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("[%s] 曝光设置失败：%s", self.name, exc)
            return
        if result.returncode != 0:
            log.warning("[%s] 曝光设置失败：%s", self.name, (result.stderr or result.stdout).strip())
            return
        log.info("[%s] 曝光：%s", self.name, " ".join(args[3:]))

    def _release(self):
        cap = self.cap
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _prepare_undistort(self, frame):
        if self.calibration is None:
            return

        input_height, input_width = frame.shape[:2]
        input_size = (input_width, input_height)
        output_size = (self.width, self.height)
        if (
            self.undistort_maps is not None
            and self.undistort_input_size == input_size
            and self.undistort_maps[0].shape[:2] == (self.height, self.width)
        ):
            return

        source_width, source_height = self.calibration["image_size"]
        if input_size != (source_width, source_height):
            log.warning(
                "[%s] input size %sx%s differs from calibration size %sx%s; "
                "intrinsics are not scaled",
                self.name,
                input_width,
                input_height,
                source_width,
                source_height,
            )

        camera_matrix = np.array(
            self.calibration["camera_matrix"], dtype=np.float64
        )
        output_camera_matrix = camera_matrix.copy()
        move_x, move_y = self.calibration["move_xy"]
        output_camera_matrix[0, 2] += move_x
        output_camera_matrix[1, 2] += move_y
        dist_coeffs = np.array(
            self.calibration["dist_coeffs"], dtype=np.float64
        )

        map_x, map_y = cv2.initUndistortRectifyMap(
            camera_matrix,
            dist_coeffs,
            None,
            output_camera_matrix,
            output_size,
            cv2.CV_32FC1,
        )
        self.undistort_maps = (map_x, map_y)
        self.undistort_input_size = input_size
        log.info(
            "[%s] undistort: capture=%sx%s, output=%sx%s, move_xy=(%s,%s), "
            "intrinsics not scaled",
            self.name,
            input_width,
            input_height,
            self.width,
            self.height,
            move_x,
            move_y,
        )

    def _demand(self):
        """Mark that a consumer wants decoded frames for the next DEMAND_HOLD_S seconds."""
        self._demand_until = time.monotonic() + DEMAND_HOLD_S

    def keep_open(self):
        """Run the reader thread from now on; the device is opened and retried inside it."""
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(
            target=self._read_loop,
            name=self.name + "-camera",
            daemon=True,
        )
        self.thread.start()

    def _read_loop(self):
        failed_reads = 0
        while self.running:
            cap = self.cap
            if cap is None or not cap.isOpened():
                try:
                    self._open_or_raise()
                except CameraError as exc:
                    self.error = str(exc)
                    self.reconnects += 1
                    time.sleep(1.0)
                continue

            # grab() 只取原始帧，几乎不占 CPU；解码只在有人需要画面时做。
            ok = cap.grab()
            captured_at_ns = time.monotonic_ns()
            if not ok:
                failed_reads += 1
                if failed_reads >= 30:
                    log.warning("[%s] 连续读帧失败，重连固定物理端口", self.name)
                    self._release()
                    self.reconnects += 1
                    failed_reads = 0
                time.sleep(0.01)
                continue

            failed_reads = 0
            self._count_grab()
            if time.monotonic() < self._demand_until:
                self._decode_grabbed(cap, captured_at_ns)

    def _count_grab(self):
        """capture_fps 统计取帧速率，与是否解码无关。"""
        with self.lock:
            self.frame_count += 1
            now = time.monotonic()
            elapsed = now - self.last_fps_time
            if elapsed >= 2.0:
                self.capture_fps = self.frame_count / elapsed
                self.frame_count = 0
                self.last_fps_time = now

    def _decode_grabbed(self, cap, captured_at_ns):
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            return
        if self.calibration is not None:
            self._prepare_undistort(frame)
            map_x, map_y = self.undistort_maps
            frame = cv2.remap(
                frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
        if self.resize_output and frame.shape[1::-1] != (self.width, self.height):
            frame = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_AREA
            )
        with self.lock:
            self.latest = frame
            self.latest_captured_at_ns = captured_at_ns
            self.frame_id += 1

    def wait_for_frame(self, timeout=5.0):
        self._demand()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if self.latest is not None:
                    return True
            time.sleep(0.05)
        return False

    def get_frame(self):
        """Return one atomic snapshot: (frame_id, BGR copy, captured_at_ns)."""
        self._demand()
        with self.lock:
            if self.latest is None:
                return -1, None, 0
            return self.frame_id, self.latest.copy(), self.latest_captured_at_ns

    def get_jpeg(self, quality):
        _, frame, _ = self.get_frame()
        if frame is None:
            return None
        return encode_jpeg(frame, quality)

    def status(self):
        with self.lock:
            has_frame = self.latest is not None
            output_size = [self.latest.shape[1], self.latest.shape[0]] if has_frame else [self.width, self.height]
        return {
            "name": self.name,
            "purpose": self.purpose,
            "device": self.device,
            "resolved_device": os.path.realpath(self.device),
            "opened": bool(self.cap and self.cap.isOpened()),
            "has_frame": has_frame,
            "requested_capture_fps": self.requested_fps,
            "negotiated_fps": round(self.negotiated_fps, 1),
            "capture_fps": round(self.capture_fps, 1),
            "capture_resolution": [int(self.negotiated_width), int(self.negotiated_height)],
            "output_resolution": output_size,
            "reconnects": self.reconnects,
            "error": self.error,
            "undistort": self.calibration is not None,
            "decoding": time.monotonic() < self._demand_until,
        }

    def stop(self):
        self.running = False
        self._release()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.thread = None
        with self.lock:
            self.latest = None
            self.frame_id = 0
            self.latest_captured_at_ns = 0


# 同一物理设备只创建一个 CameraSession，所有功能共用；功能切换时不再关闭摄像头。
_shared_cameras = {}
_shared_lock = threading.Lock()


def shared_camera(device, name, purpose, settings):
    """Return the process-wide CameraSession for ``device``, creating it on first use."""
    with _shared_lock:
        session = _shared_cameras.get(device)
        if session is None:
            session = CameraSession(name, purpose, device, settings)
            _shared_cameras[device] = session
        return session


def open_shared_cameras(specs):
    """Open every (device, name, purpose, settings) spec at start-up and keep it open."""
    for device, name, purpose, settings in specs:
        shared_camera(device, name, purpose, settings).keep_open()


def close_shared_cameras():
    """Stop each reader thread first, then release the device (never release mid-grab)."""
    with _shared_lock:
        sessions = list(_shared_cameras.values())
    for session in sessions:
        session.running = False
        if session.thread and session.thread.is_alive():
            session.thread.join(timeout=2.0)
        session.thread = None
        session._release()


def device_has_frame(device):
    """True when the shared camera for ``device`` is running and has delivered a frame. Never blocks."""
    with _shared_lock:
        session = _shared_cameras.get(device)
    if session is None:
        return False
    with session.lock:
        return session.latest is not None
