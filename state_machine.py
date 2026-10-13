"""单状态控制器：任意时刻只启动一个 pipeline（ring/qr/color/color_yolo）。"""
import logging
import threading

import runtime_config
from qr_pipeline import QRPipeline
from ring_pipeline import RingPipeline
from color_pipeline import ColorPipeline
from color_yolo_pipeline import ColorYoloPipeline

log = logging.getLogger("state_machine")


class StateError(RuntimeError):
    pass


class StateController:
    def __init__(self):
        self._lock = threading.RLock()
        self._state = runtime_config.DEFAULT_STATE
        self._pipeline = None
        self._error = ""

    def start(self, initial_state=None):
        state = runtime_config.DEFAULT_STATE if initial_state is None else initial_state
        try:
            self.set_state(state)
        except StateError:
            log.exception("默认状态启动失败")

    def set_state(self, state):
        if state not in (runtime_config.STATE_RING, runtime_config.STATE_QR, runtime_config.STATE_COLOR, runtime_config.STATE_COLOR_YOLO):
            raise StateError("不支持的状态：0x%02X" % state)

        with self._lock:
            if self._pipeline is not None and self._state == state:
                return

            self._stop_active()
            self._state = state
            self._error = ""
            pipeline = self._create_pipeline(state)
            try:
                pipeline.start()
            except Exception as exc:
                pipeline.stop()
                self._pipeline = None
                self._error = str(exc)
                log.exception("状态 0x%02X 启动失败", state)
                raise StateError(self._error) from exc
            self._pipeline = pipeline
            log.info("当前状态切换为 0x%02X (%s)", state, pipeline.state_name)

    def _create_pipeline(self, state):
        if state == runtime_config.STATE_RING:
            return RingPipeline()
        if state == runtime_config.STATE_QR:
            return QRPipeline()
        if state == runtime_config.STATE_COLOR:
            return ColorPipeline()
        if state == runtime_config.STATE_COLOR_YOLO:
            return ColorYoloPipeline()
        raise StateError("不支持的状态：0x%02X" % state)

    def _stop_active(self):
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    def stop(self):
        with self._lock:
            self._stop_active()

    def get_state(self):
        with self._lock:
            return self._state

    def get_pipeline(self):
        with self._lock:
            return self._pipeline

    def is_active(self, state):
        with self._lock:
            return self._pipeline is not None and self._state == state

    def status(self):
        with self._lock:
            pipeline = self._pipeline
            state = self._state
            error = self._error
        return {
            "state": "0x%02X" % state,
            "state_code": state,
            "state_name": {runtime_config.STATE_RING: "ring", runtime_config.STATE_QR: "qr", runtime_config.STATE_COLOR: "color", runtime_config.STATE_COLOR_YOLO: "color_yolo"}.get(state, "unknown"),
            "active": pipeline is not None,
            "error": error,
            "pipeline": pipeline.status() if pipeline else {},
        }


