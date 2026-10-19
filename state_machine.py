"""单状态控制器。

摄像头识别状态（ring/qr/color/color_yolo）各自启动一个 pipeline，任意时刻只运行一个。
手动规划状态（0x05）没有摄像头和线程：进入该状态和编辑障碍都不发送；点击确认锁定时
才把当前障碍发给 32 位端，锁定后不能再编辑，直到解锁。
"""
import logging
import threading

import route_grid
import runtime_config
import stm32_serial
from qr_pipeline import QRPipeline
from ring_pipeline import RingPipeline
from color_pipeline import ColorPipeline
from color_yolo_pipeline import ColorYoloPipeline

log = logging.getLogger("state_machine")

_PIPELINE_STATES = (
    runtime_config.STATE_RING,
    runtime_config.STATE_QR,
    runtime_config.STATE_COLOR,
    runtime_config.STATE_COLOR_YOLO,
)
_STATE_NAMES = {
    runtime_config.STATE_RING: "ring",
    runtime_config.STATE_QR: "qr",
    runtime_config.STATE_COLOR: "color",
    runtime_config.STATE_COLOR_YOLO: "color_yolo",
    runtime_config.STATE_MANUAL_PLAN: "manual_plan",
}


class StateError(RuntimeError):
    pass


class StateController:
    def __init__(self):
        self._lock = threading.RLock()
        self._state = runtime_config.DEFAULT_STATE
        self._pipeline = None
        self._error = ""
        self._manual_obstacles = ()
        self._manual_locked = False

    def start(self, initial_state=None):
        state = runtime_config.DEFAULT_STATE if initial_state is None else initial_state
        try:
            self.set_state(state)
        except StateError:
            log.exception("默认状态启动失败")

    def set_manual_obstacles(self, node_ids):
        """保存手动规划的障碍格点。不发送；锁定后拒绝修改。"""
        node_ids = tuple(node_ids)
        if len(node_ids) > runtime_config.MANUAL_PLAN_MAX_OBSTACLES:
            raise StateError("障碍数量超过上限 %d" % runtime_config.MANUAL_PLAN_MAX_OBSTACLES)
        if len(set(node_ids)) != len(node_ids):
            raise StateError("障碍格点不能重复")
        unknown = [node_id for node_id in node_ids if node_id not in route_grid.node_ids()]
        if unknown:
            raise StateError("障碍格点不存在：%s" % ", ".join(unknown))
        protected = sorted(set(node_ids) & route_grid.protected_node_ids())
        if protected:
            raise StateError("站点或接入格不能设置障碍：%s" % ", ".join(protected))
        with self._lock:
            if self._manual_locked:
                raise StateError("已锁定，请先解锁")
            self._manual_obstacles = node_ids

    def get_manual_obstacles(self):
        with self._lock:
            return self._manual_obstacles

    def lock_manual_obstacles(self):
        """确认锁定：进入手动规划状态，锁定障碍，并把当前列表发送一次。

        发送失败时抛出 StateError，锁定标志保持为 True，状态里记录错误原因。
        """
        with self._lock:
            self._enter_manual_plan()
            self._manual_locked = True
            self._send_manual_obstacles()

    def unlock_manual_obstacles(self):
        """解锁只允许再次编辑，不发送。"""
        with self._lock:
            self._manual_locked = False

    def set_state(self, state):
        if state == runtime_config.STATE_MANUAL_PLAN:
            with self._lock:
                self._enter_manual_plan()
            return
        if state not in _PIPELINE_STATES:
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

    def _enter_manual_plan(self):
        """进入手动规划状态：停止摄像头识别，不发送。"""
        self._stop_active()
        self._state = runtime_config.STATE_MANUAL_PLAN
        self._error = ""

    def _send_manual_obstacles(self):
        try:
            stm32_serial.send_manual_plan(route_grid.wire_obstacles(self._manual_obstacles))
        except Exception as exc:
            self._error = str(exc)
            log.exception("发送手动规划障碍失败")
            raise StateError(self._error) from exc
        log.info("手动规划已锁定，发送 %d 个障碍", len(self._manual_obstacles))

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
            obstacles = self._manual_obstacles
            locked = self._manual_locked
        return {
            "state": "0x%02X" % state,
            "state_code": state,
            "state_name": _STATE_NAMES.get(state, "unknown"),
            "active": pipeline is not None,
            "error": error,
            "pipeline": pipeline.status() if pipeline else {},
            "manual_obstacles": list(obstacles),
            "manual_locked": locked,
        }
