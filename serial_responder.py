"""Serial worker: answers 32-side task requests, or streams results continuously."""
import logging
import threading
import time

import serial

import runtime_config
import stm32_serial

log = logging.getLogger("serial_worker")

REQUEST = "request"
CONTINUOUS = "continuous"
MODES = (REQUEST, CONTINUOUS)
POLL_INTERVAL_S = 0.005
RESULT_POLL_S = 0.01
ERROR_BACKOFF_S = 1.0
ERROR_LOG_INTERVAL_S = 5.0


class SerialWorker(threading.Thread):
    """Single owner of the serial port for reads and writes.

    REQUEST: each complete 32-side request switches to its task, waits for the
    first newly processed result and sends exactly one reply.
    CONTINUOUS: the currently selected pipeline's results are sent whenever a
    new result is published; incoming bytes are discarded.
    """

    def __init__(self, controller, mode=REQUEST):
        super().__init__(name="serial-worker", daemon=True)
        self.controller = controller
        self._mode = self._checked(mode)
        self._active_mode = None
        self._running = True
        self._buffer = bytearray()
        self._last_key = None
        self._last_error_time = float("-inf")
        self.last_error = ""

    @staticmethod
    def _checked(mode):
        if mode not in MODES:
            raise ValueError("unknown serial mode %r" % (mode,))
        return mode

    @property
    def mode(self):
        return self._mode

    def set_mode(self, mode):
        """Takes effect on the worker thread's next step; buffered bytes are dropped there."""
        self._mode = self._checked(mode)

    def run(self):
        while self._running:
            try:
                self.step()
            except (serial.SerialException, OSError) as exc:
                self._report(exc)
                time.sleep(ERROR_BACKOFF_S)
                continue
            time.sleep(POLL_INTERVAL_S)

    def step(self):
        data = stm32_serial.read_available()
        mode = self._mode
        if mode != self._active_mode:
            self._active_mode = mode
            self._buffer.clear()
            self._last_key = None
        if mode == REQUEST:
            self._buffer.extend(data)
            for task in stm32_serial.parse_requests(self._buffer):
                self._answer(task)
        else:
            self._publish_continuous()

    def stop(self):
        self._running = False
        if self.is_alive():
            self.join(timeout=2.0)

    def _answer(self, task):
        result = None
        self.last_error = ""
        try:
            self.controller.set_state(task)
            result = self._wait_for_new_result(self.controller.get_pipeline())
        except Exception as exc:
            self._report(exc)
        self._send(self._packet(task, result))

    def _wait_for_new_result(self, pipeline):
        if pipeline is None:
            return None
        seen = pipeline.serial_result()["seq"]
        deadline = time.monotonic() + runtime_config.SERIAL_RESULT_TIMEOUT_S
        while self._running and time.monotonic() < deadline:
            result = pipeline.serial_result()
            if result["seq"] > seen:
                return result
            time.sleep(RESULT_POLL_S)
        return None

    def _publish_continuous(self):
        pipeline = self.controller.get_pipeline()
        if pipeline is None:
            return
        result = pipeline.serial_result()
        key = (pipeline, result["seq"])
        if result["seq"] == 0 or key == self._last_key:
            return
        self._last_key = key
        self.last_error = ""
        self._send(self._packet(self.controller.get_state(), result))

    @staticmethod
    def _packet(task, result):
        if task == runtime_config.STATE_QR:
            return stm32_serial.build_qr_packet(result["text"] if result else "")
        if result is None:
            return stm32_serial.build_targets_packet(task, [], time.monotonic_ns())
        return stm32_serial.build_targets_packet(task, result["targets"], result["captured_at_ns"])

    def _send(self, packet):
        try:
            stm32_serial.send_packet(packet)
        except (serial.SerialException, OSError) as exc:
            self._report(exc)

    def _report(self, exc):
        self.last_error = str(exc)
        now = time.monotonic()
        if now - self._last_error_time >= ERROR_LOG_INTERVAL_S:
            log.warning("串口处理失败：%s", exc)
            self._last_error_time = now
