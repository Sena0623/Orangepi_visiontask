"""Serial worker: answers 32-side task requests, streams results, or streams path-planning obstacles."""
import logging
import os
import struct
import threading
import time

import serial

from camera import device_has_frame
import route_grid
import run_logger
import runtime_config
import scan_order
import stm32_serial
import system_config

log = logging.getLogger("serial_worker")

REQUEST = "request"
CONTINUOUS = "continuous"
MANUAL = "manual"
MODES = (REQUEST, CONTINUOUS, MANUAL)
POLL_INTERVAL_S = 0.005
RESULT_POLL_S = 0.01
ERROR_BACKOFF_S = 1.0
ERROR_LOG_INTERVAL_S = 5.0


def choose_scan_text(scanner_text, camera_text):
    """白屏 0x02 的统一结果：扫码模块优先，其次摄像头，都没有则为空。"""
    return scanner_text or camera_text or ""


def describe_visual_reply(task, result, packet):
    """按已经编码的报文记录ID、像素误差和拍摄延迟，避免日志与线上值不同。"""
    if task not in stm32_serial.VISUAL_TASKS:
        return "回包 0x%02X bytes=%d" % (task, len(packet))
    count = packet[3]
    if task == runtime_config.STATE_RING:
        # 圆环项为 id/x/y/class 共 6 字节；class 0 为圆环，1..3 为数字模型。
        item_format, item_size = "<BhhB", 6
        rings = sum(1 for index in range(count) if packet[4 + index * item_size + 5] == stm32_serial.RING_CLASS)
    else:
        item_format, item_size = "<Bhh", 5
    targets = [struct.unpack_from(item_format, packet, 4 + index * item_size) for index in range(count)]
    delay_ms = struct.unpack_from("<H", packet, 4 + count * item_size)[0]
    details = ";".join(":".join(str(value) for value in item) for item in targets) or "-"
    seq = 0 if result is None else result["seq"]
    if task == runtime_config.STATE_RING:
        return "回包 0x%02X %d 个圆环 %d 个模型 seq=%d delay_ms=%d targets=%s" % (
            task, rings, count - rings, seq, delay_ms, details)
    return "回包 0x%02X %d 个目标 seq=%d delay_ms=%d targets=%s" % (task, count, seq, delay_ms, details)


class SerialWorker(threading.Thread):
    """Single owner of the serial port for reads and writes.

    REQUEST: each 32-side request is one raw task byte. The newest pending request
    switches to its task, waits for the first newly processed result and sends exactly
    one reply. Older requests still pending in the same step are dropped, so replies
    never lag behind the newest request. Only the task codes passed to ``set_mode`` are answered. With
    ``scan_display`` set, a 0x02 request runs one scan window (SCANNER_WINDOW_S): the QR
    camera and the UART2 scanner are read together, and the reply and the white screen
    both use choose_scan_text(scanner, camera).
    In that white-screen mode, a valid order holding only blue or only light blue makes
    the 0x03/0x04 replies use that one object id for both colours (see scan_order).
    REQUEST also answers 0x05 (path planning) with the locked obstacle list once; the
    state is not changed, and nothing is sent while the obstacles are unlocked.
    CONTINUOUS: the currently selected pipeline's results are sent whenever a
    new result is published; incoming bytes are discarded.
    MANUAL: while the path-planning obstacles are locked, the full obstacle list is
    sent every MANUAL_PLAN_SEND_INTERVAL_S; incoming bytes are discarded.
    """

    def __init__(self, controller, mode=REQUEST, scanner=None, logger=None, capture=None):
        super().__init__(name="serial-worker", daemon=True)
        self.controller = controller
        self._scanner = scanner
        # 调试抓拍（可选）：只在回包之后调用 start(task)，不参与回包。
        self._capture = capture
        # MCU 遥测（@S/@L 行）在请求解析之前截出，按发车写入日志目录。
        self._run_logger = logger if logger is not None else run_logger.RunLogger()
        self._mode = self._checked(mode)
        self._request_tasks = stm32_serial.REQUEST_TASKS
        self._scan_display = False
        self._scan_lock = threading.Lock()
        self._last_scan_text = ""
        # 请求与扫码数据共用一个事件序号，谁后发生谁显示，避免计数不同步。
        self._event_seq = 0
        self._scan_seq = 0
        self._request_seq = 0
        self._last_request_text = ""
        self._task_code_shown = False
        # 白屏订单的蓝/浅蓝回包编号；None 表示不映射。与 _scan_lock 一起读写。
        self._blue_remap = None
        self._active_mode = None
        self._running = True
        self._buffer = bytearray()
        self._last_key = None
        self._last_manual_send = float("-inf")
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

    @property
    def last_scan_text(self):
        with self._scan_lock:
            return self._last_scan_text

    @property
    def screen_text(self):
        """白屏显示的文本：扫码结果与最近一次任务请求（临时调试）中较新的一个。"""
        with self._scan_lock:
            if self._request_seq > self._scan_seq:
                return self._last_request_text
            return self._last_scan_text

    def clear_scan_text(self):
        with self._scan_lock:
            self._last_scan_text = ""
            self._last_request_text = ""
            self._task_code_shown = False
            self._blue_remap = None

    def set_mode(self, mode, request_tasks=None, scan_display=False):
        """Takes effect on the worker thread's next step; buffered bytes are dropped there.

        ``request_tasks`` limits which task codes REQUEST mode answers. None keeps all of
        stm32_serial.REQUEST_TASKS. ``scan_display`` enables keeping QR text for the
        white-screen page; every other mode leaves it False.
        """
        self._mode = self._checked(mode)
        self._request_tasks = tuple(
            stm32_serial.REQUEST_TASKS if request_tasks is None else request_tasks
        )
        self._scan_display = bool(scan_display)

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
        # 先截出 MCU 遥测行，剩下的字节才参与 01–04 请求解析。
        data = self._run_logger.feed(stm32_serial.read_available())
        self._run_logger.tick()
        mode = self._mode
        if mode != self._active_mode:
            self._active_mode = mode
            self._buffer.clear()
            self._last_key = None
        if mode == REQUEST:
            self._buffer.extend(data)
            tasks = stm32_serial.parse_requests(
                self._buffer, self._request_tasks + (stm32_serial.PLAN_REQUEST_TASK,))
            # 只回应最新一个请求；积压的旧请求直接丢弃，避免回包越来越滞后。
            if tasks:
                self._run_logger.event("收到查询 " + " ".join("%02X" % task for task in tasks))
                if self._scan_display:
                    # 临时调试：任务码只显示一次（第一次收到请求时），之后白屏只显示扫码数据。
                    with self._scan_lock:
                        if not self._task_code_shown:
                            self._task_code_shown = True
                            self._event_seq += 1
                            self._request_seq = self._event_seq
                            self._last_request_text = "任务码 0x%02X" % tasks[-1]
                self._answer(tasks[-1])
                self._capture_after_reply(tasks[-1])
        elif mode == MANUAL:
            self._publish_manual()
        else:
            self._publish_continuous()

    def stop(self):
        self._running = False
        if self.is_alive():
            self.join(timeout=2.0)
        self._run_logger.stop()

    def _answer(self, task):
        self.last_error = ""
        if task == stm32_serial.PLAN_REQUEST_TASK:
            self._answer_plan()
            return
        if self._scan_display and task == runtime_config.STATE_QR:
            self._answer_scan()
            return
        result = None
        try:
            self.controller.set_state(task)
            result = self._wait_for_new_result(self.controller.get_pipeline())
        except Exception as exc:
            self._report(exc)
        packet = self._packet(task, result, self._color_remap())
        self._run_logger.event(describe_visual_reply(task, result, packet))
        self._send(packet)

    def _color_remap(self):
        """白屏模式下当前订单的蓝/浅蓝编号映射；调试请求与连续发送不映射。"""
        if not self._scan_display:
            return None
        with self._scan_lock:
            return self._blue_remap

    def _answer_plan(self):
        """0x05 请求：不切换识别状态，只回一次当前锁定的障碍；未锁定时不回包，32 位端超时按无障碍。"""
        status = self.controller.status()
        if not status.get("manual_locked"):
            return
        cells = route_grid.wire_cells(status.get("manual_obstacles", ()))
        try:
            packet = stm32_serial.build_manual_plan_packet(cells, status.get("manual_zone", route_grid.MANUAL_PLAN_ZONE))
        except ValueError as exc:
            self._report(exc)
            return
        self._run_logger.event("回包 0x05 启停区%s %d 个障碍" % (status.get("manual_zone"), len(cells)))
        self._send(packet)

    def _capture_after_reply(self, task):
        """调试抓拍在回包之后启动，不进入请求的关键路径；0x05 路径规划不抓拍。

        只有开关开启且该请求对应的摄像头被选中时才查找发车目录；没有发车目录则记录警告并跳过。
        """
        if self._capture is None or task == stm32_serial.PLAN_REQUEST_TASK:
            return
        if not self._capture.wants(task):
            return
        capture_dir = self._run_logger.current_capture_dir()
        if capture_dir is None:
            log.warning("调试抓拍跳过：当前没有发车目录，请求 0x%02X", task)
            return
        self._run_logger.event("抓拍启动 0x%02X -> %s" % (task, os.path.basename(capture_dir)))
        self._capture.start(task, capture_dir)

    def _answer_scan(self):
        """白屏 0x02：读取二维码摄像头和 UART2 扫码模块，SCANNER_WINDOW_S 只是等待上限。

        拿到任一来源的新文本就立即回包，不等窗口结束。扫码模块的文本优先；两者都没有时回 "0"，
        白屏保持上一次内容。回包后丢弃窗口期间积压的 0x02，避免它们再开一个窗口。
        """
        started = time.monotonic()
        pipeline = None
        seen = 0
        if self._scanner is not None:
            self._scanner.flush()
        # 扫码摄像头没有画面时不启动二维码 pipeline（它会阻塞等待首帧），只用扫码模块，窗口照常结束。
        if device_has_frame(system_config.QR_CAMERA_DEVICE):
            try:
                self.controller.set_state(runtime_config.STATE_QR)
                pipeline = self.controller.get_pipeline()
            except Exception as exc:
                self._report(exc)
        else:
            self._report(RuntimeError("扫码摄像头未就绪，仅使用扫码模块"))
        if pipeline is not None:
            # 只接受窗口开始之后处理完成的新结果，避免拿到请求前的旧文本。
            seen = pipeline.serial_result()["seq"]
        scanner_text = camera_text = ""
        deadline = started + runtime_config.SCANNER_WINDOW_S
        while True:
            if self._scanner is not None:
                lines = self._scanner.poll()
                if lines:
                    scanner_text = lines[-1]
            if pipeline is not None:
                result = pipeline.serial_result()
                if result["seq"] > seen and result["text"]:
                    camera_text = result["text"]
            if scanner_text or camera_text or not self._running or time.monotonic() >= deadline:
                break
            time.sleep(RESULT_POLL_S)
        text = choose_scan_text(scanner_text, camera_text)
        if text:
            # 与 STM32 的 ParseOrder 使用同一规则；不合法的文本不改变已有映射。
            order = scan_order.parse_order(text)
            remap = None if order is None else scan_order.blue_remap_target(order)
            with self._scan_lock:
                self._event_seq += 1
                self._scan_seq = self._event_seq
                self._last_scan_text = text
                if order is not None:
                    self._blue_remap = remap
            if order is not None:
                self._run_logger.event(
                    "订单 %s 蓝/浅蓝 %s" % (text, "统一为 %d" % remap if remap is not None else "不映射"))
        self._send(stm32_serial.build_qr_packet(text))
        source = "scanner" if scanner_text else "camera" if camera_text else "none"
        self._run_logger.event("回包 0x02 来源=%s 耗时=%dms" % (source, round((time.monotonic() - started) * 1000)))
        self._drop_backlog()

    def _drop_backlog(self):
        """丢弃此刻已到达的请求字节。它们早于刚发出的回包；MCU 仍未收到有效结果时会 300 ms 后重发。

        只消耗当前缓冲，之后到达的请求照常处理；遥测行仍交给 run_logger。
        """
        try:
            self._run_logger.feed(stm32_serial.read_available())
        except (serial.SerialException, OSError) as exc:
            self._report(exc)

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
        state = self.controller.get_state()
        if state not in stm32_serial.VISUAL_TASKS and state != runtime_config.STATE_QR:
            return
        result = pipeline.serial_result()
        key = (pipeline, result["seq"])
        if result["seq"] == 0 or key == self._last_key:
            return
        self._last_key = key
        self.last_error = ""
        self._send(self._packet(self.controller.get_state(), result))

    def _publish_manual(self):
        now = time.monotonic()
        if now - self._last_manual_send < runtime_config.MANUAL_PLAN_SEND_INTERVAL_S:
            return
        status = self.controller.status()
        if status.get("state_code") != runtime_config.STATE_MANUAL_PLAN or not status.get("manual_locked"):
            return
        self._last_manual_send = now
        try:
            packet = stm32_serial.build_manual_plan_packet(
                route_grid.wire_cells(status.get("manual_obstacles", ())),
                status.get("manual_zone", route_grid.MANUAL_PLAN_ZONE),
            )
        except ValueError as exc:
            self._report(exc)
            return
        self.last_error = ""
        self._send(packet)

    @staticmethod
    def _packet(task, result, remap=None):
        if task == runtime_config.STATE_QR:
            return stm32_serial.build_qr_packet(result["text"] if result else "")
        if task == runtime_config.STATE_RING:
            if result is None:
                return stm32_serial.build_ring_packet([], [], time.monotonic_ns())
            return stm32_serial.build_ring_packet(
                result["targets"], result.get("models", ()), result["captured_at_ns"])
        if result is None:
            return stm32_serial.build_targets_packet(task, [], time.monotonic_ns())
        targets = result["targets"]
        if task in (runtime_config.STATE_COLOR, runtime_config.STATE_COLOR_YOLO):
            targets = scan_order.remap_targets(targets, remap)
        return stm32_serial.build_targets_packet(task, targets, result["captured_at_ns"])

    def _send(self, packet):
        try:
            stm32_serial.send_packet(packet)
        except (serial.SerialException, OSError) as exc:
            # 失败也写入同次发车目录，不能只留在控制台的节流警告中。
            self._run_logger.event("串口发送失败 bytes=%d error=%s" % (len(packet), exc))
            self._report(exc)

    def _report(self, exc):
        self.last_error = str(exc)
        now = time.monotonic()
        if now - self._last_error_time >= ERROR_LOG_INTERVAL_S:
            log.warning("串口处理失败：%s", exc)
            self._last_error_time = now
