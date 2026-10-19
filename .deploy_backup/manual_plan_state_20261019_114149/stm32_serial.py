"""Generic STM32 serial sender with USB reconnect support."""
import logging
import struct
import threading
import time

import serial

import runtime_config
import system_config

log = logging.getLogger("stm32_serial")

_FRAME_HEADER = bytes((0xAA, 0x55))
_TASK_ITEM_RANGES = {1: (1, 6), 2: (1, 3)}
# 32 位端应答帧：AA 55 task status，共 4 字节。status 的含义待 32 位端确认。
_RX_FRAME_LENGTHS = {runtime_config.TASK_MANUAL_PLAN: 4}
_serial = None
_serial_lock = threading.Lock()
_rx_buffer = bytearray()


def _get_serial():
    global _serial
    if _serial is None or not _serial.is_open:
        _serial = serial.Serial(
            port=system_config.STM32_SERIAL_PORT,
            baudrate=system_config.STM32_SERIAL_BAUD,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0,
            write_timeout=1,
        )
    return _serial


def _close_serial_unlocked():
    global _serial
    _rx_buffer.clear()
    if _serial is not None:
        try:
            _serial.close()
        finally:
            _serial = None


def _write_with_retry(build_packet):
    """Write one packet; a failed handle is discarded and the write retried once.

    ``build_packet`` runs after the port is opened on each attempt, so time-stamped
    fields are computed at the moment of writing.
    """
    with _serial_lock:
        last_error = None
        for _attempt in range(2):
            try:
                port = _get_serial()
                packet = build_packet()
                port.write(packet)
                port.flush()
                return packet
            except (serial.SerialException, OSError) as exc:
                last_error = exc
                _close_serial_unlocked()
        raise last_error


def _elapsed_ms(captured_at_ns):
    return min(0xFFFF, max(0, (time.monotonic_ns() - int(captured_at_ns)) // 1_000_000))


def uart(item_id, x_mm, y_mm, task_id=1, *, captured_at_ns):
    """Send one result using the common 10-byte STM32 packet.

    Packet format: ``AA 55 task_id item_id x_low x_high y_low y_high delay_low delay_high``.
    Task 1 accepts item IDs 1..6; task 2 accepts IDs 1..3. Both current callers
    send current-frame pixel offsets as signed int16. The final uint16 is elapsed milliseconds
    from capture completion to immediately before the successful write attempt.
    x_mm/y_mm argument names remain available for older callers.
    A failed handle is discarded and this call retries once using the configured
    serial path. The delay is recomputed after opening the port on each attempt.
    """
    task_id = int(task_id)
    item_id = int(item_id)
    valid_range = _TASK_ITEM_RANGES.get(task_id)
    if valid_range is None:
        raise ValueError("task_id must be 1 or 2")
    if not valid_range[0] <= item_id <= valid_range[1]:
        raise ValueError(
            "item_id must be in %d..%d for task_id %d"
            % (valid_range[0], valid_range[1], task_id)
        )

    x_mm = max(-32768, min(32767, int(x_mm)))
    y_mm = max(-32768, min(32767, int(y_mm)))
    payload = _FRAME_HEADER + struct.pack("<BBhh", task_id, item_id, x_mm, y_mm)
    return _write_with_retry(lambda: payload + struct.pack("<H", _elapsed_ms(captured_at_ns)))


def send_manual_plan(obstacles_mm):
    """Send the manual-plan obstacle list to the STM32 (task 0x05).

    Frame: ``AA 55 05 count (x_low x_high y_low y_high) * count``, coordinates are
    signed int16 little-endian in mm. Coordinates use the PC route_sim frame: origin
    bottom-left, x right, y up. The start zone is not sent; the STM32 plans for zone 2.
    Planning happens on the STM32, not on this board.
    """
    points = [(_checked_mm(x_mm), _checked_mm(y_mm)) for x_mm, y_mm in obstacles_mm]
    if len(points) > runtime_config.MANUAL_PLAN_MAX_OBSTACLES:
        raise ValueError(
            "obstacle count %d exceeds limit %d"
            % (len(points), runtime_config.MANUAL_PLAN_MAX_OBSTACLES)
        )
    body = struct.pack("<BB", runtime_config.TASK_MANUAL_PLAN, len(points))
    body += b"".join(struct.pack("<hh", x_mm, y_mm) for x_mm, y_mm in points)
    return _write_with_retry(lambda: _FRAME_HEADER + body)


def _checked_mm(value):
    value = int(value)
    if not -32768 <= value <= 32767:
        raise ValueError("coordinate %d mm is outside int16" % value)
    return value


def _manual_plan_response(frame):
    """0x05 应答处理函数：AA 55 05 status。"""
    return {"task": frame[2], "status": frame[3]}


_RX_HANDLERS = {runtime_config.TASK_MANUAL_PLAN: _manual_plan_response}


def poll_responses():
    """Return responses already received from the STM32, without opening the port.

    Non-blocking: the port is opened only by a send, so polling never starts a
    connection on its own.
    """
    global _serial
    with _serial_lock:
        port = _serial
        if port is None or not port.is_open:
            return []
        try:
            data = port.read(port.in_waiting)
        except (serial.SerialException, OSError) as exc:
            log.warning("串口接收失败：%s", exc)
            _close_serial_unlocked()
            return []
    _rx_buffer.extend(data)
    return _parse_responses()


def _parse_responses():
    responses = []
    while True:
        start = _rx_buffer.find(_FRAME_HEADER)
        if start < 0:
            # 末尾单独的 0xAA 可能是下一帧的帧头，保留它。
            _rx_buffer[:] = _rx_buffer[-1:] if _rx_buffer[-1:] == b"\xaa" else b""
            return responses
        del _rx_buffer[:start]
        if len(_rx_buffer) < 3:
            return responses
        task = _rx_buffer[2]
        length = _RX_FRAME_LENGTHS.get(task)
        if length is None:
            log.warning("丢弃未知任务编号的串口帧：0x%02X", task)
            del _rx_buffer[:2]
            continue
        if len(_rx_buffer) < length:
            return responses
        frame = bytes(_rx_buffer[:length])
        del _rx_buffer[:length]
        responses.append(_RX_HANDLERS[task](frame))


def close_uart():
    """Close the shared connection; the next ``uart`` call opens it again."""
    with _serial_lock:
        _close_serial_unlocked()
