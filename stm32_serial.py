"""STM32 UART protocol (RK3566 UART3-M0): fixed 5-byte requests in, variable-length results out."""
import struct
import threading
import time

import serial

import route_grid
import runtime_config
import system_config


FRAME_HEADER = b"\xAA\x55"
FRAME_TAIL = b"\x55\xAA"
REQUEST_LENGTH = 5
MAX_COUNT = 255
REQUEST_TASKS = (
    runtime_config.STATE_RING,
    runtime_config.STATE_QR,
    runtime_config.STATE_COLOR,
    runtime_config.STATE_COLOR_YOLO,
)
# 默认模式只响应二维码请求；调试页“等待请求”模式使用 REQUEST_TASKS。
SCAN_REQUEST_TASKS = (runtime_config.STATE_QR,)
VISUAL_TASKS = (
    runtime_config.STATE_RING,
    runtime_config.STATE_COLOR,
    runtime_config.STATE_COLOR_YOLO,
)

_serial = None
_serial_lock = threading.Lock()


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
    if _serial is not None:
        try:
            _serial.close()
        finally:
            _serial = None


def close_uart():
    """Close the shared connection; the next call opens it again."""
    with _serial_lock:
        _close_serial_unlocked()


def read_available():
    """Return bytes already waiting on the port without blocking."""
    with _serial_lock:
        try:
            port = _get_serial()
            waiting = port.in_waiting
            return port.read(waiting) if waiting else b""
        except (serial.SerialException, OSError):
            _close_serial_unlocked()
            raise


def send_packet(packet):
    """Write one complete frame; a failed handle is dropped and retried once."""
    with _serial_lock:
        last_error = None
        for _attempt in range(2):
            try:
                port = _get_serial()
                port.write(packet)
                port.flush()
                return packet
            except (serial.SerialException, OSError) as exc:
                last_error = exc
                _close_serial_unlocked()
        raise last_error


def parse_requests(buffer, allowed=REQUEST_TASKS):
    """Consume complete request frames from ``buffer`` and return their task codes.

    Only task codes in ``allowed`` are returned. Bytes that do not form a valid
    request are skipped one at a time, so a corrupted or partial frame cannot
    block the frames that follow it.
    """
    tasks = []
    while True:
        start = buffer.find(FRAME_HEADER)
        if start < 0:
            buffer[:] = buffer[-1:] if buffer[-1:] == b"\xAA" else b""
            return tasks
        del buffer[:start]
        if len(buffer) < REQUEST_LENGTH:
            return tasks
        if buffer[3:5] == FRAME_TAIL and buffer[2] in allowed:
            tasks.append(buffer[2])
            del buffer[:REQUEST_LENGTH]
        else:
            del buffer[0]


def _clamp_int16(value):
    return max(-32768, min(32767, int(value)))


def _delay_ms(captured_at_ns):
    elapsed = (time.monotonic_ns() - int(captured_at_ns)) // 1_000_000
    return max(0, min(0xFFFF, elapsed))


def build_targets_packet(task, targets, captured_at_ns):
    """Visual result: header, task, count, [id, x, y]*, delay_ms, tail.

    Coordinates are signed int16 pixel offsets; all integers are little-endian.
    ``delay_ms`` is the time from frame capture to packet construction.
    """
    task = int(task)
    if task not in VISUAL_TASKS:
        raise ValueError("visual task must be 0x01, 0x03 or 0x04")
    items = list(targets)[:MAX_COUNT]
    packet = bytearray(FRAME_HEADER + bytes((task, len(items))))
    for item_id, x_px, y_px in items:
        if not 0 <= int(item_id) <= 255:
            raise ValueError("object id must fit in one byte")
        packet += struct.pack("<Bhh", int(item_id), _clamp_int16(x_px), _clamp_int16(y_px))
    packet += struct.pack("<H", _delay_ms(captured_at_ns))
    packet += FRAME_TAIL
    return bytes(packet)


def build_qr_packet(text):
    """QR result: header, 0x02, length, UTF-8 content, tail. Empty means ``0``."""
    content = (text or "").encode("utf-8")
    if len(content) > MAX_COUNT:
        content = content[:MAX_COUNT].decode("utf-8", "ignore").encode("utf-8")
    if not content:
        content = b"0"
    return FRAME_HEADER + bytes((runtime_config.STATE_QR, len(content))) + content + FRAME_TAIL


def build_manual_plan_packet(cells):
    """Path-planning obstacles: header, 0x05, count, [cell]*count, tail.

    Each cell is a grid number 1..CELL_COUNT (route_grid.cell_number). Numbers must be
    distinct and the count is limited to MANUAL_PLAN_MAX_OBSTACLES. Invalid input raises
    before anything is written.
    """
    items = [int(number) for number in cells]
    if len(items) > runtime_config.MANUAL_PLAN_MAX_OBSTACLES:
        raise ValueError(
            "obstacle count %d exceeds limit %d"
            % (len(items), runtime_config.MANUAL_PLAN_MAX_OBSTACLES)
        )
    if len(set(items)) != len(items):
        raise ValueError("duplicate cell number in obstacle list")
    for number in items:
        if not 1 <= number <= route_grid.CELL_COUNT:
            raise ValueError("cell number outside 1..%d: %d" % (route_grid.CELL_COUNT, number))
    packet = bytearray(FRAME_HEADER + bytes((runtime_config.STATE_MANUAL_PLAN, len(items))))
    packet += bytes(items)
    packet += FRAME_TAIL
    return bytes(packet)


def target_offset(point, frame_shape):
    """Pixel offset from the configured target center; right and up are positive."""
    height, width = frame_shape[:2]
    ratio_x, ratio_y = runtime_config.RING_TARGET_CENTER_RATIO
    x, y = point
    return round(x - width * ratio_x), round(-(y - height * ratio_y))


class SerialOutput:
    """Latest published result. One render thread writes; the serial worker reads."""

    def __init__(self):
        self._result = {"seq": 0, "targets": [], "text": "", "captured_at_ns": 0}

    def publish(self, targets=(), text="", captured_at_ns=0):
        self._result = {
            "seq": self._result["seq"] + 1,
            "targets": list(targets),
            "text": text,
            "captured_at_ns": captured_at_ns,
        }

    def snapshot(self):
        return self._result
