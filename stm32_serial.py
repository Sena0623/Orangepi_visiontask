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
# 白屏模式（扫码显示）与调试页“等待请求”模式一样响应全部任务请求。
SCAN_REQUEST_TASKS = REQUEST_TASKS
# 路径规划请求 0x05：只在请求模式下回应当前锁定的障碍，不进入 REQUEST_TASKS（那里只决定识别任务）。
PLAN_REQUEST_TASK = runtime_config.STATE_MANUAL_PLAN
VISUAL_TASKS = (
    runtime_config.STATE_RING,
    runtime_config.STATE_COLOR,
    runtime_config.STATE_COLOR_YOLO,
)
# 0x03/0x04 仍是 5 字节目标项；0x01 使用 build_ring_packet 的 6 字节目标项（含 class）。
COLOR_VISUAL_TASKS = (
    runtime_config.STATE_COLOR,
    runtime_config.STATE_COLOR_YOLO,
)
RING_CLASS = 0  # 圆环目标的 class；数字模型结果使用 1..3（标签值）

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
    """Consume ``buffer`` and return the task codes it carries, in arrival order.

    32-side requests are single raw task bytes (01/02/03/04), so every byte in ``allowed``
    is one request. Other bytes are ignored and the buffer is emptied.
    """
    tasks = [byte for byte in buffer if byte in allowed]
    del buffer[:]
    return tasks


def _clamp_int16(value):
    return max(-32768, min(32767, int(value)))


def _delay_ms(captured_at_ns):
    elapsed = (time.monotonic_ns() - int(captured_at_ns)) // 1_000_000
    return max(0, min(0xFFFF, elapsed))


def build_targets_packet(task, targets, captured_at_ns):
    """Colour result (0x03/0x04): header, task, count, [id, x, y]*, delay_ms, tail.

    Coordinates are signed int16 pixel offsets; all integers are little-endian.
    ``delay_ms`` is the time from frame capture to packet construction.
    0x01 must use build_ring_packet instead.
    """
    task = int(task)
    if task not in COLOR_VISUAL_TASKS:
        raise ValueError("colour visual task must be 0x03 or 0x04")
    items = list(targets)[:MAX_COUNT]
    packet = bytearray(FRAME_HEADER + bytes((task, len(items))))
    for item_id, x_px, y_px in items:
        if not 0 <= int(item_id) <= 255:
            raise ValueError("object id must fit in one byte")
        packet += struct.pack("<Bhh", int(item_id), _clamp_int16(x_px), _clamp_int16(y_px))
    packet += struct.pack("<H", _delay_ms(captured_at_ns))
    packet += FRAME_TAIL
    return bytes(packet)


def build_ring_packet(ring_targets, model_targets, captured_at_ns):
    """Ring result (0x01): header, 0x01, count, [id, x, y, class]*, delay_ms, tail.

    ``ring_targets`` are (id, x, y) with class 0. ``model_targets`` are (x, y, class) from the
    digit model with class 1..3; they get ids continuing after the ring items (N+1, N+2, ...)
    so ids stay unique in one packet. Count is capped at MAX_COUNT: every ring item is kept
    first, then as many model items as still fit.
    """
    ring_items = [(int(item_id), x_px, y_px, RING_CLASS) for item_id, x_px, y_px in list(ring_targets)[:MAX_COUNT]]
    room = MAX_COUNT - len(ring_items)
    model_items = []
    for index, (x_px, y_px, class_id) in enumerate(list(model_targets)[:room], len(ring_items) + 1):
        if not 1 <= int(class_id) <= 255:
            raise ValueError("model class must be 1..255, got %r" % (class_id,))
        model_items.append((index, x_px, y_px, int(class_id)))
    items = ring_items + model_items
    packet = bytearray(FRAME_HEADER + bytes((runtime_config.STATE_RING, len(items))))
    for item_id, x_px, y_px, class_id in items:
        if not 0 <= item_id <= 255:
            raise ValueError("object id must fit in one byte")
        packet += struct.pack("<BhhB", item_id, _clamp_int16(x_px), _clamp_int16(y_px), class_id)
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


def build_manual_plan_packet(cells, zone):
    """Path-planning frame: header, 0x05, zone, count, [cell]*count, tail.

    ``zone`` is the start zone (1 or 2), one byte, placed before the obstacle count so the
    32-bit side validates it first. Each cell is a grid number 1..CELL_COUNT
    (route_grid.cell_number); numbers must be distinct and the count is limited to
    MANUAL_PLAN_MAX_OBSTACLES. Invalid input raises before anything is written.
    """
    zone = int(zone)
    if zone not in route_grid.START_ZONES:
        raise ValueError("start zone must be 1 or 2, got %d" % zone)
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
    packet = bytearray(FRAME_HEADER + bytes((runtime_config.STATE_MANUAL_PLAN, zone, len(items))))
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
