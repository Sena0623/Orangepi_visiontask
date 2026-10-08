"""Generic STM32 serial sender with USB reconnect support."""
import struct
import threading

import serial

import system_config


_FRAME_HEADER = bytes((0xAA, 0x55))
_TASK_ITEM_RANGES = {1: (1, 6), 2: (1, 3)}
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


def uart(item_id, x_mm, y_mm, task_id=1):
    """Send one result using the common 8-byte STM32 packet.

    Packet format: ``AA 55 task_id item_id x_low x_high y_low y_high``.
    Task 1 accepts item IDs 1..6 (millimeter offsets); task 2 accepts IDs
    1..3 (current-frame pixel offsets). x_mm/y_mm argument names remain
    available for older callers; the wire values are signed int16.
    If USB-TTL is unplugged, the failed handle is discarded and the next
    send retries once with a newly opened ``/dev/ttyUSB0`` connection.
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
    packet = _FRAME_HEADER + struct.pack("<BBhh", task_id, item_id, x_mm, y_mm)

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


def close_uart():
    """Close the shared connection; the next ``uart`` call opens it again."""
    with _serial_lock:
        _close_serial_unlocked()
