"""Shared STM32 serial sender for color and numbered-ring results."""
import os
import struct
import threading

import serial


_SERIAL_PORT = os.environ.get("STM32_SERIAL_PORT", "/dev/ttyUSB0")
_SERIAL_BAUDRATE = int(os.environ.get("STM32_SERIAL_BAUD", "115200"))
_FRAME_HEADER = bytes((0xAA, 0x55))
_TASK_ITEM_RANGES = {1: (1, 6), 2: (1, 3)}
_serial = None
_serial_lock = threading.Lock()


def _get_serial():
    global _serial
    if _serial is None or not _serial.is_open:
        _serial = serial.Serial(
            port=_SERIAL_PORT,
            baudrate=_SERIAL_BAUDRATE,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0,
            write_timeout=1,
        )
    return _serial


def uart(item_id, x_mm, y_mm, task_id=1):
    """Send one task-1 color or task-2 numbered-ring result.

    Wire format: AA 55 task_id item_id x_low x_high y_low y_high.
    Color calls may omit task_id; numbered-ring calls use task_id=2.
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
    packet = _FRAME_HEADER + struct.pack(
        "<BBhh", task_id, item_id, x_mm, y_mm
    )

    with _serial_lock:
        port = _get_serial()
        port.write(packet)
        port.flush()
    return packet


def close_uart():
    """Close the shared serial connection, if it is open."""
    global _serial
    with _serial_lock:
        if _serial is not None:
            _serial.close()
            _serial = None
