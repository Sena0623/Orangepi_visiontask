"""Minimal STM32 task-1 serial sender for Orange Pi USB-TTL serial."""
import os
import struct
import threading

import serial


_SERIAL_PORT = os.environ.get("STM32_SERIAL_PORT", "/dev/ttyUSB0")
_SERIAL_BAUDRATE = int(os.environ.get("STM32_SERIAL_BAUD", "115200"))
_FRAME_HEADER = b"\xAA\x55"
_TASK1_ID = 0x01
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


def uart(color_id, x_mm, y_mm):
    """Send one color-recognition result to STM32.

    The wire packet is fixed to:
        AA 55 01 color_id x_low x_high y_low y_high

    ``color_id`` is the 1-based color ID (1..6). ``x_mm`` and ``y_mm``
    are signed millimeter offsets.
    """
    color_id = int(color_id)
    if not 1 <= color_id <= 6:
        raise ValueError("color_id must be in the range 1..6")

    x_mm = max(-32768, min(32767, int(x_mm)))
    y_mm = max(-32768, min(32767, int(y_mm)))
    packet = _FRAME_HEADER + struct.pack(
        "<BBhh", _TASK1_ID, color_id, x_mm, y_mm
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
