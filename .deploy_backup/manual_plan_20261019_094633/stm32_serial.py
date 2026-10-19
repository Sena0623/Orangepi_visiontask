"""Generic STM32 serial sender with USB reconnect support."""
import struct
import threading
import time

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

    with _serial_lock:
        last_error = None
        for _attempt in range(2):
            try:
                port = _get_serial()
                delay_ms = min(
                    0xFFFF,
                    max(0, (time.monotonic_ns() - int(captured_at_ns)) // 1_000_000),
                )
                packet = payload + struct.pack("<H", delay_ms)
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
