"""UART2 扫码模块：按行接收文本，只返回完整的一行（CR、LF 或 CRLF 结束）。"""
import logging

import serial

import system_config

log = logging.getLogger("scanner_uart")

LINE_MAX_BYTES = 255
_CR = 0x0D
_LF = 0x0A


class ScannerLineParser:
    """把任意分片的字节流切成完整文本行；没有结束符的部分留到下次拼接。"""

    def __init__(self):
        self._line = bytearray()
        self._overflow = False

    def feed(self, data):
        lines = []
        for byte in data:
            if byte in (_CR, _LF):
                # 空行直接忽略（CRLF 的 LF 也落在这里），超长行整行丢弃。
                if self._line and not self._overflow:
                    lines.append(bytes(self._line).decode("utf-8", "ignore").strip())
                self._line.clear()
                self._overflow = False
            elif len(self._line) < LINE_MAX_BYTES:
                self._line.append(byte)
            else:
                self._overflow = True
        return [line for line in lines if line]


class ScannerReader:
    """UART2 扫码模块的非阻塞读取。延迟打开，任何串口错误都不抛出：端口不可用时等同于没有扫码数据。"""

    def __init__(self, port=None, baud=None):
        self.port_name = port or system_config.SCANNER_SERIAL_PORT
        self.baud = baud or system_config.SCANNER_SERIAL_BAUD
        self.last_error = ""
        self._serial = None
        self._parser = ScannerLineParser()

    def flush(self):
        """新的扫码窗口开始前丢弃旧字节和未完成的半行。"""
        self._parser = ScannerLineParser()
        self._run(lambda port: port.reset_input_buffer())

    def poll(self):
        """返回上次调用以来收到的完整行，不阻塞。"""
        data = self._run(self._read_available)
        return self._parser.feed(data or b"")

    @staticmethod
    def _read_available(port):
        waiting = port.in_waiting
        return port.read(waiting) if waiting else b""

    def _run(self, action):
        try:
            if self._serial is None:
                self._serial = serial.Serial(
                    port=self.port_name,
                    baudrate=self.baud,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=0,
                )
            result = action(self._serial)
            self.last_error = ""
            return result
        except (serial.SerialException, OSError) as exc:
            self._close()
            # 同一个错误只记录一次，避免扫码窗口内每 5 ms 刷屏。
            if str(exc) != self.last_error:
                log.warning("扫码模块串口不可用：%s", exc)
            self.last_error = str(exc)
            return None

    def _close(self):
        if self._serial is not None:
            try:
                self._serial.close()
            except (serial.SerialException, OSError):
                pass
        self._serial = None
