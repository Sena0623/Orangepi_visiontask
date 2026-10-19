"""USB HID keyboard barcode scanner reader (Linux evdev, exclusive grab).

The scanner enumerates as a plain keyboard (VID:PID 002c:261a). Keystrokes are
read straight from /dev/input/eventN as struct input_event records, so no
extra Python package is needed. The device is grabbed exclusively so scanned
characters are not typed into the desktop or the Qt window.

    python hid_scanner.py            # print each scanned text
    python hid_scanner.py --raw      # print raw key events for diagnosis
"""
import argparse
import logging
import os
import select
import struct
import threading
import time

try:
    import fcntl
except ImportError:  # Windows development machines have no fcntl; the device is Linux only.
    fcntl = None

log = logging.getLogger("hid_scanner")

SCANNER_VENDOR_ID = 0x002C
SCANNER_PRODUCT_ID = 0x261A
DEVICE_ENV = "HID_SCANNER_DEVICE"
SYS_INPUT_ROOT = "/sys/class/input"
EV_KEY = 0x01
EVIOCGRAB = 0x40044590
EVENT_FORMAT = "@llHHi"
EVENT_SIZE = struct.calcsize(EVENT_FORMAT)
SCAN_IDLE_FLUSH_S = 0.15
IDLE_POLL_S = 0.05
RETRY_S = 1.0

KEY_ENTER = 28
KEY_KPENTER = 96
SHIFT_KEYS = {42, 54}
TERMINATOR_KEYS = {KEY_ENTER, KEY_KPENTER}
IGNORED_KEYS = {29, 97, 56, 100, 125, 126, 58, 69, 70}  # ctrl, alt, meta, caps, num, scroll

PLAIN_KEYMAP = {
    2: "1", 3: "2", 4: "3", 5: "4", 6: "5", 7: "6", 8: "7", 9: "8", 10: "9", 11: "0",
    12: "-", 13: "=", 15: "\t",
    16: "q", 17: "w", 18: "e", 19: "r", 20: "t", 21: "y", 22: "u", 23: "i", 24: "o", 25: "p",
    26: "[", 27: "]",
    30: "a", 31: "s", 32: "d", 33: "f", 34: "g", 35: "h", 36: "j", 37: "k", 38: "l",
    39: ";", 40: "'", 41: "`", 43: "\\",
    44: "z", 45: "x", 46: "c", 47: "v", 48: "b", 49: "n", 50: "m",
    51: ",", 52: ".", 53: "/", 57: " ",
    55: "*", 71: "7", 72: "8", 73: "9", 74: "-", 75: "4", 76: "5", 77: "6", 78: "+",
    79: "1", 80: "2", 81: "3", 82: "0", 83: ".", 98: "/",
}

SHIFTED_KEYMAP = dict(PLAIN_KEYMAP)
SHIFTED_KEYMAP.update({
    2: "!", 3: "@", 4: "#", 5: "$", 6: "%", 7: "^", 8: "&", 9: "*", 10: "(", 11: ")",
    12: "_", 13: "+", 26: "{", 27: "}", 39: ":", 40: '"', 41: "~", 43: "|",
    51: "<", 52: ">", 53: "?",
})
SHIFTED_KEYMAP.update({
    code: char.upper() for code, char in PLAIN_KEYMAP.items() if char.isalpha()
})

KEY_NAMES = {
    KEY_ENTER: "KEY_ENTER", KEY_KPENTER: "KEY_KPENTER", 42: "KEY_LEFTSHIFT",
    54: "KEY_RIGHTSHIFT", 15: "KEY_TAB", 57: "KEY_SPACE",
}


def find_device(sys_root=SYS_INPUT_ROOT, device=None):
    """Return the /dev/input path of the scanner, or None if it is not attached."""
    if device:
        return device
    env_device = os.environ.get(DEVICE_ENV)
    if env_device:
        return env_device
    try:
        names = sorted(name for name in os.listdir(sys_root) if name.startswith("event"))
    except OSError:
        return None
    for name in names:
        id_dir = os.path.join(sys_root, name, "device", "id")
        try:
            vendor = int(_read_text(os.path.join(id_dir, "vendor")), 16)
            product = int(_read_text(os.path.join(id_dir, "product")), 16)
        except (OSError, ValueError):
            continue
        if vendor == SCANNER_VENDOR_ID and product == SCANNER_PRODUCT_ID:
            return "/dev/input/" + name
    return None


def _read_text(path):
    with open(path, "r", encoding="ascii") as handle:
        return handle.read().strip()


def split_events(buffer):
    """Unpack complete input_event records; return (events, unconsumed_tail)."""
    usable = len(buffer) - len(buffer) % EVENT_SIZE
    events = []
    for offset in range(0, usable, EVENT_SIZE):
        sec, usec, ev_type, code, value = struct.unpack_from(EVENT_FORMAT, buffer, offset)
        events.append((sec + usec / 1e6, ev_type, code, value))
    return events, bytes(buffer[usable:])


class KeyDecoder:
    """Turn key presses into scanned text. Only press events (value 1) contribute."""

    def __init__(self):
        self._chars = []
        self._shift = False
        self._last_time = None
        self.unknown_codes = set()

    def feed(self, ev_type, code, value, timestamp):
        if ev_type != EV_KEY:
            return []
        scans = []
        if self._chars and self._last_time is not None and timestamp - self._last_time > SCAN_IDLE_FLUSH_S:
            scans += self._take()
        if code in SHIFT_KEYS:
            if value in (0, 1):
                self._shift = value == 1
            return scans
        if value != 1:
            return scans
        if code in TERMINATOR_KEYS:
            scans += self._take()
            self._last_time = None
            return scans
        if code in IGNORED_KEYS:
            return scans
        keymap = SHIFTED_KEYMAP if self._shift else PLAIN_KEYMAP
        char = keymap.get(code)
        if char is None:
            self.unknown_codes.add(code)
            return scans
        self._chars.append(char)
        self._last_time = timestamp
        return scans

    def idle(self, now):
        """Flush text when the scanner stopped sending without a terminator."""
        if self._chars and self._last_time is not None and now - self._last_time > SCAN_IDLE_FLUSH_S:
            return self._take()
        return []

    def flush(self):
        return self._take()

    def _take(self):
        text = "".join(self._chars)
        self._chars = []
        return [text] if text else []


def decode_events(raw, flush=False):
    """Decode a byte stream of input_event records into scanned texts."""
    events, _ = split_events(raw)
    decoder = KeyDecoder()
    scans = []
    for timestamp, ev_type, code, value in events:
        scans += decoder.feed(ev_type, code, value, timestamp)
    if flush:
        scans += decoder.flush()
    return scans


class ScannerReader(threading.Thread):
    """Background reader; reconnects when the scanner is unplugged and replugged."""

    def __init__(self, on_scan=None, on_event=None, device=None, grab=True):
        super().__init__(name="hid-scanner", daemon=True)
        self._on_scan = on_scan
        self._on_event = on_event
        self._device = device
        self._grab = grab
        self._running = True
        self._lock = threading.Lock()
        self.last_scan = ""
        self.scan_count = 0
        self.device_path = None
        self.grabbed = False
        self.last_error = ""

    def run(self):
        while self._running:
            path = find_device(device=self._device)
            if path is None:
                self.last_error = "scanner not found (VID:PID %04x:%04x)" % (SCANNER_VENDOR_ID, SCANNER_PRODUCT_ID)
                time.sleep(RETRY_S)
                continue
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError as exc:
                self.last_error = "open %s: %s" % (path, exc)
                time.sleep(RETRY_S)
                continue
            self.device_path = path
            self.grabbed = self._try_grab(fd)
            try:
                self._read_loop(fd)
            except OSError as exc:
                self.last_error = "read %s: %s" % (path, exc)
                log.warning("扫码设备读取失败：%s", self.last_error)
            finally:
                self.grabbed = False
                self.device_path = None
                os.close(fd)
            if self._running:
                time.sleep(RETRY_S)

    def _try_grab(self, fd):
        if not self._grab or fcntl is None:
            return False
        try:
            fcntl.ioctl(fd, EVIOCGRAB, 1)
            return True
        except OSError as exc:
            self.last_error = "exclusive grab failed: %s" % exc
            log.warning("扫码设备独占失败，按键会同时进入桌面：%s", exc)
            return False

    def _read_loop(self, fd):
        decoder = KeyDecoder()
        pending = b""
        while self._running:
            ready, _, _ = select.select([fd], [], [], IDLE_POLL_S)
            scans = []
            if ready:
                chunk = os.read(fd, EVENT_SIZE * 64)
                if not chunk:
                    raise OSError("device closed")
                events, pending = split_events(pending + chunk)
                for timestamp, ev_type, code, value in events:
                    if ev_type != EV_KEY:
                        continue
                    if self._on_event:
                        self._on_event(ev_type, code, value)
                    scans += decoder.feed(ev_type, code, value, timestamp)
            scans += decoder.idle(time.time())
            for text in scans:
                self._deliver(text)

    def _deliver(self, text):
        with self._lock:
            self.last_scan = text
            self.scan_count += 1
        log.info("扫码内容：%r", text)
        if self._on_scan:
            self._on_scan(text)

    def stop(self):
        self._running = False
        if self.is_alive():
            self.join(timeout=2.0)

    def status(self):
        with self._lock:
            last_scan = self.last_scan
            scan_count = self.scan_count
        return {
            "device": self.device_path,
            "grabbed": self.grabbed,
            "last_scan": last_scan,
            "scan_count": scan_count,
            "error": self.last_error,
        }


_shared_reader = None
_shared_lock = threading.Lock()


def start_shared_reader(grab=True):
    """Process-wide reader: keeps the scanner keyboard grabbed for the whole run."""
    global _shared_reader
    with _shared_lock:
        if _shared_reader is None:
            _shared_reader = ScannerReader(grab=grab)
            _shared_reader.start()
        return _shared_reader


def shared_reader():
    with _shared_lock:
        return _shared_reader


def stop_shared_reader():
    global _shared_reader
    with _shared_lock:
        reader, _shared_reader = _shared_reader, None
    if reader is not None:
        reader.stop()


def _print_scan(text):
    print("SCAN %r" % text, flush=True)


def _print_raw(ev_type, code, value):
    state = {0: "release", 1: "press", 2: "repeat"}.get(value, str(value))
    char = PLAIN_KEYMAP.get(code, "")
    name = KEY_NAMES.get(code, "code %d" % code)
    print("KEY %s char=%r %s" % (name, char, state), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="USB HID 扫码模块读取")
    parser.add_argument("--raw", action="store_true", help="打印原始按键事件（用于确认结束符和布局）")
    parser.add_argument("--device", help="指定 /dev/input/eventN，默认按 VID:PID 自动查找")
    parser.add_argument("--no-grab", action="store_true", help="不独占抓取，按键同时进入桌面")
    parser.add_argument("--seconds", type=float, help="运行指定秒数后退出，默认一直运行")
    args = parser.parse_args(argv)

    reader = ScannerReader(
        on_scan=None if args.raw else _print_scan,
        on_event=_print_raw if args.raw else None,
        device=args.device,
        grab=not args.no_grab,
    )
    reader.start()
    try:
        time.sleep(0.5)
        print("device=%s grabbed=%s" % (reader.device_path, reader.grabbed), flush=True)
        if args.seconds is not None:
            time.sleep(args.seconds)
        else:
            while True:
                time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
    print("status %r" % reader.status(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
