"""Hardware-free tests for the HID barcode scanner reader."""
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hid_scanner as scanner

EV_KEY = scanner.EV_KEY
PRESS = 1
RELEASE = 0
REPEAT = 2
SHIFT = 42
ENTER = scanner.KEY_ENTER
KP_ENTER = scanner.KEY_KPENTER


def event(code, value=PRESS, sec=0, usec=0, ev_type=EV_KEY):
    return struct.pack(scanner.EVENT_FORMAT, sec, usec, ev_type, code, value)


def key_taps(codes, start_usec=0, step_usec=1000, sec=0):
    data = b""
    usec = start_usec
    for code in codes:
        data += event(code, PRESS, sec, usec)
        data += event(code, RELEASE, sec, usec + 500)
        usec += step_usec
    return data


class EventDecodingTests(unittest.TestCase):
    def test_letters_digits_and_enter_terminate_one_scan(self):
        codes = [30, 31, 32, 2, 3, ENTER]  # a s d 1 2 Enter
        self.assertEqual(scanner.decode_events(key_taps(codes)), ["asd12"])

    def test_shift_gives_uppercase_and_symbols(self):
        raw = event(SHIFT, PRESS, 0, 0)
        raw += event(30, PRESS, 0, 1000) + event(30, RELEASE, 0, 1500)
        raw += event(2, PRESS, 0, 2000) + event(2, RELEASE, 0, 2500)
        raw += event(SHIFT, RELEASE, 0, 3000)
        raw += event(2, PRESS, 0, 4000) + event(2, RELEASE, 0, 4500)
        raw += event(ENTER, PRESS, 0, 5000)
        self.assertEqual(scanner.decode_events(raw), ["A!1"])

    def test_keypad_enter_is_also_a_terminator(self):
        codes = [16, 17, KP_ENTER]
        self.assertEqual(scanner.decode_events(key_taps(codes)), ["qw"])

    def test_release_and_repeat_do_not_add_characters(self):
        raw = event(30, PRESS) + event(30, REPEAT) + event(30, RELEASE) + event(ENTER, PRESS)
        self.assertEqual(scanner.decode_events(raw), ["a"])

    def test_non_key_events_are_ignored(self):
        raw = event(30, PRESS, ev_type=0) + event(31, PRESS) + event(ENTER, PRESS)
        self.assertEqual(scanner.decode_events(raw), ["s"])

    def test_idle_gap_flushes_text_without_terminator(self):
        raw = key_taps([30, 31], start_usec=0, step_usec=10_000)
        raw += event(32, PRESS, 0, 900_000) + event(32, RELEASE, 0, 900_500)
        raw += event(ENTER, PRESS, 0, 920_000)
        self.assertEqual(scanner.decode_events(raw), ["as", "d"])

    def test_flush_returns_trailing_text_when_requested(self):
        raw = key_taps([30, 31])
        self.assertEqual(scanner.decode_events(raw), [])
        self.assertEqual(scanner.decode_events(raw, flush=True), ["as"])

    def test_unknown_key_codes_are_recorded_not_inserted(self):
        decoder = scanner.KeyDecoder()
        self.assertEqual(decoder.feed(EV_KEY, 1, PRESS, 0.0), [])
        self.assertEqual(decoder.feed(EV_KEY, 30, PRESS, 0.01), [])
        self.assertEqual(decoder.flush(), ["a"])
        self.assertEqual(decoder.unknown_codes, {1})

    def test_split_events_keeps_partial_record_for_next_read(self):
        full = event(30, PRESS) + event(ENTER, PRESS)
        events, rest = scanner.split_events(full[:-5])
        self.assertEqual(len(events), 1)
        self.assertEqual(len(rest), scanner.EVENT_SIZE - 5)
        events, rest = scanner.split_events(rest + full[-5:])
        self.assertEqual([code for _, _, code, _ in events], [ENTER])
        self.assertEqual(rest, b"")


class DeviceDiscoveryTests(unittest.TestCase):
    def make_sysfs(self, entries):
        root = tempfile.mkdtemp()
        for name, vendor, product in entries:
            id_dir = Path(root) / name / "device" / "id"
            id_dir.mkdir(parents=True)
            (id_dir / "vendor").write_text(vendor + "\n")
            (id_dir / "product").write_text(product + "\n")
        return root

    def test_finds_scanner_by_vendor_and_product(self):
        root = self.make_sysfs([("event0", "0001", "0001"), ("event3", "002c", "261a")])
        self.assertEqual(scanner.find_device(sys_root=root), "/dev/input/event3")

    def test_returns_none_when_scanner_absent(self):
        root = self.make_sysfs([("event0", "0001", "0001")])
        self.assertIsNone(scanner.find_device(sys_root=root))

    def test_returns_none_when_sysfs_missing(self):
        self.assertIsNone(scanner.find_device(sys_root="/nonexistent-sysfs-root"))

    def test_explicit_device_wins(self):
        self.assertEqual(scanner.find_device(device="/dev/input/event9"), "/dev/input/event9")

    def test_reader_reports_not_found_without_hardware(self):
        reader = scanner.ScannerReader(device="/dev/input/does-not-exist-hid-test")
        reader.start()
        try:
            for _ in range(20):
                if reader.last_error:
                    break
                time.sleep(0.05)
        finally:
            reader.stop()
        self.assertIn("open", reader.last_error)
        self.assertFalse(reader.grabbed)
        self.assertEqual(reader.status()["scan_count"], 0)


if __name__ == "__main__":
    unittest.main()
