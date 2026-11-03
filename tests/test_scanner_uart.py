"""Hardware-free tests for the UART2 scanner: line framing, source selection, and the 0x02 scan window."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_config as cfg
import scanner_uart
import serial_responder
import stm32_serial as uart

SAMPLE = bytes.fromhex("36 31 35 2B 31 32 33 2B 31 35 36 2B 33 31 32 0D")


class ScannerLineParserTests(unittest.TestCase):
    def test_sample_frame_decodes_to_text(self):
        self.assertEqual(scanner_uart.ScannerLineParser().feed(SAMPLE), ["615+123+156+312"])

    def test_cr_lf_and_crlf_terminators(self):
        parser = scanner_uart.ScannerLineParser()
        self.assertEqual(parser.feed(b"A\rB\nC\r\nD"), ["A", "B", "C"])
        self.assertEqual(parser.feed(b"\r"), ["D"])

    def test_fragments_are_joined_until_terminator(self):
        parser = scanner_uart.ScannerLineParser()
        self.assertEqual(parser.feed(b"615+1"), [])
        self.assertEqual(parser.feed(b"23\r"), ["615+123"])

    def test_empty_and_whitespace_lines_are_ignored(self):
        self.assertEqual(scanner_uart.ScannerLineParser().feed(b"\r\n \r\n\r"), [])

    def test_overlong_line_is_dropped_and_next_line_kept(self):
        parser = scanner_uart.ScannerLineParser()
        self.assertEqual(parser.feed(b"X" * 300 + b"\rOK\r"), ["OK"])


class ChooseScanTextTests(unittest.TestCase):
    def test_scanner_wins_even_when_camera_differs(self):
        self.assertEqual(serial_responder.choose_scan_text("S", "C"), "S")

    def test_camera_used_when_scanner_silent(self):
        self.assertEqual(serial_responder.choose_scan_text("", "C"), "C")

    def test_empty_when_neither_has_data(self):
        self.assertEqual(serial_responder.choose_scan_text("", ""), "")


class FakeScanner:
    """stale: bytes already in the port before the request (flush drops them).
    during: batches that arrive inside the window (one per poll call)."""

    def __init__(self, stale=(), during=()):
        self.stale = [list(batch) for batch in stale]
        self.during = [list(batch) for batch in during]

    def flush(self):
        self.stale = []

    def poll(self):
        if self.stale:
            return []
        return self.during.pop(0) if self.during else []


class FakePipeline:
    def __init__(self, text):
        self.text = text
        self.seq = 0

    def serial_result(self):
        self.seq += 1
        return {"seq": self.seq, "targets": [], "text": self.text, "captured_at_ns": 0}

    def stop(self):
        pass


class FakeController:
    def __init__(self, text=""):
        self.text = text
        self.pipeline = None
        self.state = None

    def set_state(self, state):
        if self.pipeline is None or self.state != state:
            self.pipeline = FakePipeline(self.text)
            self.state = state

    def get_pipeline(self):
        return self.pipeline

    def stop(self):
        self.pipeline = None


class ScanReplyTests(unittest.TestCase):
    REQUEST_QR = b"\x02"

    def setUp(self):
        patcher = patch.object(cfg, "SCANNER_WINDOW_S", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)
        camera_patch = patch.object(serial_responder, "device_has_frame", return_value=True)
        camera_patch.start()
        self.addCleanup(camera_patch.stop)

    def request(self, worker, sent):
        with patch.object(uart, "read_available", return_value=self.REQUEST_QR), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()

    def make_worker(self, controller, scanner):
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST, scanner=scanner)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        return worker

    def test_scanner_only_replies_protocol_frame_and_shows_text(self):
        worker = self.make_worker(FakeController(""), FakeScanner(during=[["615+123+156+312"]]))
        sent = []
        self.request(worker, sent)
        self.assertEqual(sent, [bytes.fromhex("aa55020f") + b"615+123+156+312" + bytes.fromhex("55aa")])
        self.assertEqual(worker.last_scan_text, "615+123+156+312")

    def test_camera_only_is_used_when_scanner_silent(self):
        worker = self.make_worker(FakeController("HELLO"), FakeScanner())
        sent = []
        self.request(worker, sent)
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(worker.last_scan_text, "HELLO")

    def test_scanner_wins_when_both_have_different_data(self):
        worker = self.make_worker(FakeController("HELLO"), FakeScanner(during=[["SCAN"]]))
        sent = []
        self.request(worker, sent)
        self.assertEqual(sent, [uart.build_qr_packet("SCAN")])
        self.assertEqual(worker.last_scan_text, "SCAN")

    def test_neither_replies_zero_and_keeps_previous_screen_text(self):
        scanner = FakeScanner(during=[["A"], []])
        worker = self.make_worker(FakeController(""), scanner)
        sent = []
        self.request(worker, sent)
        self.request(worker, sent)
        self.assertEqual(sent[0], uart.build_qr_packet("A"))
        self.assertEqual(sent[1], uart.build_qr_packet(""))
        self.assertEqual(worker.last_scan_text, "A")

    def test_scanner_alone_replies_when_qr_camera_has_no_frame(self):
        controller = FakeController("HELLO")
        worker = self.make_worker(controller, FakeScanner(during=[["615+123+156+312"]]))
        sent = []
        with patch.object(serial_responder, "device_has_frame", return_value=False):
            self.request(worker, sent)
        self.assertEqual(sent, [uart.build_qr_packet("615+123+156+312")])
        self.assertIsNone(controller.state)
        self.assertEqual(worker.screen_text, "615+123+156+312")

    def test_data_received_before_request_is_flushed(self):
        scanner = FakeScanner(stale=[["OLD"]])
        worker = self.make_worker(FakeController("HELLO"), scanner)
        sent = []
        self.request(worker, sent)
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(worker.last_scan_text, "HELLO")


class CountingScanner(FakeScanner):
    def __init__(self, batches):
        super().__init__(during=batches)
        self.polls = 0

    def poll(self):
        self.polls += 1
        return super().poll()


class EarlyReplyTests(unittest.TestCase):
    """SCANNER_WINDOW_S is the upper bound: a reply goes out as soon as text arrives."""

    REQUEST_QR = b""

    def setUp(self):
        window_patch = patch.object(cfg, "SCANNER_WINDOW_S", 2.0)
        window_patch.start()
        self.addCleanup(window_patch.stop)
        camera_patch = patch.object(serial_responder, "device_has_frame", return_value=True)
        camera_patch.start()
        self.addCleanup(camera_patch.stop)

    def make_worker(self, controller, scanner):
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST, scanner=scanner)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        return worker

    def test_scanner_text_replies_before_window_deadline(self):
        scanner = CountingScanner([[], [], ["615+123+156+312"], ["LATER"]])
        worker = self.make_worker(FakeController(""), scanner)
        sent = []
        with patch.object(uart, "read_available", return_value=self.REQUEST_QR), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()
        self.assertEqual(sent, [uart.build_qr_packet("615+123+156+312")])
        self.assertEqual(scanner.polls, 3)

    def test_camera_text_replies_before_window_deadline(self):
        scanner = CountingScanner([])
        worker = self.make_worker(FakeController("HELLO"), scanner)
        sent = []
        with patch.object(uart, "read_available", return_value=self.REQUEST_QR), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(scanner.polls, 1)

    def test_requests_queued_during_reply_do_not_open_a_second_window(self):
        reads = iter([self.REQUEST_QR, b"", b""])
        worker = self.make_worker(FakeController("HELLO"), FakeScanner())
        sent = []
        with patch.object(uart, "read_available", side_effect=lambda: next(reads)), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()
            worker.step()
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])


if __name__ == "__main__":
    unittest.main()
