"""Hardware-free tests: white-screen order parsing and the blue / light-blue reply remap."""
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runtime_config as cfg
import scan_order
import serial_responder
import stm32_serial as uart

BLUE = cfg.COLOR_TASK_IDS[cfg.COLOR_NAMES.index("BLUE")]
LIGHT_BLUE = cfg.COLOR_TASK_IDS[cfg.COLOR_NAMES.index("LIGHT BLUE")]
RED = cfg.COLOR_TASK_IDS[cfg.COLOR_NAMES.index("RED")]

# 订单 "315+123+425+312" 只含蓝色(3)，"624+123+156+312" 只含浅蓝色(6)。
ONLY_BLUE = "315+123+425+312"
ONLY_LIGHT_BLUE = "624+123+156+312"


class ParseOrderTests(unittest.TestCase):
    def test_valid_order_returns_six_items_in_order(self):
        self.assertEqual(scan_order.parse_order("615+123+156+312"), (6, 1, 5, 1, 5, 6))

    def test_wrong_length_is_rejected(self):
        self.assertIsNone(scan_order.parse_order("615+123+156+31"))
        self.assertIsNone(scan_order.parse_order("615+123+156+3123"))

    def test_wrong_separator_is_rejected(self):
        self.assertIsNone(scan_order.parse_order("615-123+156+312"))
        self.assertIsNone(scan_order.parse_order("615+123+156+31+"))

    def test_item_out_of_range_is_rejected(self):
        self.assertIsNone(scan_order.parse_order("016+123+156+312"))
        self.assertIsNone(scan_order.parse_order("617+123+156+312"))

    def test_ring_must_be_one_two_three_once_each(self):
        self.assertIsNone(scan_order.parse_order("615+113+156+312"))
        self.assertIsNone(scan_order.parse_order("615+123+156+314"))

    def test_duplicate_item_in_one_round_is_rejected(self):
        self.assertIsNone(scan_order.parse_order("611+123+156+312"))
        self.assertIsNone(scan_order.parse_order("615+123+566+312"))

    def test_same_item_in_both_rounds_is_allowed(self):
        self.assertEqual(scan_order.parse_order("615+123+615+123"), (6, 1, 5, 6, 1, 5))

    def test_non_ascii_text_is_rejected(self):
        self.assertIsNone(scan_order.parse_order("615+123+156+3一2"))

    def test_empty_text_is_rejected(self):
        self.assertIsNone(scan_order.parse_order(""))
        self.assertIsNone(scan_order.parse_order("0"))


class BlueRemapTargetTests(unittest.TestCase):
    def test_only_blue_maps_to_blue(self):
        self.assertEqual(scan_order.blue_remap_target((BLUE, RED, 2, 4, 5, 1)), BLUE)

    def test_only_light_blue_maps_to_light_blue(self):
        self.assertEqual(scan_order.blue_remap_target((LIGHT_BLUE, RED, 2, 4, 5, 1)), LIGHT_BLUE)

    def test_both_present_is_not_mapped(self):
        self.assertIsNone(scan_order.blue_remap_target((BLUE, LIGHT_BLUE, RED, 2, 3, 1)))

    def test_neither_present_is_not_mapped(self):
        self.assertIsNone(scan_order.blue_remap_target((RED, 1, 2, 4, 5, 1)))


class RemapTargetsTests(unittest.TestCase):
    def test_blue_and_light_blue_take_the_order_id_and_keep_coordinates(self):
        targets = [(BLUE, 1, 2), (LIGHT_BLUE, 3, -4), (RED, 5, 6)]
        self.assertEqual(
            scan_order.remap_targets(targets, BLUE),
            [(BLUE, 1, 2), (BLUE, 3, -4), (RED, 5, 6)],
        )

    def test_none_returns_targets_unchanged(self):
        targets = [(LIGHT_BLUE, 1, 2)]
        self.assertIs(scan_order.remap_targets(targets, None), targets)


class FakeLogger:
    def __init__(self):
        self.events = []

    def feed(self, data):
        return data

    def tick(self):
        pass

    def event(self, text):
        self.events.append(text)

    def stop(self):
        pass

    def current_capture_dir(self):
        return None


class FakeScanner:
    """Each queued batch is returned by one poll() call. The batches arrive inside the scan window,
    so flush() (which only drops bytes received before the request) leaves them alone."""

    def __init__(self, batches=()):
        self.batches = [list(batch) for batch in batches]

    def flush(self):
        pass

    def poll(self):
        return self.batches.pop(0) if self.batches else []


class FakeColorPipeline:
    def __init__(self, targets):
        self.targets = targets
        self.seq = 0

    def serial_result(self):
        self.seq += 1
        return {"seq": self.seq, "targets": self.targets, "text": "", "captured_at_ns": 0}


class FakeController:
    """Every pipeline state reports the same targets; enough for the reply path."""

    def __init__(self, targets):
        self.targets = targets
        self.state = None
        self.pipeline = None

    def set_state(self, state):
        if self.pipeline is None or self.state != state:
            self.pipeline = FakeColorPipeline(self.targets)
            self.state = state

    def get_state(self):
        return self.state

    def get_pipeline(self):
        return self.pipeline

    def stop(self):
        self.pipeline = None


class ScanRemapReplyTests(unittest.TestCase):
    def setUp(self):
        window = patch.object(cfg, "SCANNER_WINDOW_S", 0.0)
        window.start()
        self.addCleanup(window.stop)
        camera = patch.object(serial_responder, "device_has_frame", return_value=True)
        camera.start()
        self.addCleanup(camera.stop)

    def make_worker(self, targets, scanner_batches=()):
        self.logger = FakeLogger()
        worker = serial_responder.SerialWorker(
            FakeController(targets),
            mode=serial_responder.REQUEST,
            scanner=FakeScanner(scanner_batches),
            logger=self.logger,
        )
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        return worker

    def send(self, worker, task_byte, sent):
        with patch.object(uart, "read_available", return_value=bytes([task_byte])), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()

    @staticmethod
    def first_target(packet):
        return struct.unpack_from("<Bhh", packet, 4)

    def test_only_blue_order_remaps_light_blue_color_reply(self):
        worker = self.make_worker([(LIGHT_BLUE, 10, -20)], scanner_batches=[[ONLY_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[1]), (BLUE, 10, -20))
        self.assertEqual(sent[1][:4], bytes([0xAA, 0x55, cfg.STATE_COLOR, 1]))

    def test_only_light_blue_order_remaps_blue_color_yolo_reply(self):
        worker = self.make_worker([(BLUE, -1, 2)], scanner_batches=[[ONLY_LIGHT_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_COLOR_YOLO, sent)
        self.assertEqual(self.first_target(sent[1]), (LIGHT_BLUE, -1, 2))

    def test_ring_reply_is_never_remapped(self):
        worker = self.make_worker([(BLUE, 1, 1)], scanner_batches=[[ONLY_LIGHT_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_RING, sent)
        self.assertEqual(self.first_target(sent[1]), (BLUE, 1, 1))

    def test_debug_request_mode_does_not_remap(self):
        worker = self.make_worker([(BLUE, 1, 1)], scanner_batches=[[ONLY_LIGHT_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        worker.set_mode(serial_responder.REQUEST, scan_display=False)
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[1]), (BLUE, 1, 1))

    def test_failed_scan_keeps_previous_mapping(self):
        worker = self.make_worker([(BLUE, 1, 1)], scanner_batches=[[ONLY_LIGHT_BLUE], ["garbage"]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[2]), (LIGHT_BLUE, 1, 1))

    def test_order_with_both_colours_clears_mapping(self):
        worker = self.make_worker([(BLUE, 1, 1)], scanner_batches=[
            [ONLY_LIGHT_BLUE],
            ["635+123+156+312"],
        ])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_QR, sent)
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[2]), (BLUE, 1, 1))

    def test_clear_scan_text_drops_mapping(self):
        worker = self.make_worker([(BLUE, 1, 1)], scanner_batches=[[ONLY_LIGHT_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        worker.clear_scan_text()
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[1]), (BLUE, 1, 1))

    def test_continuous_publish_is_not_remapped(self):
        worker = self.make_worker([(LIGHT_BLUE, 1, 1)], scanner_batches=[[ONLY_BLUE]])
        sent = []
        self.send(worker, cfg.STATE_QR, sent)
        worker.set_mode(serial_responder.CONTINUOUS)
        worker.controller.set_state(cfg.STATE_COLOR)
        self.send(worker, cfg.STATE_COLOR, sent)
        self.assertEqual(self.first_target(sent[-1]), (LIGHT_BLUE, 1, 1))


if __name__ == "__main__":
    unittest.main()
