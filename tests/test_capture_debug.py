"""Hardware-free tests for the serial-triggered debug capture. Run: python -m unittest discover -s tests -v."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture_debug
import runtime_config
import serial_responder
import stm32_serial

RING = runtime_config.STATE_RING
QR = runtime_config.STATE_QR
COLOR = runtime_config.STATE_COLOR
COLOR_YOLO = runtime_config.STATE_COLOR_YOLO
BLACK = runtime_config.STATE_BLACK_CYLINDER


class FakeSession:
    def __init__(self, value=100):
        self.value = value
        self.times = []

    def get_frame(self):
        self.times.append(time.monotonic())
        if self.value is None:
            return -1, None, 0
        return len(self.times), np.full((240, 320, 3), self.value, dtype=np.uint8), 0


class FakePipeline:
    def __init__(self, tag, overlay=True):
        self.tag = tag
        self.overlay = overlay

    def _jpeg(self):
        return (b"\xff\xd8" + self.tag.encode()) if self.overlay else None

    def contour_jpeg(self):
        return self._jpeg()

    def yolo_jpeg(self):
        return self._jpeg()

    def display_jpeg(self):
        return self._jpeg()

    def main_jpeg(self):
        return self._jpeg()


class FakeController:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def get_pipeline(self):
        return self.pipeline


class CaptureDebugTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = self._tmp.name
        self.sessions = {"ring": FakeSession(100), "qr": FakeSession(200)}
        self.controller = FakeController(FakePipeline("ring"))
        self.patches = [
            patch.object(runtime_config, "CAPTURE_DEBUG_ENABLED", True),
            patch.object(runtime_config, "CAPTURE_DEBUG_COUNT", 3),
            patch.object(runtime_config, "CAPTURE_DEBUG_INTERVAL_S", 0.05),
            patch.object(runtime_config, "CAPTURE_DEBUG_CAMERAS", ("ring", "qr")),
            patch.object(capture_debug, "shared_camera",
                         side_effect=lambda device, name, purpose, settings: self.sessions[device]),
            patch.object(capture_debug, "CAMERAS", {
                "ring": ("ring", "ring_camera", "圆环", {}),
                "qr": ("qr", "qr_camera", "二维码", {}),
            }),
        ]
        for item in self.patches:
            item.start()
        self.debugger = capture_debug.CaptureDebugger(self.controller)

    def tearDown(self):
        self.debugger.stop()
        self._wait_idle()
        for item in self.patches:
            item.stop()
        self._tmp.cleanup()

    def _wait_idle(self, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not any(t.name == "capture-debug" for t in threading.enumerate()):
                return
            time.sleep(0.01)

    def _run_and_wait(self, task):
        self.debugger.start(task, self.out)
        self._wait_idle()

    def _categories(self):
        return sorted(os.listdir(self.out))

    def _names(self, category, kind, subdir=None):
        path = os.path.join(self.out, category, kind)
        if subdir is not None:
            path = os.path.join(path, subdir)
        return sorted(os.listdir(path))

    def _read(self, category, kind, name, subdir=None):
        path = os.path.join(self.out, category, kind)
        if subdir is not None:
            path = os.path.join(path, subdir)
        with open(os.path.join(path, name), "rb") as handle:
            return handle.read()

    def test_disabled_writes_nothing(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_ENABLED", False):
            self._run_and_wait(RING)
        self.assertEqual(self._categories(), [])
        self.assertEqual(self.sessions["ring"].times, [])

    def test_ring_request_goes_to_yuan_raw_and_result(self):
        self._run_and_wait(RING)
        self.assertEqual(self._categories(), ["圆环"])
        raw = self._names("圆环", "raw")
        self.assertEqual(len(raw), 3)
        self.assertEqual(raw, self._names("圆环", "result", "圆环"))
        self.assertEqual(raw, self._names("圆环", "result", "数字模型"))
        self.assertTrue(all("_0x01_" in name for name in raw), raw)
        self.assertEqual(self._read("圆环", "result", raw[0], "圆环"), b"\xff\xd8ring")
        self.assertEqual(self._read("圆环", "result", raw[0], "数字模型"), b"\xff\xd8ring")
        self.assertEqual(self._read("圆环", "raw", raw[0])[:2], b"\xff\xd8")

    def test_names_in_raw_and_result_match_exactly(self):
        self._run_and_wait(RING)
        self._run_and_wait(RING)
        self.assertEqual(self._names("圆环", "raw"), self._names("圆环", "result", "圆环"))
        self.assertEqual(self._names("圆环", "raw"), self._names("圆环", "result", "数字模型"))
        self.assertEqual(len(self._names("圆环", "raw")), 6)

    def test_qr_request_goes_to_erweima_with_display_overlay(self):
        self.controller.pipeline = FakePipeline("qr")
        self._run_and_wait(QR)
        self.assertEqual(self._categories(), ["二维码"])
        self.assertEqual(self.sessions["ring"].times, [])
        name = self._names("二维码", "result")[1]
        self.assertTrue(name.endswith("_0x02_02.jpg"), name)
        self.assertEqual(self._read("二维码", "result", name), b"\xff\xd8qr")

    def test_color_requests_go_to_wuliao(self):
        self.controller.pipeline = FakePipeline("color")
        self._run_and_wait(COLOR)
        self.assertEqual(self._categories(), ["物料"])
        self.assertTrue(all("_0x03_" in n for n in self._names("物料", "raw")))

    def test_color_yolo_goes_to_wuliao(self):
        self.controller.pipeline = FakePipeline("yolo")
        self._run_and_wait(COLOR_YOLO)
        self.assertEqual(self._categories(), ["物料"])
        self.assertTrue(all("_0x04_" in n for n in self._names("物料", "raw")))

    def test_black_cylinder_goes_to_wuliao_on_qr_camera(self):
        self.controller.pipeline = FakePipeline("black")
        self._run_and_wait(BLACK)
        self.assertEqual(self._categories(), ["物料"])
        self.assertTrue(all("_0x06_" in n for n in self._names("物料", "raw")))

    def test_yuan_and_wuliao_stay_apart_in_one_run(self):
        self._run_and_wait(RING)
        self.controller.pipeline = FakePipeline("color")
        self._run_and_wait(COLOR)
        self.assertEqual(self._categories(), ["圆环", "物料"])
        self.assertEqual(len(self._names("圆环", "raw")), 3)
        self.assertEqual(len(self._names("物料", "raw")), 3)

    def test_unselected_camera_pipeline_skips_capture(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_CAMERAS", ("ring",)):
            self._run_and_wait(QR)
            self._run_and_wait(BLACK)
        self.assertEqual(self._categories(), [])
        self.assertEqual(self.sessions["qr"].times, [])

    def test_no_pipeline_skips_capture(self):
        self.controller.pipeline = None
        self._run_and_wait(RING)
        self.assertEqual(self._categories(), [])

    def test_result_missing_writes_raw_only(self):
        self.controller.pipeline = FakePipeline("ring", overlay=False)
        with self.assertLogs("capture_debug", level="WARNING"):
            self._run_and_wait(RING)
        self.assertEqual(len(self._names("圆环", "raw")), 3)
        self.assertEqual(self._names("圆环", "result", "圆环"), [])
        self.assertEqual(self._names("圆环", "result", "数字模型"), [])

    def test_missing_frame_skips_pair(self):
        self.sessions["ring"].value = None
        with self.assertLogs("capture_debug", level="WARNING"):
            self._run_and_wait(RING)
        self.assertEqual(self._names("圆环", "raw"), [])
        self.assertEqual(self._names("圆环", "result", "圆环"), [])
        self.assertEqual(self._names("圆环", "result", "数字模型"), [])

    def test_pipeline_switch_stops_burst(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_COUNT", 50):
            self.debugger.start(RING, self.out)
            deadline = time.monotonic() + 3.0
            while len(self.sessions["ring"].times) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.controller.pipeline = FakePipeline("other")
            self._wait_idle()
        self.assertLess(len(self._names("圆环", "raw")), 50)

    def test_interval_follows_configured_seconds(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_COUNT", 4):
            self._run_and_wait(RING)
        times = self.sessions["ring"].times
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertEqual(len(gaps), 3)
        for gap in gaps:
            self.assertGreaterEqual(gap, 0.04)
            self.assertLess(gap, 0.25)

    def test_new_request_cancels_previous_burst(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_COUNT", 50):
            self.debugger.start(RING, self.out)
            first = self.debugger._cancel
            self.debugger.start(COLOR, self.out)
            self.assertTrue(first.is_set())
            self.assertIsNot(self.debugger._cancel, first)

    def test_stop_cancels_running_burst(self):
        with patch.object(runtime_config, "CAPTURE_DEBUG_COUNT", 50):
            self.debugger.start(RING, self.out)
            running = self.debugger._cancel
            self.debugger.stop()
            self.assertTrue(running.is_set())
            self.assertIsNone(self.debugger._cancel)


class FakeRunLogger:
    def __init__(self, capture_dir):
        self.capture_dir = capture_dir
        self.events = []

    def feed(self, data):
        return data

    def tick(self):
        pass

    def event(self, message):
        self.events.append(message)

    def current_capture_dir(self):
        return self.capture_dir

    def stop(self):
        pass


class FakeCapture:
    def __init__(self, wanted=True):
        self.wanted = wanted
        self.calls = []

    def wants(self, task):
        return self.wanted

    def start(self, task, capture_dir):
        self.calls.append((task, capture_dir))


class SerialCaptureHookTests(unittest.TestCase):
    def make_worker(self, capture, logger):
        worker = serial_responder.SerialWorker(controller=None, logger=logger, capture=capture)
        worker.answered = []
        worker._answer = lambda task: worker.answered.append(task)
        return worker

    def test_capture_starts_after_reply_in_current_run_dir(self):
        capture = FakeCapture()
        logger = FakeRunLogger("/x/captures/run0007_20261103-100000")
        worker = self.make_worker(capture, logger)
        with patch.object(stm32_serial, "read_available", return_value=b"\x01"):
            worker.step()
        self.assertEqual(worker.answered, [0x01])
        self.assertEqual(capture.calls, [(0x01, "/x/captures/run0007_20261103-100000")])
        self.assertTrue(any("抓拍启动 0x01" in event for event in logger.events))

    def test_no_run_dir_warns_and_skips(self):
        capture = FakeCapture()
        worker = self.make_worker(capture, FakeRunLogger(None))
        with self.assertLogs("serial_worker", level="WARNING"):
            worker._capture_after_reply(0x01)
        self.assertEqual(capture.calls, [])

    def test_unwanted_request_neither_warns_nor_starts(self):
        capture = FakeCapture(wanted=False)
        worker = self.make_worker(capture, FakeRunLogger(None))
        worker._capture_after_reply(0x01)
        self.assertEqual(capture.calls, [])

    def test_plan_request_does_not_capture(self):
        capture = FakeCapture()
        worker = self.make_worker(capture, FakeRunLogger("/x/captures/run0007"))
        worker._capture_after_reply(stm32_serial.PLAN_REQUEST_TASK)
        self.assertEqual(capture.calls, [])

    def test_worker_without_capture_still_answers(self):
        worker = serial_responder.SerialWorker(controller=None, logger=FakeRunLogger(None))
        answered = []
        worker._answer = lambda task: answered.append(task)
        with patch.object(stm32_serial, "read_available", return_value=b"\x02"):
            worker.step()
        self.assertEqual(answered, [0x02])


if __name__ == "__main__":
    unittest.main()
