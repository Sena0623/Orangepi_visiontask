"""Hardware-free tests for MCU telemetry: line extraction, run segmentation, counter, latest link, retention."""
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_logger

STATE = b"@S,1000,1,3,2,-1500,1500,9000,0,0\r\n"
START = b"@L,1100,2,1,RUN,START,1100\r\n"
EVENT = b"@L,1200,3,2,ARM,timeout\r\n"


def _can_symlink():
    """Windows 未授予符号链接权限时跳过 latest 相关用例；香橙派（Linux）上始终执行。"""
    probe = tempfile.mkdtemp(prefix="symlink_probe_")
    try:
        os.symlink(probe, os.path.join(probe, "link"))
        return True
    except OSError:
        return False
    finally:
        shutil.rmtree(probe, ignore_errors=True)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class LineExtractorTests(unittest.TestCase):
    def test_query_bytes_pass_through_and_telemetry_is_removed(self):
        extractor = run_logger.LineExtractor()
        passthrough, lines = extractor.feed(b"\x01" + STATE + b"\x02")
        self.assertEqual(passthrough, b"\x01\x02")
        self.assertEqual(lines, ["@S,1000,1,3,2,-1500,1500,9000,0,0"])

    def test_fragmented_line_is_held_until_newline(self):
        extractor = run_logger.LineExtractor()
        self.assertEqual(extractor.feed(b"@L,1,2,1,RU"), (b"", []))
        self.assertEqual(extractor.feed(b"N,START,1\r"), (b"", []))
        passthrough, lines = extractor.feed(b"\n")
        self.assertEqual(passthrough, b"")
        self.assertEqual(lines, ["@L,1,2,1,RUN,START,1"])

    def test_telemetry_line_right_after_query_byte_is_still_extracted(self):
        extractor = run_logger.LineExtractor()
        passthrough, lines = extractor.feed(STATE + b"\x02" + STATE)
        self.assertEqual(passthrough, b"\x02")
        self.assertEqual(len(lines), 2)

    def test_at_sign_not_at_line_start_is_not_telemetry(self):
        extractor = run_logger.LineExtractor()
        passthrough, lines = extractor.feed(b"x@S,1,2\n")
        self.assertEqual(passthrough, b"x@S,1,2\n")
        self.assertEqual(lines, [])

    def test_other_at_lines_are_passed_back_to_request_parser(self):
        extractor = run_logger.LineExtractor()
        passthrough, lines = extractor.feed(b"@HELLO\n\x03")
        self.assertEqual(passthrough, b"@HELLO\n\x03")
        self.assertEqual(lines, [])

    def test_overlong_line_is_dropped_and_stream_resyncs(self):
        extractor = run_logger.LineExtractor()
        junk = b"@S," + b"9" * (run_logger.LINE_MAX_BYTES + 10) + b"\n"
        passthrough, lines = extractor.feed(junk + STATE + b"\x04")
        self.assertEqual(passthrough, b"\x04")
        self.assertEqual(lines, ["@S,1000,1,3,2,-1500,1500,9000,0,0"])


class RunLoggerTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="run_logger_test_")
        self.clock = FakeClock()
        self.logger = run_logger.RunLogger(
            root=self.root, silence_timeout_s=5.0, keep=3,
            clock=self.clock, wall=lambda: datetime(2026, 10, 31, 12, 0, 0, 123000),
        )

    def tearDown(self):
        self.logger.stop()
        shutil.rmtree(self.root, ignore_errors=True)

    def runs(self):
        return sorted(os.listdir(os.path.join(self.root, "runs")))

    def read(self, *parts):
        self.logger.flush()
        with open(os.path.join(self.root, *parts), encoding="utf-8") as fh:
            return fh.read()

    def test_first_telemetry_opens_unarmed_run_and_run_start_arms_it(self):
        self.logger.feed(STATE)
        self.assertEqual(self.runs(), ["run0001_20261031-120000"])
        self.logger.feed(START)
        self.assertEqual(self.runs(), ["run0001_20261031-120000"])
        self.logger.flush()
        run_json = json.loads(self.read("runs", self.runs()[0], "run.json"))
        self.assertTrue(run_json["armed"])
        self.assertEqual(run_json["armed_at"], "2026-10-31 12:00:00.123")

    def test_state_and_event_lines_get_pi_timestamp_and_go_to_separate_files(self):
        self.logger.feed(STATE + EVENT)
        run_dir = "runs/" + self.runs()[0]
        self.assertEqual(
            self.read(run_dir, "state.log"),
            "2026-10-31 12:00:00.123 | @S,1000,1,3,2,-1500,1500,9000,0,0\n",
        )
        self.assertEqual(
            self.read(run_dir, "mcu.log"),
            "2026-10-31 12:00:00.123 | @L,1200,3,2,ARM,timeout\n",
        )

    def test_second_run_start_opens_new_run(self):
        self.logger.feed(START + STATE)
        self.logger.feed(START + STATE)
        self.assertEqual(self.runs(), ["run0001_20261031-120000", "run0002_20261031-120000"])
        self.logger.flush()
        first = json.loads(self.read("runs", self.runs()[0], "run.json"))
        self.assertEqual(first["end_reason"], "next_start")
        self.assertIsNotNone(first["ended"])

    def test_silence_closes_run_and_next_telemetry_opens_next_number(self):
        self.logger.feed(START)
        self.clock.now = 4.9
        self.logger.tick()
        self.assertEqual(len(self.runs()), 1)
        self.clock.now = 5.0
        self.logger.tick()
        self.logger.flush()
        closed = json.loads(self.read("runs", self.runs()[0], "run.json"))
        self.assertEqual(closed["end_reason"], "silence")
        self.logger.feed(STATE)
        self.assertEqual(self.runs()[-1], "run0002_20261031-120000")

    @unittest.skipUnless(_can_symlink(), "当前系统不允许创建符号链接")
    def test_latest_link_points_to_newest_run(self):
        self.logger.feed(START)
        self.clock.now = 10.0
        self.logger.tick()
        self.logger.feed(START)
        self.logger.flush()
        target = os.readlink(os.path.join(self.root, "latest"))
        self.assertEqual(target, os.path.join("runs", "run0002_20261031-120000"))
        self.assertTrue(os.path.isfile(os.path.join(self.root, "latest", "run.json")))

    def test_event_without_run_goes_to_root_vision_log(self):
        self.logger.event("收到查询 01")
        self.assertIn("收到查询 01", self.read("vision.log"))

    def test_event_is_recorded_in_current_run(self):
        self.logger.feed(START)
        self.logger.event("回包 0x01 3 个目标")
        run_dir = "runs/" + self.runs()[0]
        self.assertIn("回包 0x01 3 个目标", self.read(run_dir, "vision.log"))

    def test_retention_keeps_newest_directories(self):
        for _ in range(5):
            self.logger.feed(START)
        self.logger.flush()
        self.assertEqual(
            self.runs(),
            ["run0003_20261031-120000", "run0004_20261031-120000", "run0005_20261031-120000"],
        )

    def test_current_capture_dir_is_the_run_folder_name(self):
        self.assertIsNone(self.logger.current_capture_dir())
        self.logger.feed(START)
        self.logger.flush()
        self.assertEqual(self.logger.current_capture_dir(),
                         os.path.join(self.root, "captures", self.runs()[0]))

    def test_current_capture_dir_is_none_after_silence(self):
        self.logger.feed(START)
        self.clock.now = 5.0
        self.logger.tick()
        self.assertIsNone(self.logger.current_capture_dir())

    def test_capture_dirs_are_pruned_with_runs(self):
        captures = os.path.join(self.root, "captures")
        for number in range(11, 16):
            os.makedirs(os.path.join(captures, "run%04d_20261031-120000" % number))
        self.logger.feed(START)
        self.logger.flush()
        self.assertEqual(
            sorted(os.listdir(captures)),
            ["run0013_20261031-120000", "run0014_20261031-120000", "run0015_20261031-120000"],
        )

    def test_counter_survives_restart_and_missing_counter_file(self):
        self.logger.feed(START)
        self.logger.stop()
        other = run_logger.RunLogger(root=self.root, silence_timeout_s=5.0, keep=3,
                                     clock=self.clock, wall=lambda: datetime(2026, 10, 31, 13, 0, 0))
        other.feed(START)
        other.stop()
        self.assertEqual(self.runs()[-1], "run0002_20261031-130000")
        os.remove(os.path.join(self.root, "run_counter"))
        third = run_logger.RunLogger(root=self.root, silence_timeout_s=5.0, keep=3,
                                     clock=self.clock, wall=lambda: datetime(2026, 10, 31, 14, 0, 0))
        third.feed(START)
        third.stop()
        self.assertEqual(self.runs()[-1], "run0003_20261031-140000")


class SerialWorkerTelemetryTests(unittest.TestCase):
    """遥测截出与请求应答共用一条串口：遥测行不能吃掉查询，查询也不能打断遥测行。"""

    def test_telemetry_is_logged_and_query_still_answered(self):
        try:
            from unittest.mock import MagicMock, patch
            import serial_responder
            import stm32_serial
        except ImportError as exc:
            self.skipTest("串口模块依赖未安装：%s" % exc)
        root = tempfile.mkdtemp(prefix="run_logger_worker_")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        logger = run_logger.RunLogger(root=root, silence_timeout_s=5.0, keep=3)
        self.addCleanup(logger.stop)
        controller = MagicMock()
        controller.get_pipeline.return_value = None
        worker = serial_responder.SerialWorker(controller, logger=logger)
        chunks = [START[:10], START[10:] + STATE + b"\x01", b"\x02", EVENT]
        with patch.object(stm32_serial, "read_available", side_effect=chunks), \
                patch.object(stm32_serial, "send_packet") as send:
            for _ in chunks:
                worker.step()
        logger.flush()
        self.assertEqual(send.call_count, 2)
        self.assertEqual(send.call_args_list[0].args[0][:3], b"\xAA\x55\x01")
        run_dir = os.path.join(root, "latest")
        self.assertIn("@S,1000", open(os.path.join(run_dir, "state.log"), encoding="utf-8").read())
        vision = open(os.path.join(run_dir, "vision.log"), encoding="utf-8").read()
        self.assertIn("收到查询 01", vision)
        self.assertIn("回包 0x01 无结果", vision)
        self.assertIn("收到查询 02", vision)


if __name__ == "__main__":
    unittest.main()
