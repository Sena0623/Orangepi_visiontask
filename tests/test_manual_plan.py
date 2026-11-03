"""Hardware-free tests for path planning: right-bottom origin frame, locked 10 Hz sending, request filtering."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import route_grid
import runtime_config as cfg
import serial_responder
import state_machine
import stm32_serial as uart


class FakePipeline:
    state_name = "fake"

    def __init__(self):
        self.stopped = 0

    def stop(self):
        self.stopped += 1


class FakeLockedController:
    def __init__(self, locked, obstacles=("C2-R1",), state=cfg.STATE_MANUAL_PLAN):
        self.locked = locked
        self.obstacles = list(obstacles)
        self.state = state

    def status(self):
        return {
            "state_code": self.state,
            "manual_locked": self.locked,
            "manual_obstacles": list(self.obstacles),
        }


class RouteGridTests(unittest.TestCase):
    def test_grid_has_21_nodes_and_15_selectable_with_both_entries_protected(self):
        # 两个启停区接入格都受保护（全局禁行），可设障碍的格点为 21 - 6 = 15。
        self.assertEqual(len(route_grid.node_ids()), 21)
        selectable = route_grid.selectable_node_ids(2)
        self.assertEqual(len(selectable), 15)
        self.assertNotIn("C5-R1", selectable)
        self.assertNotIn("C5-R5", selectable)
        self.assertNotIn("C3-R1", selectable)
        self.assertIn("C3-R3", selectable)

    def test_cell_numbers_follow_row_major_order_without_holes(self):
        self.assertEqual(len(route_grid.CELL_NUMBERS), 21)
        self.assertEqual(sorted(route_grid.CELL_NUMBERS.values()), list(range(1, 22)))
        self.assertEqual(route_grid.cell_number("C1-R1"), 1)
        self.assertEqual(route_grid.cell_number("C5-R1"), 5)
        self.assertEqual(route_grid.cell_number("C1-R2"), 6)
        self.assertEqual(route_grid.cell_number("C5-R2"), 8)
        self.assertEqual(route_grid.cell_number("C1-R3"), 9)
        self.assertEqual(route_grid.cell_number("C3-R3"), 11)
        self.assertEqual(route_grid.cell_number("C1-R4"), 14)
        self.assertEqual(route_grid.cell_number("C5-R4"), 16)
        self.assertEqual(route_grid.cell_number("C1-R5"), 17)
        self.assertEqual(route_grid.cell_number("C5-R5"), 21)

    def test_unknown_cell_is_rejected(self):
        with self.assertRaises(ValueError):
            route_grid.cell_number("C2-R2")
        with self.assertRaises(ValueError):
            route_grid.cell_number("STOP-WORK")

    def test_wire_cells_map_obstacles_to_numbers(self):
        self.assertEqual(route_grid.wire_cells(["C2-R1"]), [2])
        self.assertEqual(route_grid.wire_cells(["C3-R3", "C4-R5", "C1-R1"]), [11, 20, 1])


class StartZoneTapTests(unittest.TestCase):
    """点击启停区接入格选择启停区；点击其它受保护格仍不设障碍。"""

    def test_access_nodes_map_to_their_zone_and_other_nodes_do_not(self):
        self.assertEqual(route_grid.zone_for_node("C5-R5"), 1)
        self.assertEqual(route_grid.zone_for_node("C5-R1"), 2)
        self.assertIsNone(route_grid.zone_for_node("C3-R3"))
        self.assertIsNone(route_grid.zone_for_node("C3-R5"))

    def test_tap_logic_selects_zone_without_setting_obstacle(self):
        # 与 PlanPage._tap 相同的顺序：先看是否为启停区接入格，再看是否受保护。
        controller = state_machine.StateController()
        for node_id, expected_zone in (("C5-R5", 1), ("C5-R1", 2)):
            zone = route_grid.zone_for_node(node_id)
            self.assertEqual(zone, expected_zone)
            controller.set_manual_zone(zone)
            self.assertEqual(controller.get_manual_zone(), expected_zone)
            self.assertEqual(controller.get_manual_obstacles(), ())


class ManualPlanFrameTests(unittest.TestCase):
    """0x05 帧：AA 55 | 05 | zone | count | cell*count | 55 AA。zone 在 count 之前。"""

    def test_zero_obstacles_frame_has_header_zone_count_and_tail(self):
        self.assertEqual(uart.build_manual_plan_packet([], 2), bytes.fromhex("aa5505" "02" "00" "55aa"))

    def test_zone_byte_is_before_count_and_carries_1_or_2(self):
        self.assertEqual(uart.build_manual_plan_packet([], 1), bytes.fromhex("aa5505" "01" "00" "55aa"))
        self.assertEqual(uart.build_manual_plan_packet([], 2), bytes.fromhex("aa5505" "02" "00" "55aa"))

    def test_one_obstacle_is_a_single_cell_byte(self):
        packet = uart.build_manual_plan_packet(route_grid.wire_cells(["C2-R1"]), 2)
        self.assertEqual(packet, bytes.fromhex("aa5505" "02" "01" "02" "55aa"))

    def test_two_obstacles_frame(self):
        packet = uart.build_manual_plan_packet([11, 1], 1)
        self.assertEqual(packet, bytes.fromhex("aa5505" "01" "02" "0b01" "55aa"))

    def test_sixteen_obstacles_frame_length_and_zone_position(self):
        # 16 个不同的格子编号（都是合法编号，与可设障碍集合无关）。
        cells = list(range(1, cfg.MANUAL_PLAN_MAX_OBSTACLES + 1))
        self.assertEqual(len(cells), 16)
        packet = uart.build_manual_plan_packet(cells, 2)
        self.assertEqual(len(packet), 2 + 1 + 1 + 1 + 16 + 2)
        self.assertEqual(packet[2], cfg.STATE_MANUAL_PLAN)
        self.assertEqual(packet[3], 2)          # 启停区
        self.assertEqual(packet[4], 16)         # 障碍数
        self.assertEqual(list(packet[5:21]), cells)
        self.assertEqual(packet[-2:], uart.FRAME_TAIL)

    def test_invalid_zone_is_rejected_before_anything_is_written(self):
        for zone in (0, 3, -1, 99):
            with self.assertRaises(ValueError):
                uart.build_manual_plan_packet([2], zone)

    def test_over_limit_duplicate_and_out_of_range_are_rejected(self):
        with self.assertRaises(ValueError):
            uart.build_manual_plan_packet(list(range(1, cfg.MANUAL_PLAN_MAX_OBSTACLES + 2)), 2)
        with self.assertRaises(ValueError):
            uart.build_manual_plan_packet([2, 2], 2)
        with self.assertRaises(ValueError):
            uart.build_manual_plan_packet([0], 2)
        with self.assertRaises(ValueError):
            uart.build_manual_plan_packet([22], 2)


class StartZoneTests(unittest.TestCase):
    """启停区选择：保存、锁定时不可改、非法值拒绝，并随状态返回。"""

    def test_default_zone_is_2(self):
        controller = state_machine.StateController()
        self.assertEqual(controller.get_manual_zone(), 2)
        self.assertEqual(controller.status()["manual_zone"], 2)

    def test_zone_is_saved_and_reported_in_status(self):
        controller = state_machine.StateController()
        controller.set_manual_zone(1)
        self.assertEqual(controller.get_manual_zone(), 1)
        self.assertEqual(controller.status()["manual_zone"], 1)

    def test_invalid_zone_is_rejected_and_keeps_previous_value(self):
        controller = state_machine.StateController()
        controller.set_manual_zone(1)
        for zone in (0, 3, "1"):
            with self.assertRaises(state_machine.StateError):
                controller.set_manual_zone(zone)
        self.assertEqual(controller.get_manual_zone(), 1)

    def test_zone_cannot_change_while_locked_and_is_kept_by_lock(self):
        controller = state_machine.StateController()
        controller.set_manual_zone(1)
        controller.lock_manual_obstacles()
        with self.assertRaises(state_machine.StateError):
            controller.set_manual_zone(2)
        self.assertEqual(controller.get_manual_zone(), 1)
        controller.unlock_manual_obstacles()
        controller.set_manual_zone(2)
        self.assertEqual(controller.get_manual_zone(), 2)

    def test_both_access_nodes_are_protected_whatever_the_zone(self):
        # 全局禁行：两个接入格都不能设障碍，与选哪个启停区无关。
        for zone in (1, 2):
            protected = route_grid.protected_node_ids(zone)
            self.assertIn("C5-R1", protected)
            self.assertIn("C5-R5", protected)


class RequestFilterTests(unittest.TestCase):
    def test_scan_mode_answers_all_request_tasks(self):
        buffer = bytearray(b"\x01\x03\x02")
        self.assertEqual(
            uart.parse_requests(buffer, uart.SCAN_REQUEST_TASKS),
            [cfg.STATE_RING, cfg.STATE_COLOR, cfg.STATE_QR],
        )

    def test_debug_request_mode_keeps_all_visual_requests(self):
        buffer = bytearray(b"\x01\x04")
        self.assertEqual(uart.parse_requests(buffer), [cfg.STATE_RING, cfg.STATE_COLOR_YOLO])

    def test_unknown_bytes_are_ignored(self):
        buffer = bytearray(b"\x05\xaa\x01\x55")
        self.assertEqual(uart.parse_requests(buffer), [cfg.STATE_RING])
        self.assertEqual(buffer, bytearray())


class FakeScanPipeline:
    """Every poll yields a newly processed result, so the first poll after a request is fresh."""

    def __init__(self, state, text):
        self.state_name = state
        self.text = text
        self.seq = 0
        self.stopped = 0

    def serial_result(self):
        self.seq += 1
        return {"seq": self.seq, "targets": [], "text": self.text, "captured_at_ns": 0}

    def stop(self):
        self.stopped += 1


class FakeScanController:
    def __init__(self, texts=None):
        self.texts = dict(texts or {})
        self.pipeline = None
        self.state = None
        self.started = []

    def set_state(self, state):
        if self.pipeline is not None and self.state == state:
            return
        if self.pipeline is not None:
            self.pipeline.stop()
        self.pipeline = FakeScanPipeline(state, self.texts.get(state, ""))
        self.state = state
        self.started.append(state)

    def get_pipeline(self):
        return self.pipeline

    def stop(self):
        if self.pipeline is not None:
            self.pipeline.stop()
        self.pipeline = None


class ScanRequestWorkerTests(unittest.TestCase):
    """White-screen flow: one reply per request, pipeline kept until another task is requested."""

    REQUEST_QR = b"\x02"
    REQUEST_RING = b"\x01"

    def setUp(self):
        # 白屏 0x02 会等待扫码窗口；这些用例只关心回包次数，窗口设为 0 避免等待。
        patcher = patch.object(cfg, "SCANNER_WINDOW_S", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)
        camera_patch = patch.object(serial_responder, "device_has_frame", return_value=True)
        camera_patch.start()
        self.addCleanup(camera_patch.stop)

    def feed(self, worker, data, sent):
        with patch.object(uart, "read_available", return_value=data), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()

    def test_request_replies_once_and_keeps_pipeline_running(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(controller.started, [cfg.STATE_QR])
        self.assertIsNotNone(controller.get_pipeline())
        self.assertEqual(worker.last_scan_text, "HELLO")

    def test_same_task_again_does_not_restart_pipeline(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(len(sent), 2)
        self.assertEqual(controller.started, [cfg.STATE_QR])

    def test_different_task_stops_previous_pipeline_and_starts_new_one(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        qr_pipeline = controller.get_pipeline()
        self.feed(worker, self.REQUEST_RING, sent)
        self.assertEqual(controller.started, [cfg.STATE_QR, cfg.STATE_RING])
        self.assertEqual(qr_pipeline.stopped, 1)
        self.assertEqual(controller.get_pipeline().state_name, cfg.STATE_RING)

    def test_empty_qr_replies_zero_and_keeps_previous_scan_text(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        controller.pipeline.text = ""
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(sent[-1], uart.build_qr_packet(""))
        self.assertEqual(worker.last_scan_text, "HELLO")

    def test_task_code_is_shown_only_once_then_scan_data_stays(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO", cfg.STATE_RING: "ignored"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_RING, sent)
        self.assertEqual(worker.screen_text, "任务码 0x01")
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(worker.screen_text, "HELLO")
        self.feed(worker, self.REQUEST_RING, sent)
        self.assertEqual(worker.screen_text, "HELLO")

    def test_debug_request_mode_never_stores_scan_text(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(worker.last_scan_text, "")


    def test_only_newest_pending_request_is_answered(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO", cfg.STATE_RING: "ignored"})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        # Three requests arrive before the worker gets to run: only the last one (QR) is answered.
        self.feed(worker, self.REQUEST_RING + self.REQUEST_RING + self.REQUEST_QR, sent)
        self.assertEqual(sent, [uart.build_qr_packet("HELLO")])
        self.assertEqual(controller.started, [cfg.STATE_QR])
        self.assertEqual(worker.last_scan_text, "HELLO")


    def test_data_after_an_empty_request_is_shown_on_screen(self):
        controller = FakeScanController({cfg.STATE_QR: ""})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(worker.screen_text, "任务码 0x02")
        controller.pipeline.text = "615+123+156+312"
        self.feed(worker, self.REQUEST_QR, sent)
        self.assertEqual(sent[-1], uart.build_qr_packet("615+123+156+312"))
        self.assertEqual(worker.screen_text, "615+123+156+312")

    def test_later_requests_do_not_show_task_code_again(self):
        controller = FakeScanController({cfg.STATE_QR: "HELLO", cfg.STATE_RING: ""})
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, self.REQUEST_QR, sent)
        self.feed(worker, self.REQUEST_RING, sent)
        self.assertEqual(worker.screen_text, "HELLO")


class ManualPlanWorkerTests(unittest.TestCase):
    """Drive SerialWorker.step() directly with a fake clock; no thread and no serial port."""

    def run_steps(self, controller, times):
        sent = []
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.MANUAL)
        with patch.object(uart, "read_available", return_value=b""), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ), patch.object(serial_responder.time, "monotonic", side_effect=times):
            for _ in times:
                worker.step()
        return sent

    def test_unlocked_plan_sends_nothing(self):
        self.assertEqual(self.run_steps(FakeLockedController(locked=False), [0.0, 0.1, 0.2]), [])

    def test_locked_plan_sends_every_100_ms(self):
        controller = FakeLockedController(locked=True, obstacles=("C2-R1",))
        sent = self.run_steps(controller, [0.0, 0.05, 0.1, 0.15, 0.2])
        self.assertEqual(sent, [bytes.fromhex("aa5505" "02" "01" "02" "55aa")] * 3)

    def test_unlock_stops_sending(self):
        controller = FakeLockedController(locked=True)
        self.run_steps(controller, [0.0])
        controller.locked = False
        self.assertEqual(self.run_steps(controller, [0.1, 0.2]), [])

    def test_locked_flag_without_plan_state_sends_nothing(self):
        controller = FakeLockedController(locked=True, state=cfg.STATE_RING)
        self.assertEqual(self.run_steps(controller, [0.0, 0.1]), [])

    def test_empty_locked_list_sends_count_zero(self):
        controller = FakeLockedController(locked=True, obstacles=())
        self.assertEqual(self.run_steps(controller, [0.0]), [bytes.fromhex("aa5505" "02" "00" "55aa")])


class PlanRequestTests(unittest.TestCase):
    """0x05 request in REQUEST mode: one reply with the locked list, state unchanged."""

    def setUp(self):
        camera_patch = patch.object(serial_responder, "device_has_frame", return_value=True)
        camera_patch.start()
        self.addCleanup(camera_patch.stop)

    def feed(self, worker, data, sent):
        with patch.object(uart, "read_available", return_value=data), patch.object(
            uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet
        ):
            worker.step()

    def test_locked_obstacles_are_sent_and_state_is_kept(self):
        controller = FakeLockedController(locked=True, obstacles=("C2-R1",), state=cfg.STATE_RING)
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        worker.set_mode(serial_responder.REQUEST, scan_display=True)
        sent = []
        self.feed(worker, b"", sent)
        self.assertEqual(sent, [bytes.fromhex("aa5505" "02" "01" "02" "55aa")])
        self.assertEqual(controller.state, cfg.STATE_RING)

    def test_unlocked_request_sends_nothing(self):
        controller = FakeLockedController(locked=False, state=cfg.STATE_RING)
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.REQUEST)
        sent = []
        self.feed(worker, b"", sent)
        self.assertEqual(sent, [])


class ManualPlanStateTests(unittest.TestCase):
    def setUp(self):
        self.controller = state_machine.StateController()

    def test_selecting_plan_state_creates_no_pipeline_and_sends_nothing(self):
        with patch.object(uart, "send_packet") as send:
            self.controller.set_state(cfg.STATE_MANUAL_PLAN)
            send.assert_not_called()
        self.assertIsNone(self.controller.get_pipeline())
        status = self.controller.status()
        self.assertEqual(status["state_code"], cfg.STATE_MANUAL_PLAN)
        self.assertEqual(status["state_name"], "manual_plan")
        self.assertFalse(status["manual_locked"])

    def test_editing_obstacles_is_only_stored(self):
        self.controller.set_manual_obstacles(["C2-R1", "C3-R3"])
        self.assertEqual(self.controller.get_manual_obstacles(), ("C2-R1", "C3-R3"))

    def test_lock_locks_without_sending_and_rejects_edits(self):
        self.controller.set_manual_obstacles(["C2-R1"])
        with patch.object(uart, "send_packet") as send:
            self.controller.lock_manual_obstacles()
            send.assert_not_called()
        self.assertTrue(self.controller.status()["manual_locked"])
        with self.assertRaises(state_machine.StateError):
            self.controller.set_manual_obstacles(["C2-R1", "C1-R1"])
        self.assertEqual(self.controller.get_manual_obstacles(), ("C2-R1",))

    def test_unlock_allows_edits_again(self):
        self.controller.set_manual_obstacles(["C2-R1"])
        self.controller.lock_manual_obstacles()
        self.controller.unlock_manual_obstacles()
        self.assertFalse(self.controller.status()["manual_locked"])
        self.controller.set_manual_obstacles(["C2-R1", "C1-R1"])
        self.assertEqual(self.controller.get_manual_obstacles(), ("C2-R1", "C1-R1"))

    def test_lock_stops_the_active_camera_pipeline(self):
        pipeline = FakePipeline()
        self.controller._pipeline = pipeline
        self.controller._state = cfg.STATE_RING
        self.controller.lock_manual_obstacles()
        self.assertEqual(pipeline.stopped, 1)
        self.assertIsNone(self.controller.get_pipeline())

    def test_protected_duplicate_unknown_and_overlimit_are_rejected(self):
        for bad in (["C5-R1"], ["C3-R5"], ["C2-R1", "C2-R1"], ["C9-R9"], ["C2-R2"]):
            with self.subTest(bad=bad), self.assertRaises(state_machine.StateError):
                self.controller.set_manual_obstacles(bad)
        overlimit = route_grid.node_ids()[: cfg.MANUAL_PLAN_MAX_OBSTACLES + 1]  # 17 个不同格点，超过上限
        with self.assertRaises(state_machine.StateError):
            self.controller.set_manual_obstacles(overlimit)
        self.assertEqual(self.controller.get_manual_obstacles(), ())


if __name__ == "__main__":
    unittest.main()
