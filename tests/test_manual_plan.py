"""Hardware-free tests for manual planning: grid coordinates, 0x05 send frame, state-driven sending."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import route_grid
import runtime_config as cfg
import stm32_serial as uart
import state_machine


class FakePort:
    def __init__(self):
        self.is_open = True
        self.written = bytearray()

    def write(self, data):
        self.written.extend(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.is_open = False


class FakePipeline:
    state_name = "fake"

    def __init__(self):
        self.stopped = 0

    def stop(self):
        self.stopped += 1


class RouteGridTests(unittest.TestCase):
    def test_grid_has_21_nodes_and_16_selectable_for_zone2(self):
        self.assertEqual(len(route_grid.node_ids()), 21)
        selectable = route_grid.selectable_node_ids(2)
        self.assertEqual(len(selectable), 16)
        self.assertNotIn("C5-R1", selectable)
        self.assertNotIn("C3-R1", selectable)
        self.assertIn("C3-R3", selectable)

    def test_half_millimetre_rounds_up_not_to_even(self):
        self.assertEqual(route_grid.to_wire_mm(275.0), 275)
        self.assertEqual(route_grid.to_wire_mm(737.5), 738)
        self.assertEqual(route_grid.to_wire_mm(1662.5), 1663)
        self.assertEqual(route_grid.to_wire_mm(2125.0), 2125)

    def test_nearest_node_only_responds_within_half_road_width(self):
        self.assertEqual(route_grid.nearest_node_id(737.5, 275.0), "C2-R1")
        self.assertIsNone(route_grid.nearest_node_id(1000.0, 1000.0))

    def test_wire_obstacles_are_integer_pairs(self):
        self.assertEqual(route_grid.wire_obstacles(["C2-R1"]), [(738, 275)])


class ManualPlanFrameTests(unittest.TestCase):
    def setUp(self):
        uart._serial = None
        self.port = FakePort()
        patcher = patch.object(uart, "_get_serial", return_value=self.port)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_zero_obstacles_frame(self):
        uart.send_manual_plan([])
        self.assertEqual(bytes(self.port.written), b"\xaa\x55\x05\x00")

    def test_coordinates_are_little_endian_int16_mm(self):
        uart.send_manual_plan([(738, 275), (-1, 1663)])
        expected = b"\xaa\x55\x05\x02" + b"\xe2\x02\x13\x01" + b"\xff\xff\x7f\x06"
        self.assertEqual(bytes(self.port.written), expected)

    def test_sixteen_grid_obstacles_frame_length(self):
        points = route_grid.wire_obstacles(route_grid.selectable_node_ids(2))
        uart.send_manual_plan(points)
        self.assertEqual(len(self.port.written), 4 + 4 * 16)
        self.assertEqual(self.port.written[2], cfg.TASK_MANUAL_PLAN)
        self.assertEqual(self.port.written[3], 16)

    def test_more_than_limit_is_rejected_before_writing(self):
        with self.assertRaises(ValueError):
            uart.send_manual_plan([(0, 0)] * (cfg.MANUAL_PLAN_MAX_OBSTACLES + 1))
        self.assertEqual(bytes(self.port.written), b"")

    def test_coordinate_outside_int16_is_rejected(self):
        with self.assertRaises(ValueError):
            uart.send_manual_plan([(40000, 0)])
        self.assertEqual(bytes(self.port.written), b"")


class ManualPlanStateTests(unittest.TestCase):
    def setUp(self):
        self.controller = state_machine.StateController()
        self.sent = []
        patcher = patch.object(
            uart, "send_manual_plan", side_effect=lambda points: self.sent.append(list(points)) or b""
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_selecting_manual_plan_state_sends_obstacles_without_pipeline(self):
        self.controller.set_manual_obstacles(["C2-R1", "C3-R3"])
        self.controller.set_state(cfg.STATE_MANUAL_PLAN)
        self.assertEqual(self.sent, [[(738, 275), (1200, 1200)]])
        self.assertIsNone(self.controller.get_pipeline())
        status = self.controller.status()
        self.assertEqual(status["state_code"], cfg.STATE_MANUAL_PLAN)
        self.assertEqual(status["state_name"], "manual_plan")
        self.assertFalse(status["active"])
        self.assertEqual(status["manual_obstacles"], ["C2-R1", "C3-R3"])

    def test_every_selection_of_the_state_sends_again(self):
        self.controller.set_state(cfg.STATE_MANUAL_PLAN)
        self.controller.set_manual_obstacles(["C2-R1"])
        self.controller.set_state(cfg.STATE_MANUAL_PLAN)
        self.assertEqual(self.sent, [[], [(738, 275)]])

    def test_manual_plan_stops_the_active_camera_pipeline(self):
        pipeline = FakePipeline()
        self.controller._pipeline = pipeline
        self.controller._state = cfg.STATE_RING
        self.controller.set_state(cfg.STATE_MANUAL_PLAN)
        self.assertEqual(pipeline.stopped, 1)
        self.assertIsNone(self.controller.get_pipeline())

    def test_setting_obstacles_does_not_send(self):
        self.controller.set_manual_obstacles(["C2-R1"])
        self.assertEqual(self.sent, [])

    def test_protected_duplicate_unknown_and_overlimit_are_rejected(self):
        for bad in (["C5-R1"], ["C3-R5"], ["C2-R1", "C2-R1"], ["C9-R9"], ["C2-R2"]):
            with self.subTest(bad=bad), self.assertRaises(state_machine.StateError):
                self.controller.set_manual_obstacles(bad)
        overlimit = route_grid.selectable_node_ids(2) + ["C1-R1"] * 1
        with self.assertRaises(state_machine.StateError):
            self.controller.set_manual_obstacles(overlimit)
        self.assertEqual(self.controller.get_manual_obstacles(), ())

    def test_send_failure_is_reported_in_status_and_raised(self):
        with patch.object(uart, "send_manual_plan", side_effect=OSError("no port")):
            with self.assertRaises(state_machine.StateError):
                self.controller.set_state(cfg.STATE_MANUAL_PLAN)
        status = self.controller.status()
        self.assertEqual(status["state_code"], cfg.STATE_MANUAL_PLAN)
        self.assertIn("no port", status["error"])


class VisionFrameRegressionTests(unittest.TestCase):
    def setUp(self):
        uart._serial = None

    def test_vision_packet_layout_is_unchanged(self):
        port = FakePort()
        with patch.object(uart, "_get_serial", return_value=port), patch.object(
            uart.time, "monotonic_ns", return_value=1_050_000_000
        ):
            packet = uart.uart(1, 10, -20, task_id=2, captured_at_ns=1_000_000_000)
        self.assertEqual(packet.hex(), "aa550201" "0a00" "ec" "ff" "3200")


if __name__ == "__main__":
    unittest.main()
