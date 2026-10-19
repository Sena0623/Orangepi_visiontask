"""Hardware-free tests for manual planning: grid coordinates, 0x05 frame and response parsing."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import route_grid
import runtime_config as cfg
import stm32_serial as uart


class FakePort:
    def __init__(self, incoming=b""):
        self.is_open = True
        self.written = bytearray()
        self.incoming = bytearray(incoming)

    def write(self, data):
        self.written.extend(data)
        return len(data)

    def flush(self):
        pass

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, size=1):
        chunk = bytes(self.incoming[:size])
        del self.incoming[:size]
        return chunk

    def close(self):
        self.is_open = False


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


class ManualPlanEncodingTests(unittest.TestCase):
    def setUp(self):
        uart._serial = None
        uart._rx_buffer.clear()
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


class ResponseParsingTests(unittest.TestCase):
    def setUp(self):
        uart._serial = None
        uart._rx_buffer.clear()

    def tearDown(self):
        uart._serial = None
        uart._rx_buffer.clear()

    def test_complete_response_is_dispatched_to_its_task_handler(self):
        uart._serial = FakePort(b"\xaa\x55\x05\x00")
        self.assertEqual(uart.poll_responses(), [{"task": 0x05, "status": 0}])

    def test_fragmented_response_waits_for_the_rest(self):
        port = FakePort(b"\xaa\x55\x05")
        uart._serial = port
        self.assertEqual(uart.poll_responses(), [])
        port.incoming.extend(b"\x01")
        self.assertEqual(uart.poll_responses(), [{"task": 0x05, "status": 1}])

    def test_unknown_task_is_skipped_and_next_frame_kept(self):
        uart._serial = FakePort(b"\xaa\x55\x09\x00" + b"\xaa\x55\x05\x02")
        self.assertEqual(uart.poll_responses(), [{"task": 0x05, "status": 2}])

    def test_leading_header_byte_is_kept_across_polls(self):
        port = FakePort(b"\x00\xaa")
        uart._serial = port
        self.assertEqual(uart.poll_responses(), [])
        port.incoming.extend(b"\x55\x05\x00")
        self.assertEqual(uart.poll_responses(), [{"task": 0x05, "status": 0}])

    def test_poll_never_opens_the_port(self):
        with patch.object(uart, "_get_serial") as open_port:
            self.assertEqual(uart.poll_responses(), [])
            open_port.assert_not_called()


class VisionFrameRegressionTests(unittest.TestCase):
    def setUp(self):
        uart._serial = None
        uart._rx_buffer.clear()

    def test_vision_packet_layout_is_unchanged(self):
        port = FakePort()
        with patch.object(uart, "_get_serial", return_value=port), patch.object(
            uart.time, "monotonic_ns", return_value=1_050_000_000
        ):
            packet = uart.uart(1, 10, -20, task_id=2, captured_at_ns=1_000_000_000)
        self.assertEqual(packet.hex(), "aa550201" "0a00" "ec" "ff" "3200")


if __name__ == "__main__":
    unittest.main()
