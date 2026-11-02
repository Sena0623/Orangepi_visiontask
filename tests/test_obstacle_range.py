"""Hardware-free tests: bottom-centre -> BEV -> car mm, and the 0x06 serial reply."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import black_cylinder_pipeline as bcp
import runtime_config as cfg
import stm32_serial as uart


def bev_to_image(u, v):
    """Forward calibration matrix (BEV -> original image), used only to build test inputs."""
    p = np.array(cfg.BLACK_BEV_HOMOGRAPHY) @ np.array([u, v, 1.0])
    return p[0] / p[2], p[1] / p[2]


class BottomCentreRangeTests(unittest.TestCase):
    def test_calibration_reference_point_is_minus_13_32_cm(self):
        # 原图 (150.822, 87.276) 逆映射到 BEV (220, 241)，即车体 (-13, 32) cm = (-130, 320) mm。
        self.assertEqual(bcp.bottom_centre_to_car_mm(150.822, 87.276), (-130, 320))

    def test_sample_bottom_centre_scales_five_mm_per_bev_pixel(self):
        # (160, 240) -> BEV (223.5, 293.25) -> 车体约 (-112.5, 58.75) mm。
        x, y = bcp.bottom_centre_to_car_mm(160, 240)
        self.assertAlmostEqual(x, -112.5, delta=1)
        self.assertAlmostEqual(y, 58.75, delta=1)

    def test_bev_origin_and_points_past_the_bottom_edge_keep_sign(self):
        # BEV 原点 (246, 305) 为车前边界中点；v > 300 的点在 BEV 图外，仍按公式输出负值。
        for u, v in ((246, 305), (246, 310), (200, 290), (300, 150)):
            x_img, y_img = bev_to_image(u, v)
            x, y = bcp.bottom_centre_to_car_mm(x_img, y_img)
            self.assertAlmostEqual(x, (u - 246) * 5, delta=1)
            self.assertAlmostEqual(y, (305 - v) * 5, delta=1)


class ObstacleReplyTests(unittest.TestCase):
    def test_0x06_is_a_request_and_a_visual_task(self):
        self.assertIn(cfg.STATE_BLACK_CYLINDER, uart.REQUEST_TASKS)
        self.assertIn(cfg.STATE_BLACK_CYLINDER, uart.VISUAL_TASKS)
        self.assertEqual(uart.parse_requests(bytearray(b"\x06")), [cfg.STATE_BLACK_CYLINDER])

    def test_reply_carries_mm_coordinates_as_little_endian_int16(self):
        packet = uart.build_targets_packet(cfg.STATE_BLACK_CYLINDER, [(1, -130, 320)], 0)
        self.assertEqual(packet[:4], bytes([0xAA, 0x55, 0x06, 0x01]))
        self.assertEqual(packet[4:9], bytes([0x01, 0x7E, 0xFF, 0x40, 0x01]))
        self.assertEqual(packet[-2:], bytes([0x55, 0xAA]))


if __name__ == "__main__":
    unittest.main()
