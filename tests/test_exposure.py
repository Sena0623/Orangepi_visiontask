"""Hardware-free tests for camera exposure settings. Run: python -m unittest discover -s tests -v."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera
import runtime_config

BASE = {"width": 320, "height": 240, "capture_fps": 30}
DEVICE = "/dev/v4l/by-path/test-video-index0"


def session(exposure):
    return camera.CameraSession("cam", "test", DEVICE, dict(BASE, exposure=exposure))


class ExposureTests(unittest.TestCase):
    def test_manual_sets_auto_and_absolute(self):
        with patch.object(camera.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            session({"auto": 1, "absolute": 157})._apply_exposure()
        args = run.call_args[0][0]
        self.assertEqual(args, ["v4l2-ctl", "-d", DEVICE, "-c", "exposure_auto=1",
                                "-c", "exposure_absolute=157"])

    def test_auto_mode_does_not_send_absolute(self):
        with patch.object(camera.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, "", "")
            session({"auto": 3})._apply_exposure()
        args = run.call_args[0][0]
        self.assertEqual(args, ["v4l2-ctl", "-d", DEVICE, "-c", "exposure_auto=3"])

    def test_none_leaves_camera_default(self):
        with patch.object(camera.subprocess, "run") as run:
            session(None)._apply_exposure()
        run.assert_not_called()

    def test_v4l2_failure_only_logs(self):
        with patch.object(camera.subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 1, "", "Failed to set")
            with self.assertLogs("camera", level="WARNING"):
                session({"auto": 1, "absolute": 157})._apply_exposure()

    def test_missing_v4l2_ctl_only_logs(self):
        with patch.object(camera.subprocess, "run", side_effect=FileNotFoundError("v4l2-ctl")):
            with self.assertLogs("camera", level="WARNING"):
                session({"auto": 1, "absolute": 157})._apply_exposure()

    def test_timeout_only_logs(self):
        with patch.object(camera.subprocess, "run",
                          side_effect=subprocess.TimeoutExpired("v4l2-ctl", 3)):
            with self.assertLogs("camera", level="WARNING"):
                session({"auto": 1, "absolute": 157})._apply_exposure()

    def test_runtime_configs_carry_exposure(self):
        self.assertEqual(runtime_config.RING_RUNTIME["exposure"], runtime_config.RING_EXPOSURE)
        self.assertEqual(runtime_config.QR_RUNTIME["exposure"], runtime_config.QR_EXPOSURE)
        # 具体数值由 runtime_config 决定（可手动调参），这里只检查取值合法。
        self.assertIn(runtime_config.RING_EXPOSURE["auto"], (1, 3))
        self.assertIn(runtime_config.QR_EXPOSURE["auto"], (1, 3))


if __name__ == "__main__":
    unittest.main()
