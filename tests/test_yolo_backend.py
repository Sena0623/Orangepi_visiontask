"""Backend seam tests for yolo.py. No NPU and no model file needed: RKNNLite is replaced by a fake."""
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

import runtime_config as cfg
import yolo


class FakeRKNNLite:
    """Stands in for rknnlite.api.RKNNLite. Records calls; returns a fixed (1,C,N) tensor."""
    instances = []
    load_ret = 0
    init_ret = 0

    def __init__(self, *args, **kwargs):
        self.loaded = None
        self.inputs = []
        self.lock_seen = []
        self.out_shape = None
        FakeRKNNLite.instances.append(self)

    def load_rknn(self, path):
        self.loaded = path
        return FakeRKNNLite.load_ret

    def init_runtime(self):
        return FakeRKNNLite.init_ret

    def inference(self, inputs, data_format):
        self.inputs.append((inputs[0].copy(), data_format))
        return [self.out_shape_tensor]

    def release(self):
        pass


def install_fake_rknnlite():
    module = types.ModuleType("rknnlite.api")
    module.RKNNLite = FakeRKNNLite
    package = types.ModuleType("rknnlite")
    package.api = module
    return patch.dict(sys.modules, {"rknnlite": package, "rknnlite.api": module})


class ResolveBackendTests(unittest.TestCase):
    def test_global_switch_applies_when_no_override(self):
        with patch.object(cfg, "YOLO_BACKEND", "rknn"), patch.object(cfg, "YOLO_BACKEND_OVERRIDES", {}):
            self.assertEqual(yolo.resolve_backend("/m/best.onnx"), "rknn")

    def test_per_file_override_wins_over_global(self):
        with patch.object(cfg, "YOLO_BACKEND", "rknn"), patch.object(cfg, "YOLO_BACKEND_OVERRIDES", {"black_best.onnx": "opencv"}):
            self.assertEqual(yolo.resolve_backend("/m/black_best.onnx"), "opencv")
            self.assertEqual(yolo.resolve_backend("/m/best.onnx"), "rknn")

    def test_unknown_backend_raises_instead_of_falling_back(self):
        with patch.object(cfg, "YOLO_BACKEND", "npu"), patch.object(cfg, "YOLO_BACKEND_OVERRIDES", {}):
            with self.assertRaises(ValueError):
                yolo.resolve_backend("/m/best.onnx")


class OutputContractTests(unittest.TestCase):
    def test_anchor_counts_match_yolo_strides(self):
        self.assertEqual(yolo._anchor_count(320), 2100)
        self.assertEqual(yolo._anchor_count(128), 336)

    def test_normalize_accepts_both_layouts_and_batch_dim(self):
        cn = np.arange(7 * 4, dtype=np.float32).reshape(7, 4)
        for raw in (cn[None], cn, cn.T[None], cn.T):
            out = yolo.normalize_output(raw, channels=7, anchors=4)
            self.assertEqual(out.shape, (7, 4))
            self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(yolo.normalize_output(cn.T[None], 7, 4), cn)

    def test_normalize_rejects_unexpected_shape(self):
        with self.assertRaises(RuntimeError):
            yolo.normalize_output(np.zeros((1, 5, 4), np.float32), channels=7, anchors=4)

    def test_rknn_path_sits_next_to_onnx(self):
        self.assertEqual(yolo._rknn_path("/a/b/best.onnx", "fp16"), "/a/b/best.fp16.rknn")


class RknnBackendTests(unittest.TestCase):
    def setUp(self):
        FakeRKNNLite.instances.clear()
        FakeRKNNLite.load_ret = 0
        FakeRKNNLite.init_ret = 0

    def test_forward_converts_bgr_to_rgb_and_returns_1cn(self):
        with install_fake_rknnlite():
            backend = yolo._RknnBackend("/m/x.fp16.rknn", input_size=2, channels=5, anchors=3)
            fake = FakeRKNNLite.instances[-1]
            fake.out_shape_tensor = np.arange(15, dtype=np.float32).reshape(1, 5, 3)
            img = np.zeros((2, 2, 3), np.uint8)
            img[..., 0] = 10  # blue channel in BGR
            out = backend.forward(img, 2)
        self.assertEqual(out.shape, (1, 5, 3))
        sent, layout = fake.inputs[0]
        self.assertEqual(layout, ["nhwc"])
        self.assertEqual(sent.shape, (1, 2, 2, 3))
        self.assertEqual(int(sent[0, 0, 0, 2]), 10)  # BGR blue moved to RGB index 2

    def test_missing_or_failed_model_raises_with_path(self):
        FakeRKNNLite.load_ret = -1
        with install_fake_rknnlite():
            with self.assertRaises(RuntimeError) as ctx:
                yolo._RknnBackend("/m/missing.fp16.rknn", 320, 7, 2100)
        self.assertIn("/m/missing.fp16.rknn", str(ctx.exception))

    def test_init_runtime_failure_raises(self):
        FakeRKNNLite.init_ret = -1
        with install_fake_rknnlite():
            with self.assertRaises(RuntimeError):
                yolo._RknnBackend("/m/x.fp16.rknn", 320, 7, 2100)


class CacheKeyTests(unittest.TestCase):
    def test_same_file_with_two_backends_gives_two_objects(self):
        created = []

        class FakeYolo:
            def __init__(self, path, class_names=None, input_size=None, backend=None):
                created.append(backend)

        yolo._model_cache.clear()
        with patch.object(yolo, "Yolo", FakeYolo):
            a = yolo.get_yolo("/m/best.onnx", ("1", "2", "3"), input_size=320, backend="opencv")
            b = yolo.get_yolo("/m/best.onnx", ("1", "2", "3"), input_size=320, backend="rknn")
            a2 = yolo.get_yolo("/m/best.onnx", ("1", "2", "3"), input_size=320, backend="opencv")
        yolo._model_cache.clear()
        self.assertIsNot(a, b)
        self.assertIs(a, a2)
        self.assertEqual(created, ["opencv", "rknn"])


if __name__ == "__main__":
    unittest.main()
