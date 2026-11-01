"""yolo.py RKNN-only tests. No NPU and no model file needed: RKNNLite is replaced by a fake."""
import os
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

import system_config
import yolo


class FakeRKNNLite:
    """Stands in for rknnlite.api.RKNNLite. Records inputs; returns a fixed tensor."""
    instances = []
    load_ret = 0
    init_ret = 0

    def __init__(self, *args, **kwargs):
        self.inputs = []
        self.out_shape_tensor = None
        FakeRKNNLite.instances.append(self)

    def load_rknn(self, path):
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


class RknnBackendTests(unittest.TestCase):
    def setUp(self):
        FakeRKNNLite.instances.clear()
        FakeRKNNLite.load_ret = 0
        FakeRKNNLite.init_ret = 0

    def test_forward_converts_bgr_to_rgb_and_returns_1cn(self):
        with install_fake_rknnlite():
            backend = yolo._RknnBackend("/m/x.fp16.rknn", channels=5, anchors=3)
            fake = FakeRKNNLite.instances[-1]
            fake.out_shape_tensor = np.arange(15, dtype=np.float32).reshape(1, 5, 3)
            img = np.zeros((2, 2, 3), np.uint8)
            img[..., 0] = 10  # blue channel in BGR
            out = backend.forward(img)
        self.assertEqual(out.shape, (1, 5, 3))
        sent, layout = fake.inputs[0]
        self.assertEqual(layout, ["nhwc"])
        self.assertEqual(sent.shape, (1, 2, 2, 3))
        self.assertEqual(int(sent[0, 0, 0, 2]), 10)  # BGR blue moved to RGB index 2

    def test_missing_or_failed_model_raises_with_path(self):
        FakeRKNNLite.load_ret = -1
        with install_fake_rknnlite():
            with self.assertRaises(RuntimeError) as ctx:
                yolo._RknnBackend("/m/missing.fp16.rknn", 7, 2100)
        self.assertIn("/m/missing.fp16.rknn", str(ctx.exception))

    def test_init_runtime_failure_raises(self):
        FakeRKNNLite.init_ret = -1
        with install_fake_rknnlite():
            with self.assertRaises(RuntimeError):
                yolo._RknnBackend("/m/x.fp16.rknn", 7, 2100)


class YoloLoadTests(unittest.TestCase):
    def test_missing_rknn_file_raises_before_touching_npu(self):
        FakeRKNNLite.instances.clear()
        with install_fake_rknnlite():
            with self.assertRaises(FileNotFoundError) as ctx:
                yolo.Yolo("/nonexistent/best.fp16.rknn", ("1", "2", "3"), input_size=320)
        self.assertIn("RKNN 模型文件不存在", str(ctx.exception))
        self.assertEqual(FakeRKNNLite.instances, [])

    def test_onnx_or_cpu_backend_is_gone(self):
        self.assertFalse(hasattr(yolo, "resolve_backend"))
        self.assertFalse(hasattr(yolo, "_OpenCVBackend"))
        self.assertFalse(hasattr(yolo, "BACKENDS"))
        self.assertFalse(hasattr(yolo, "_rknn_path"))

    def test_runtime_config_has_no_backend_switches(self):
        import runtime_config as cfg
        for name in ("YOLO_BACKEND", "YOLO_BACKEND_OVERRIDES", "YOLO_RKNN_QUANT"):
            self.assertFalse(hasattr(cfg, name), name)

    def test_configured_models_are_rknn_files(self):
        for path in (system_config.MODEL_PATH, system_config.COLOR_YOLO_MODEL_PATH,
                     system_config.BLACK_CYLINDER_MODEL_PATH):
            self.assertTrue(path.endswith(".fp16.rknn"), path)
            self.assertTrue(os.path.basename(path).startswith(("best", "color_best128", "black_best")), path)


class CacheKeyTests(unittest.TestCase):
    def test_same_model_and_config_share_one_object(self):
        created = []

        class FakeYolo:
            def __init__(self, path, class_names=None, input_size=None):
                created.append(path)

        yolo._model_cache.clear()
        with patch.object(yolo, "Yolo", FakeYolo):
            a = yolo.get_yolo("/m/best.fp16.rknn", ("1", "2", "3"), input_size=320)
            a2 = yolo.get_yolo("/m/best.fp16.rknn", ("1", "2", "3"), input_size=320)
            b = yolo.get_yolo("/m/best.fp16.rknn", ("1", "2", "3"), input_size=128)
        yolo._model_cache.clear()
        self.assertIs(a, a2)
        self.assertIsNot(a, b)
        self.assertEqual(created, ["/m/best.fp16.rknn", "/m/best.fp16.rknn"])


if __name__ == "__main__":
    unittest.main()
