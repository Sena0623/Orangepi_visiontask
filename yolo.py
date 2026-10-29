"""YOLO26n ONNX 推理 (纯 cv2.dnn, 不需要 onnxruntime/torch/onnx).

模型契约 (已用 onnx 解析 + cv2.dnn 实测确认):
    Ultralytics YOLO26n detect, 3 类, 输入固定 1x3x320x320;
    output0 = 1x7x2100, 转置成 (2100, 7) 后:
        前 4 列 = cx, cy, w, h (单位是 320px 输入图的像素)
        后 3 列 = 已过 sigmoid 的类别概率
    end2end=False -> 需要自己做置信度阈值 + NMS.
注意: 模型固定输入为 320x320, 必须先 letterbox 到 320x320,
输入原帧先等比缩放并填充到 320x320。

单独自测 (不需要摄像头):
    .venv/bin/python yolo.py                # 合成帧
    .venv/bin/python yolo.py some.jpg       # 用自己的图
"""
import logging
import os
import threading
import time

import cv2
import numpy as np
import runtime_config
from system_config import MODEL_PATH

log = logging.getLogger("yolo")

# ---------------- 可调参数 ----------------

INPUT_SIZE = 320                  # 当前模型固定输入尺寸, 不要改
CLASS_NAMES = ("1", "2", "3")     # 与模型 metadata 的 names 一致
CONF_THRES = 0.25
IOU_THRES = 0.45
MAX_DET = 300
PAD_VALUE = 114                   # letterbox 填充值 (同 ultralytics 默认)
UPSCALE = 2                       # 调试图相对原帧的放大倍数

BOX_COLOR = (0, 255, 0)
LABEL_TEXT_COLOR = (0, 0, 0)
STATUS_COLOR = (255, 255, 255)


_model_cache = {}
_model_cache_lock = threading.Lock()


BACKENDS = ("opencv", "rknn")


def _anchor_count(input_size):
    """Total YOLO anchors for strides 8/16/32, e.g. 2100 at 320 and 336 at 128."""
    return sum((input_size // stride) ** 2 for stride in (8, 16, 32))


def _rknn_path(model_path, quant):
    """model/<stem>.<quant>.rknn next to the ONNX file."""
    return os.path.splitext(model_path)[0] + "." + quant + ".rknn"


def get_yolo(model_path=MODEL_PATH, class_names=CLASS_NAMES, input_size=INPUT_SIZE, backend=None):
    """Return a cached Yolo for this model/config/backend; load and warm up only on first use."""
    backend = resolve_backend(model_path) if backend is None else backend
    key = (os.path.abspath(model_path), tuple(class_names), int(input_size), backend)
    with _model_cache_lock:
        model = _model_cache.get(key)
        if model is None:
            model = Yolo(model_path, class_names, input_size=input_size, backend=backend)
            _model_cache[key] = model
        return model


def resolve_backend(model_path):
    """Per-file override first, then the global switch. Unknown values raise; there is no silent fallback."""
    name = os.path.basename(model_path)
    backend = runtime_config.YOLO_BACKEND_OVERRIDES.get(name, runtime_config.YOLO_BACKEND)
    if backend not in BACKENDS:
        raise ValueError("未知的 YOLO 后端 %r（%s）；可选 %s" % (backend, name, ", ".join(BACKENDS)))
    return backend


def normalize_output(raw, channels, anchors):
    """Return the (C, N) float32 tensor for either layout (1,C,N)/(C,N) or (1,N,C)/(N,C)."""
    arr = np.asarray(raw, dtype=np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError("模型输出维度不符合预期: %s" % (arr.shape,))
    if arr.shape == (channels, anchors):
        return arr
    if arr.shape == (anchors, channels):
        return arr.T
    raise RuntimeError("模型输出形状不符合预期: %s (期望 C=%d, N=%d)" % (arr.shape, channels, anchors))


class _RknnBackend:
    """NPU path: one RKNN context per model file, run through librknnrt via rknnlite.

    The context is created once and never released at runtime. Inference is serialised by
    a per-instance lock because the RK3566 has one NPU core and a context is not safe for
    concurrent inference calls.
    """

    name = "rknn"

    def __init__(self, rknn_path, input_size, channels, anchors):
        from rknnlite.api import RKNNLite  # imported here so the OpenCV path does not need the wheel

        self._channels = channels
        self._anchors = anchors
        self._rknn = RKNNLite()
        ret = self._rknn.load_rknn(rknn_path)
        if ret != 0:
            raise RuntimeError("加载 RKNN 模型失败 (%d): %s" % (ret, rknn_path))
        ret = self._rknn.init_runtime()
        if ret != 0:
            raise RuntimeError("初始化 NPU 运行时失败 (%d): %s" % (ret, rknn_path))
        self._lock = threading.Lock()
        self.input_size = int(input_size)

    def forward(self, img, input_size):
        """Return (1, C, N) float32, matching the OpenCV path. img is BGR HWC, letterboxed."""
        rgb = np.ascontiguousarray(img[..., ::-1])
        with self._lock:
            outputs = self._rknn.inference(inputs=[rgb[None]], data_format=["nhwc"])
        tensor = normalize_output(outputs[0], self._channels, self._anchors)
        return tensor[None]


class _OpenCVBackend:
    """Original CPU path: cv2.dnn on the ONNX graph. Forward calls are serialised per instance."""

    name = "opencv"

    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self._lock = threading.Lock()

    def forward(self, img, input_size):
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (input_size, input_size), swapRB=True)
        with self._lock:
            self.net.setInput(blob)
            return self.net.forward()


class Yolo:
    """Configurable OpenCV-DNN YOLO detector used by the ring and color states."""

    def __init__(self, model_path=MODEL_PATH, class_names=CLASS_NAMES,
                 input_size=INPUT_SIZE, conf_thres=CONF_THRES,
                 iou_thres=IOU_THRES, max_det=MAX_DET, pad_value=PAD_VALUE,
                 box_color=BOX_COLOR, upscale=UPSCALE, backend=None):
        self.model_path = model_path
        self.class_names = tuple(class_names)
        self.input_size = int(input_size)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.max_det = int(max_det)
        self.pad_value = int(pad_value)
        self.box_color = box_color
        self.upscale = int(upscale)
        if not os.path.isfile(model_path):
            raise FileNotFoundError("模型文件不存在: %s" % model_path)
        self.backend = resolve_backend(model_path) if backend is None else backend
        if self.backend not in BACKENDS:
            raise ValueError("未知的 YOLO 后端 %r" % (self.backend,))
        channels = 4 + len(self.class_names)
        anchors = _anchor_count(self.input_size)
        if self.backend == "opencv":
            self._backend = _OpenCVBackend(model_path)
            self.net = self._backend.net
        else:
            self._backend = _RknnBackend(_rknn_path(model_path, runtime_config.YOLO_RKNN_QUANT),
                                         self.input_size, channels, anchors)
            self.net = None
        shape = self.warmup()
        log.info("YOLO 模型已加载: %s, 输出形状 %s", model_path, shape)

    def warmup(self):
        blank = np.full((self.input_size, self.input_size, 3), self.pad_value, np.uint8)
        out = self._forward(blank)
        expected_c = 4 + len(self.class_names)
        expected_n = _anchor_count(self.input_size)
        if out.ndim != 3 or out.shape[1] != expected_c or out.shape[2] != expected_n:
            raise RuntimeError("模型输出形状不符合预期: %s (期望 1x%dx%d)" % (out.shape, expected_c, expected_n))
        return out.shape

    def _forward(self, img):
        """Return the raw (1, C, N) tensor, exactly as cv2.dnn produced it before the backend seam."""
        return self._backend.forward(img, self.input_size)

    def letterbox(self, frame):
        h, w = frame.shape[:2]
        ratio = min(self.input_size / h, self.input_size / w)
        nh, nw = int(round(h * ratio)), int(round(w * ratio))
        img = np.full((self.input_size, self.input_size, 3), self.pad_value, np.uint8)
        left, top = (self.input_size - nw) // 2, (self.input_size - nh) // 2
        img[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return img, ratio, left, top

    def infer(self, frame):
        h, w = frame.shape[:2]
        img, ratio, dx, dy = self.letterbox(frame)
        pred = self._forward(img)[0].T
        scores = pred[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(pred)), cls_ids]
        keep = confs > self.conf_thres
        if not keep.any():
            return []
        boxes = pred[keep, :4]
        confs, cls_ids = confs[keep], cls_ids[keep]
        cx = (boxes[:, 0] - dx) / ratio
        cy = (boxes[:, 1] - dy) / ratio
        bw, bh = boxes[:, 2] / ratio, boxes[:, 3] / ratio
        ux1, uy1, ux2, uy2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        x1, y1 = np.clip(ux1, 0, w - 1), np.clip(uy1, 0, h - 1)
        x2, y2 = np.clip(ux2, 0, w - 1), np.clip(uy2, 0, h - 1)
        valid = ((ux2 > 0) & (uy2 > 0) & (ux1 < w) & (uy1 < h)
                 & (x2 - x1 >= 1) & (y2 - y1 >= 1))
        if not valid.any():
            return []
        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        confs, cls_ids = confs[valid], cls_ids[valid]
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), self.conf_thres, self.iou_thres)
        if len(idx) == 0:
            return []
        idx = np.array(idx).flatten()
        order = idx[np.argsort(-confs[idx])][:self.max_det]
        return [(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                 float(confs[i]), int(cls_ids[i])) for i in order]

    def draw(self, frame, dets, elapsed_ms):
        canvas = cv2.resize(frame, None, fx=self.upscale, fy=self.upscale,
                            interpolation=cv2.INTER_LINEAR)
        for x1, y1, x2, y2, conf, cls_id in dets:
            p1, p2 = (int(x1 * self.upscale), int(y1 * self.upscale)), (int(x2 * self.upscale), int(y2 * self.upscale))
            cv2.rectangle(canvas, p1, p2, self.box_color, 2)
            label = "%s %.2f" % (self.class_names[cls_id], conf)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = p1[1] if p1[1] - th - 6 < 0 else p1[1] - 6
            tx = min(p1[0], max(0, canvas.shape[1] - tw - 4))
            cv2.rectangle(canvas, (tx, max(0, ty - th - 4)), (tx + tw + 4, ty), self.box_color, -1)
            cv2.putText(canvas, label, (tx + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, LABEL_TEXT_COLOR, 2)
        cv2.putText(canvas, "det:%d ms:%.1f fps:%.1f" % (len(dets), elapsed_ms, 1000.0 / max(elapsed_ms, 0.001)),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATUS_COLOR, 1)
        return canvas

    def process(self, frame):
        started = time.perf_counter()
        dets = self.infer(frame)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return self.draw(frame, dets, elapsed_ms), dets, elapsed_ms

# ---------------- 离线自测 ----------------
def synthetic_frame():
    """灰底 + 亮圆 + 亮条 + 噪声, 没有摄像头时也能自测."""
    frame = np.full((240, 320, 3), 60, np.uint8)
    cv2.circle(frame, (110, 120), 40, (240, 240, 240), -1)
    cv2.rectangle(frame, (220, 60), (270, 180), (235, 235, 235), -1)
    noise = np.random.default_rng(0).normal(0, 12, frame.shape).astype(np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main():
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="yolo.py 离线自测 (不需要摄像头)")
    parser.add_argument("image", nargs="?", help="可选测试图片路径, 不传则用合成帧")
    parser.add_argument("--out", default="/tmp/yolo_selftest.jpg", help="结果图保存路径")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit("图片读取失败: %s" % args.image)
    else:
        frame = synthetic_frame()

    model = Yolo()
    canvas, dets, _ = model.process(frame)
    h, w = frame.shape[:2]
    assert canvas.shape == (h * UPSCALE, w * UPSCALE, 3), canvas.shape
    assert canvas.dtype == np.uint8, canvas.dtype
    for x1, y1, x2, y2, conf, cls_id in dets:
        assert x2 > x1 and y2 > y1, (x1, y1, x2, y2)
        assert 0 <= x1 < w and 0 <= y1 < h and 0 < x2 <= w and 0 < y2 <= h, \
            "框超出图像: %s" % ((x1, y1, x2, y2),)
        assert 0 <= cls_id < len(CLASS_NAMES), cls_id

    rounds = 20
    t0 = time.perf_counter()
    for _ in range(rounds):
        canvas, dets, _ = model.process(frame)
    avg_ms = (time.perf_counter() - t0) / rounds * 1000.0

    # 尺寸鲁棒性: 640x480 输入也要能出图
    big = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
    big_canvas, big_dets, _ = model.process(big)
    assert big_canvas.shape == (480 * UPSCALE, 640 * UPSCALE, 3), big_canvas.shape
    for x1, y1, x2, y2, _, _ in big_dets:
        assert 0 <= x1 < 640 and 0 <= y1 < 480 and 0 < x2 <= 640 and 0 < y2 <= 480, \
            "大图框超出边界: %s" % ((x1, y1, x2, y2),)

    print("模型       : %s" % model.model_path)
    print("输入尺寸   : %sx%s -> %dx%d (letterbox)" % (w, h, INPUT_SIZE, INPUT_SIZE))
    print("画布       : %s %s" % (canvas.shape, canvas.dtype))
    print("检出数     : %d %s" % (len(dets), [(CLASS_NAMES[c], round(cf, 2))
                                              for _, _, _, _, cf, c in dets[:5]]))
    print("平均耗时   : %.1f ms (%.1f fps, 含 letterbox+推理+NMS+画框)"
          % (avg_ms, 1000.0 / max(avg_ms, 0.001)))
    print("性能判定   : %s (目标 < 80 ms)" % ("达标" if avg_ms < 80 else "偏慢"))
    assert avg_ms < 120, "推理太慢: %.1f ms" % avg_ms
    cv2.imwrite(args.out, canvas)
    print("结果图已保存: %s" % args.out)


if __name__ == "__main__":
    main()
