"""YOLO26n ONNX 推理 (纯 cv2.dnn, 不需要 onnxruntime/torch/onnx).

模型契约 (已用 onnx 解析 + cv2.dnn 实测确认):
    Ultralytics YOLO26n detect, 3 类, 输入固定 1x3x320x320;
    output0 = 1x7x2100, 转置成 (2100, 7) 后:
        前 4 列 = cx, cy, w, h (单位是 320px 输入图的像素)
        后 3 列 = 已过 sigmoid 的类别概率
    end2end=False -> 需要自己做置信度阈值 + NMS.
注意: 模型输入为 320x320; 摄像头 320x240 帧先保持比例缩放并在上下各填充 40px，得到 320x320.

单独自测 (不需要摄像头):
    .venv/bin/python yolo.py                # 合成帧
    .venv/bin/python yolo.py some.jpg       # 用自己的图
"""
import logging
import os
import time

import cv2
import numpy as np

log = logging.getLogger("yolo")

# ---------------- 可调参数 ----------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "best.onnx")
INPUT_SIZE = 320                  # 与训练导出模型一致, 不要改
CLASS_NAMES = ("1", "2", "3")     # 与模型 metadata 的 names 一致
CONF_THRES = 0.25
IOU_THRES = 0.45
MAX_DET = 300
PAD_VALUE = 114                   # letterbox 填充值 (同 ultralytics 默认)
UPSCALE = 2                       # 调试图相对原帧的放大倍数

BOX_COLOR = (0, 255, 0)
LABEL_TEXT_COLOR = (0, 0, 0)
STATUS_COLOR = (255, 255, 255)


class Yolo:
    """加载 onnx 并推理; 只给一个线程用 (app.py 的 YOLO 视图线程)."""

    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        if not os.path.isfile(model_path):
            raise FileNotFoundError("模型文件不存在: %s" % model_path)
        self.net = cv2.dnn.readNetFromONNX(model_path)
        shape = self.warmup()
        log.info("YOLO 模型已加载: %s, 输出形状 %s", model_path, shape)

    def warmup(self):
        """跑一次空推理: 校验输出形状, 同时把 OpenCV 线程池建在当前线程的核上."""
        blank = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, np.uint8)
        out = self._forward(blank)
        if out.ndim != 3 or out.shape[1] != 4 + len(CLASS_NAMES):
            raise RuntimeError("模型输出形状不符合预期: %s (期望 1x%dxN)"
                               % (out.shape, 4 + len(CLASS_NAMES)))
        return out.shape

    def _forward(self, img):
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True)
        self.net.setInput(blob)
        return self.net.forward()

    @staticmethod
    def letterbox(frame):
        """等比缩放到 320x320 并居中填充; 返回 (图, 缩放比, 左偏移, 上偏移)."""
        h, w = frame.shape[:2]
        ratio = min(INPUT_SIZE / h, INPUT_SIZE / w)
        nh, nw = int(round(h * ratio)), int(round(w * ratio))
        img = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, np.uint8)
        left, top = (INPUT_SIZE - nw) // 2, (INPUT_SIZE - nh) // 2
        img[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh),
                                                       interpolation=cv2.INTER_LINEAR)
        return img, ratio, left, top

    def infer(self, frame):
        """返回 [(x1, y1, x2, y2, conf, cls_id)]; 坐标是输入 frame 的像素."""
        h, w = frame.shape[:2]
        img, ratio, dx, dy = self.letterbox(frame)
        pred = self._forward(img)[0].T            # (N, 4+nc)
        scores = pred[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(pred)), cls_ids]

        keep = confs > CONF_THRES
        if not keep.any():
            return []
        boxes = pred[keep, :4]                    # cx, cy, w, h (320px 输入图单位)
        confs, cls_ids = confs[keep], cls_ids[keep]

        # 去掉 letterbox 影响, 映射回原帧像素
        cx = (boxes[:, 0] - dx) / ratio
        cy = (boxes[:, 1] - dy) / ratio
        bw = boxes[:, 2] / ratio
        bh = boxes[:, 3] / ratio
        ux1, uy1 = cx - bw / 2, cy - bh / 2
        ux2, uy2 = cx + bw / 2, cy + bh / 2
        x1 = np.clip(ux1, 0, w - 1)
        y1 = np.clip(uy1, 0, h - 1)
        x2 = np.clip(ux2, 0, w - 1)
        y2 = np.clip(uy2, 0, h - 1)
        # 丢掉完全在画面外的框和裁剪后退化成线/点的框
        valid = (ux2 > 0) & (uy2 > 0) & (ux1 < w) & (uy1 < h) & (x2 - x1 >= 1) & (y2 - y1 >= 1)
        if not valid.any():
            return []
        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        confs, cls_ids = confs[valid], cls_ids[valid]
        xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)

        idx = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), CONF_THRES, IOU_THRES)
        if len(idx) == 0:
            return []
        idx = np.array(idx).flatten()
        order = idx[np.argsort(-confs[idx])][:MAX_DET]
        return [(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]),
                 float(confs[i]), int(cls_ids[i])) for i in order]

    @staticmethod
    def draw(frame, dets, elapsed_ms):
        """原帧放大 UPSCALE 倍后画框 + 标签 + 左上角状态行."""
        canvas = cv2.resize(frame, None, fx=UPSCALE, fy=UPSCALE,
                            interpolation=cv2.INTER_LINEAR)
        for x1, y1, x2, y2, conf, cls_id in dets:
            p1 = (int(x1 * UPSCALE), int(y1 * UPSCALE))
            p2 = (int(x2 * UPSCALE), int(y2 * UPSCALE))
            cv2.rectangle(canvas, p1, p2, BOX_COLOR, 2)
            label = "%s %.2f" % (CLASS_NAMES[cls_id], conf)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = p1[1] if p1[1] - th - 6 < 0 else p1[1] - 6
            tx = min(p1[0], max(0, canvas.shape[1] - tw - 4))
            cv2.rectangle(canvas, (tx, max(0, ty - th - 4)), (tx + tw + 4, ty), BOX_COLOR, -1)
            cv2.putText(canvas, label, (tx + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        LABEL_TEXT_COLOR, 2)
        cv2.putText(canvas, "det:%d ms:%.1f fps:%.1f"
                    % (len(dets), elapsed_ms, 1000.0 / max(elapsed_ms, 0.001)),
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATUS_COLOR, 1)
        return canvas

    def process(self, frame):
        """跑完推理+画框, 返回 (canvas, dets, elapsed_ms); 没检出也照常出图."""
        t0 = time.perf_counter()
        dets = self.infer(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
    print("输入尺寸   : %sx%s -> %dx%d (letterbox, 320x240 时上下各填充 40px)" % (w, h, INPUT_SIZE, INPUT_SIZE))
    print("画布       : %s %s" % (canvas.shape, canvas.dtype))
    print("检出数     : %d %s" % (len(dets), [(CLASS_NAMES[c], round(cf, 2))
                                              for _, _, _, _, cf, c in dets[:5]]))
    print("平均耗时   : %.1f ms (%.1f fps, 含 letterbox+推理+NMS+画框)"
          % (avg_ms, 1000.0 / max(avg_ms, 0.001)))
    print("性能判定   : %s (RK3566 目标 < 300 ms)" % ("达标" if avg_ms < 300 else "偏慢"))
    assert avg_ms < 400, "推理太慢: %.1f ms" % avg_ms
    cv2.imwrite(args.out, canvas)
    print("结果图已保存: %s" % args.out)


if __name__ == "__main__":
    main()
