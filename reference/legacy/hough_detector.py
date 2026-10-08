"""Legacy Hough entry: delegate to detector.py, keeping old result/CLI API."""
from pathlib import Path
import sys

# Support both package import and direct execution of this reference script.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import logging
import time

import detector
import runtime_config


def process(frame):
    canvas, detection, elapsed_ms = detector.process_hough(frame)
    circles = np.asarray(detection["circles"], dtype=np.int32) if detection["circles"] else None
    return canvas, circles, elapsed_ms


# ---------------- 离线自测 ----------------
def synthetic_frame():
    """灰底 + 两个亮圆环 + 少量噪声, 方便无摄像头时自测."""
    width = runtime_config.RING_RUNTIME["width"]
    height = runtime_config.RING_RUNTIME["height"]
    frame = np.full((height, width, 3), 40, np.uint8)
    cv2.circle(frame, (width // 2, height // 2), 30, (255, 255, 255), 3)
    cv2.circle(frame, (90, 150), 25, (200, 200, 200), 3)
    noise = np.random.default_rng(0).normal(0, 6, frame.shape).astype(np.int16)
    return np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main():
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="detector 离线自测 (不需要摄像头)")
    parser.add_argument("image", nargs="?", help="可选测试图片路径, 不传则用合成帧")
    parser.add_argument("--out", default="/tmp/detector_selftest.jpg", help="拼图保存路径")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit("图片读取失败: %s" % args.image)
    else:
        frame = synthetic_frame()

    process(frame)  # 预热
    rounds = 20
    t0 = time.perf_counter()
    for _ in range(rounds):
        canvas, circles, _ = process(frame)
    avg_ms = (time.perf_counter() - t0) / rounds * 1000.0

    assert canvas.shape == (frame.shape[0] * 3, frame.shape[1] * 2, 3), canvas.shape
    assert canvas.dtype == np.uint8, canvas.dtype
    # 尺寸鲁棒性: 大图原分辨率处理，画布随输入变大
    big = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
    big_canvas, _, _ = process(big)
    assert big_canvas.shape == (big.shape[0] * 3, big.shape[1] * 2, 3), big_canvas.shape

    print("输入尺寸   : %sx%s" % (frame.shape[1], frame.shape[0]))
    print("画布       : %s %s" % (canvas.shape, canvas.dtype))
    print("圆数量     : %d" % (0 if circles is None else len(circles)))
    print("平均耗时   : %.1f ms (%.1f fps, 不含编码)" % (avg_ms, 1000.0 / max(avg_ms, 0.001)))
    cv2.imwrite(args.out, canvas)
    print("拼图已保存 : %s" % args.out)


if __name__ == "__main__":
    main()
