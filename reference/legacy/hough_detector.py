"""LEGACY / NOT USED BY THE CURRENT RING PIPELINE.

Original Hough-circle detector retained for reference only.
"""
"""maixcam.py 的纯 OpenCV 移植版 (无 MaixPy 依赖).

流水线: Sobel -> OTSU 二值化 -> 形态学 -> HoughCircles -> 画圆,
并拼出 maixcam 原来的 5 格调试拼图 (640x720):
    ①Sobel 合成  ②OTSU 二值  ③形态学结果
    ④Hough 灰度输入+圆        ⑤原始帧+圆

所有可调参数集中在下面的常量区, 改这里即可, 不用动 app.py 的流逻辑.

单独自测 (不需要摄像头):
    .venv/bin/python detector.py                # 合成帧
    .venv/bin/python detector.py some.jpg       # 用自己的图
"""
import logging
import time

import cv2
import numpy as np

log = logging.getLogger("detector")

# ---------------- 可调参数 ----------------
PANEL_W, PANEL_H = 320, 240                 # 单格尺寸 (与 MaixCAM 输入一致)
CANVAS_W, CANVAS_H = 640, 720               # 5 格拼图画布

THRESH_MODE = cv2.THRESH_OTSU               # 二值化方式
THRESH_MAXVAL = 255

KERNEL_SIZE = (3, 3)                        # 形态学结构元素
# 形态学操作顺序 (对应 maixcam.py 里的 dilate/erode/erode/dilate)
MORPH_OPS = ("dilate", "erode", "erode")

BLUR_KSIZE = (5, 5)
BLUR_SIGMA = 1.0

HOUGH_DP = 1.0
HOUGH_MIN_DIST = 10
HOUGH_PARAM1 = 100
HOUGH_PARAM2 = 25
HOUGH_MIN_RADIUS = 20
HOUGH_MAX_RADIUS = 40

CIRCLE_COLOR = (0, 0, 255)                  # 圆 (BGR)
CROSS_COLOR = (255, 0, 0)                   # 圆心十字 (BGR)

_MORPH_FUNCS = {"dilate": cv2.dilate, "erode": cv2.erode}
_size_warned = False


def _prepare(frame):
    """统一成 320x240 的 3 通道 BGR 图, 尺寸不符时缩放并只告警一次."""
    global _size_warned
    if frame is None:
        raise ValueError("frame is None")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    h, w = frame.shape[:2]
    if (w, h) != (PANEL_W, PANEL_H):
        if not _size_warned:
            log.warning("输入尺寸 %sx%s != %sx%s, 已归一化 (只提示一次)",
                        w, h, PANEL_W, PANEL_H)
            _size_warned = True
        interp = cv2.INTER_AREA if (w > PANEL_W or h > PANEL_H) else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (PANEL_W, PANEL_H), interpolation=interp)
    return frame


def _detect(frame):
    """跑一遍检测, 返回 (tiles, circles); frame 必须是 320x240 BGR."""
    sobel_x = cv2.Sobel(frame, cv2.CV_16S, 1, 0)
    sobel_y = cv2.Sobel(frame, cv2.CV_16S, 0, 1)
    abs_sobel_x = cv2.convertScaleAbs(sobel_x)
    abs_sobel_y = cv2.convertScaleAbs(sobel_y)
    sobel_combined = cv2.addWeighted(abs_sobel_x, 0.5, abs_sobel_y, 0.5, 0)

    gray = cv2.cvtColor(sobel_combined, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, THRESH_MAXVAL, THRESH_MODE)

    kernel = np.ones(KERNEL_SIZE, np.uint8)
    morph = binary
    for op in MORPH_OPS:
        try:
            morph = _MORPH_FUNCS[op](morph, kernel, iterations=1)
        except KeyError:
            raise ValueError("未知形态学操作: %s (可选: %s)" % (op, sorted(_MORPH_FUNCS)))

    hough_input = cv2.GaussianBlur(morph, BLUR_KSIZE, BLUR_SIGMA)
    circles = cv2.HoughCircles(
        hough_input,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_DP,
        minDist=HOUGH_MIN_DIST,
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=HOUGH_MIN_RADIUS,
        maxRadius=HOUGH_MAX_RADIUS,
    )
    if circles is not None:
        circles = np.round(circles[0]).astype(np.int32)

    hough_vis = cv2.cvtColor(hough_input, cv2.COLOR_GRAY2BGR)
    overlay = frame.copy()
    if circles is not None:
        for x, y, radius in circles:
            for img in (hough_vis, overlay):
                cv2.circle(img, (x, y), radius, CIRCLE_COLOR, 2)
                cv2.drawMarker(img, (x, y), CROSS_COLOR, cv2.MARKER_CROSS, 10, 2)

    tiles = {
        "sobel": sobel_combined,
        "binary": cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
        "morph": cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR),
        "hough": hough_vis,
        "overlay": overlay,
    }
    return tiles, circles


def _compose(tiles, elapsed_ms):
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
    canvas[0:PANEL_H, 0:PANEL_W] = tiles["sobel"]
    canvas[0:PANEL_H, PANEL_W:2 * PANEL_W] = tiles["binary"]
    canvas[PANEL_H:2 * PANEL_H, 0:PANEL_W] = tiles["morph"]
    canvas[PANEL_H:2 * PANEL_H, PANEL_W:2 * PANEL_W] = tiles["hough"]
    canvas[2 * PANEL_H:3 * PANEL_H, 0:PANEL_W] = tiles["overlay"]

    x = PANEL_W
    y0 = 2 * PANEL_H + 20
    cv2.putText(canvas, "time:%dms" % int(round(elapsed_ms)), (x, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(canvas, "fps:%.4f" % (1000.0 / max(elapsed_ms, 0.001)), (x, y0 + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    return canvas


def process(frame_bgr):
    """跑完整流水线, 返回 (canvas_bgr, circles, elapsed_ms).

    canvas_bgr: 640x720x3 uint8 调试图 (5 格)
    circles:    (N, 3) int32 [x, y, radius], 没检测到则为 None
    elapsed_ms: 算法耗时毫秒 (不含拼图/编码)
    """
    t0 = time.perf_counter()
    frame = _prepare(frame_bgr)
    tiles, circles = _detect(frame)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return _compose(tiles, elapsed_ms), circles, elapsed_ms


# ---------------- 离线自测 ----------------
def synthetic_frame():
    """灰底 + 两个亮圆环 + 少量噪声, 方便无摄像头时自测."""
    frame = np.full((PANEL_H, PANEL_W, 3), 40, np.uint8)
    cv2.circle(frame, (PANEL_W // 2, PANEL_H // 2), 30, (255, 255, 255), 3)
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

    assert canvas.shape == (CANVAS_H, CANVAS_W, 3), canvas.shape
    assert canvas.dtype == np.uint8, canvas.dtype
    # 尺寸鲁棒性: 大图也要能归一化后正常出图
    big = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
    big_canvas, _, _ = process(big)
    assert big_canvas.shape == (CANVAS_H, CANVAS_W, 3), big_canvas.shape

    print("输入尺寸   : %sx%s" % (frame.shape[1], frame.shape[0]))
    print("画布       : %s %s" % (canvas.shape, canvas.dtype))
    print("圆数量     : %d" % (0 if circles is None else len(circles)))
    print("平均耗时   : %.1f ms (%.1f fps, 不含编码)" % (avg_ms, 1000.0 / max(avg_ms, 0.001)))
    cv2.imwrite(args.out, canvas)
    print("拼图已保存 : %s" % args.out)


if __name__ == "__main__":
    main()
