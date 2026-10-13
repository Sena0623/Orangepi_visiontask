"""Ring detection: one API, contour/Hough algorithms, native input coordinates.

process(frame[, method]) -> (2W x 2H debug canvas, detection dict, milliseconds).
No algorithm resizes the input. All pixel thresholds live in runtime_config.
"""
import math
import time

import cv2
import numpy as np

import runtime_config as cfg


def _prepare(frame):
    if frame is None:
        raise ValueError("frame is None")
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim != 3:
        raise ValueError("frame must be a gray, BGR or BGRA image")
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    if frame.shape[2] != 3:
        raise ValueError("frame must have 3 or 4 channels")
    return frame


def _ellipse_json(ellipse):
    (x, y), (a, b), angle = ellipse
    return [[round(float(x), 2), round(float(y), 2)],
            [round(float(a), 2), round(float(b), 2)], round(float(angle), 2)]


def _result(frame, method, circles, ellipses):
    """Both algorithms expose the same JSON-safe, current-frame contract."""
    height, width = frame.shape[:2]
    centers = [circle[:2] for circle in circles]
    count = len(circles)
    return {
        "status": "DETECTED" if count else "NO_CIRCLE", "detector": method,
        "center": centers[0] if count else None, "centers": centers,
        "circle": circles[0] if count else None, "circles": circles,
        "ellipse": ellipses[0] if ellipses else None, "ellipses": ellipses,
        "candidate_count": count, "group_support": count,
        "roi": [0, 0, width, height],
    }


def _compose(frame, tiles):
    """Compose the four ring diagnostics tiles as a 2x2 grid."""
    if len(tiles) != 4:
        raise ValueError("ring debug canvas requires exactly four tiles")
    height, width = frame.shape[:2]
    canvas = np.zeros((2 * height, 2 * width, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        if tile.ndim == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        y, x = (index // 2) * height, (index % 2) * width
        canvas[y:y + height, x:x + width] = tile
    return canvas


def process_contour(frame):
    """Canny -> contour geometry -> fitEllipse; draw every qualifying contour."""
    started = time.perf_counter()
    frame = _prepare(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, cfg.RING_CONTOUR_BLUR_KERNEL, 0)
    edges = cv2.Canny(blurred, cfg.RING_CONTOUR_CANNY_LOW, cfg.RING_CONTOUR_CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        if len(contour) < 5:
            continue
        area = abs(float(cv2.contourArea(contour)))
        if not cfg.RING_CONTOUR_MIN_AREA <= area <= cfg.RING_CONTOUR_MAX_AREA:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        if 4.0 * math.pi * area / (perimeter * perimeter) < cfg.RING_CONTOUR_MIN_CIRCULARITY:
            continue
        ellipse = cv2.fitEllipse(contour)
        (x, y), (a, b), _ = ellipse
        major = max(float(a), float(b))
        if major <= 0 or min(a, b) / major < cfg.RING_CONTOUR_MIN_AXIS_RATIO:
            continue
        candidates.append((ellipse, [int(x), int(y)]))

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    overlay = gray.copy()
    if not candidates:
        cv2.putText(overlay, "NO_CIRCLE", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, 255, 1, cv2.LINE_AA)
    for index, (ellipse, center) in enumerate(candidates, 1):
        x, y = center
        cv2.ellipse(overlay, ellipse, 255, 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, (x, y), 255, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(overlay, "R%d %d,%d" % (index, x, y),
                    (x + 8, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, 255, 1, cv2.LINE_AA)
    canvas = _compose(frame, [frame, gray, edges, overlay])
    height, width = frame.shape[:2]
    cv2.putText(canvas, "ORIGINAL", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GRAY", (width + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "EDGES", (8, height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "CONTOUR_REFERENCE candidates:%d time:%dms"
                % (len(candidates), round(elapsed_ms)),
                (width + 8, height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (0, 255, 255), 1, cv2.LINE_AA)
    circles = [[*center, min(float(e[1][0]), float(e[1][1])) / 2.0]
               for e, center in candidates]
    ellipses = [_ellipse_json(e) for e, _ in candidates]
    return canvas, _result(frame, "CONTOUR_REFERENCE", circles, ellipses), elapsed_ms


def process_hough(frame):
    """Original Sobel -> OTSU -> morphology -> HoughCircles, without resizing."""
    started = time.perf_counter()
    frame = _prepare(frame)
    sx = cv2.convertScaleAbs(cv2.Sobel(frame, cv2.CV_16S, 1, 0))
    sy = cv2.convertScaleAbs(cv2.Sobel(frame, cv2.CV_16S, 0, 1))
    sobel = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
    gray = cv2.cvtColor(sobel, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    kernel = np.ones(cfg.RING_HOUGH_KERNEL_SIZE, np.uint8)
    morph = binary
    operations = {"dilate": cv2.dilate, "erode": cv2.erode}
    for op in cfg.RING_HOUGH_MORPH_OPS:
        morph = operations[op](morph, kernel, iterations=1)
    hough_input = cv2.GaussianBlur(morph, cfg.RING_HOUGH_BLUR_KERNEL,
                                  cfg.RING_HOUGH_BLUR_SIGMA)
    raw_circles = cv2.HoughCircles(
        hough_input, cv2.HOUGH_GRADIENT,
        dp=cfg.RING_HOUGH_DP, minDist=cfg.RING_HOUGH_MIN_DIST,
        param1=cfg.RING_HOUGH_PARAM1, param2=cfg.RING_HOUGH_PARAM2,
        minRadius=cfg.RING_HOUGH_MIN_RADIUS, maxRadius=cfg.RING_HOUGH_MAX_RADIUS,
    )
    circles = [] if raw_circles is None else np.round(raw_circles[0]).astype(np.int32).tolist()
    hough_vis = cv2.cvtColor(hough_input, cv2.COLOR_GRAY2BGR)
    overlay = frame.copy()
    for x, y, radius in circles:
        for tile in (hough_vis, overlay):
            cv2.circle(tile, (x, y), radius, (0, 0, 255), 2)
            cv2.drawMarker(tile, (x, y), (255, 0, 0), cv2.MARKER_CROSS, 10, 2)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    canvas = _compose(frame, [frame, sobel, morph, overlay])
    height, width = frame.shape[:2]
    cv2.putText(canvas, "ORIGINAL", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "SOBEL", (width + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "MORPHOLOGY", (8, height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "HOUGH time:%dms" % round(elapsed_ms),
                (width + 8, height + 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas, _result(frame, "HOUGH_CIRCLES", circles, []), elapsed_ms


def process(frame, method=None):
    """The only algorithm selection point used by the ring pipeline."""
    method = cfg.RING_DETECTOR_METHOD if method is None else method
    if method == "contour":
        return process_contour(frame)
    if method == "hough":
        return process_hough(frame)
    raise ValueError("Unknown ring detector %r; use 'contour' or 'hough'" % method)
