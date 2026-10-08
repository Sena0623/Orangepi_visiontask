"""Reference-compatible single ring-center detector for Orange Pi."""
import logging
import math
import time

import cv2
import numpy as np

import runtime_config

log = logging.getLogger("detector")

PANEL_W, PANEL_H = 320, 240
CANVAS_W, CANVAS_H = 640, 720
FULL_FRAME_ROI = (0, 0, PANEL_W, PANEL_H)
BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150
_size_warned = False


def _param(name, default):
    return getattr(runtime_config, name, default)


def _prepare(frame):
    global _size_warned
    if frame is None:
        raise ValueError("frame is None")
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim != 3:
        raise ValueError("frame must be a 2D or 3D image")
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    height, width = frame.shape[:2]
    if (width, height) != (PANEL_W, PANEL_H):
        if not _size_warned:
            log.warning("输入尺寸 %sx%s != %sx%s, 已归一化到 %sx%s", width, height, PANEL_W, PANEL_H)
            _size_warned = True
        interpolation = cv2.INTER_AREA if width > PANEL_W or height > PANEL_H else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (PANEL_W, PANEL_H), interpolation=interpolation)
    return frame


def _ellipse_json(ellipse):
    (center_x, center_y), (axis_a, axis_b), angle = ellipse
    return [[round(float(center_x), 2), round(float(center_y), 2)],
            [round(float(axis_a), 2), round(float(axis_b), 2)],
            round(float(angle), 2)]


def _find_innermost(gray):
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    edges = cv2.Canny(blurred, CANNY_LOW, CANNY_HIGH)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(_param("RING_CONTOUR_MIN_AREA", 500))
    max_area = float(_param("RING_CONTOUR_MAX_AREA", 30000))
    min_circularity = float(_param("RING_CONTOUR_MIN_CIRCULARITY", 0.65))
    min_axis_ratio = float(_param("RING_CONTOUR_MIN_AXIS_RATIO", 0.55))
    tolerance_squared = float(_param("RING_CONCENTRIC_CENTER_TOLERANCE", 12)) ** 2
    candidates = []
    for contour in contours:
        if len(contour) < 5:
            continue
        area = abs(float(cv2.contourArea(contour)))
        if area < min_area or area > max_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = 4.0 * math.pi * area / (perimeter * perimeter)
        if circularity < min_circularity:
            continue
        ellipse = cv2.fitEllipse(contour)
        (center_x, center_y), (axis_a, axis_b), _ = ellipse
        major_axis = max(float(axis_a), float(axis_b))
        if major_axis <= 0 or min(axis_a, axis_b) / major_axis < min_axis_ratio:
            continue
        candidates.append({
            "ellipse": ellipse,
            "center": (int(center_x), int(center_y)),
            "major_axis": major_axis,
        })
    best_group = []
    best_score = (0, 0.0)
    for anchor in candidates:
        group = [candidate for candidate in candidates if
                 (candidate["center"][0] - anchor["center"][0]) ** 2 +
                 (candidate["center"][1] - anchor["center"][1]) ** 2 <= tolerance_squared]
        score = (len(group), max(candidate["major_axis"] for candidate in group))
        if score > best_score:
            best_group = group
            best_score = score
    selected = None
    if len(best_group) >= 2:
        selected = min(best_group, key=lambda candidate: candidate["major_axis"])
    elif len(candidates) == 1:
        selected = candidates[0]
    return selected, candidates, best_group, edges


def _draw_overlay(gray, candidates):
    overlay = gray.copy()
    if not candidates:
        cv2.putText(overlay, "NO_CIRCLE", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
        return overlay
    # 不按目标/位置/面积再筛选：所有满足几何条件的候选圆环全部显示。
    for index, candidate in enumerate(candidates, 1):
        ellipse = candidate["ellipse"]
        center_x, center_y = candidate["center"]
        cv2.ellipse(overlay, ellipse, 255, 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, (center_x, center_y), 255, cv2.MARKER_CROSS, 14, 2)
        cv2.putText(overlay, "R%d %d,%d" % (index, center_x, center_y),
                    (center_x + 8, max(15, center_y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 255, 1, cv2.LINE_AA)
    return overlay


def _compose_canvas(frame, gray, edges, overlay, elapsed_ms, candidate_count, group_support):
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
    canvas[0:PANEL_H, 0:PANEL_W] = gray_bgr
    canvas[0:PANEL_H, PANEL_W:2 * PANEL_W] = edges_bgr
    canvas[PANEL_H:2 * PANEL_H, 0:PANEL_W] = overlay_bgr
    canvas[PANEL_H:2 * PANEL_H, PANEL_W:2 * PANEL_W] = overlay_bgr
    canvas[2 * PANEL_H:3 * PANEL_H, 0:PANEL_W] = frame
    canvas[2 * PANEL_H:3 * PANEL_H, PANEL_W:2 * PANEL_W] = overlay_bgr
    x0, y0 = PANEL_W, 2 * PANEL_H + 20
    cv2.putText(canvas, "CONTOUR_REFERENCE", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(canvas, "candidates:%d group:%d time:%dms" % (candidate_count, group_support, round(elapsed_ms)),
                (x0, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return canvas


def process(frame_bgr):
    started = time.perf_counter()
    frame = _prepare(frame_bgr)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    selected, candidates, best_group, edges = _find_innermost(gray)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    # selected/best_group 仅保留兼容旧状态字段；显示和输出均使用全部候选。
    canvas = _compose_canvas(frame, gray, edges, _draw_overlay(gray, candidates), elapsed_ms,
                             len(candidates), len(candidates))
    if not candidates:
        detection = {
            "status": "NO_CIRCLE", "detector": "CONTOUR_REFERENCE",
            "center": None, "centers": [], "ellipse": None, "ellipses": [], "circle": None, "circles": [],
            "candidate_count": 0, "group_support": 0,
            "roi": list(FULL_FRAME_ROI),
        }
    else:
        centers = [list(candidate["center"]) for candidate in candidates]
        ellipses = [_ellipse_json(candidate["ellipse"]) for candidate in candidates]
        circles = []
        for candidate in candidates:
            ellipse = candidate["ellipse"]
            center_x, center_y = candidate["center"]
            radius_like = min(float(ellipse[1][0]), float(ellipse[1][1])) / 2.0
            circles.append([center_x, center_y, radius_like])
        detection = {
            "status": "DETECTED", "detector": "CONTOUR_REFERENCE",
            # 兼容旧客户端：center/ellipse/circle 保留第一个候选；新客户端用复数列表。
            "center": centers[0], "centers": centers, "ellipse": ellipses[0], "ellipses": ellipses,
            "circle": circles[0], "circles": circles,
            "candidate_count": len(candidates), "group_support": len(candidates),
            "roi": list(FULL_FRAME_ROI),
        }
    return canvas, detection, elapsed_ms

