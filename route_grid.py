"""比赛地图的 5×5 格点，与电脑端 route_sim 的几何保持一致。

坐标单位 mm。发送给 32 位端时原点在地图右下角：x' = x − 2400，y' = y，取整数 mm。
本模块不做路径规划；堵路判断在 32 位端完成。
"""
from __future__ import annotations

import math

AXIS_MM = (275.0, 737.5, 1200.0, 1662.5, 2125.0)
HOLE_IDS = frozenset({"C2-R2", "C4-R2", "C2-R4", "C4-R4"})
ROAD_WIDTH_MM = 550.0
MAP_SIZE_MM = 2400.0
# 发送坐标的原点在地图右下角 (ORIGIN_X_MM, 0)，x、y 正方向不变。
ORIGIN_X_MM = MAP_SIZE_MM

MANUAL_PLAN_ZONE = 2
START_ZONE_NODE_IDS = {1: "C5-R5", 2: "C5-R1"}
STATION_NODE_IDS = {
    "scan": "C5-R3",
    "storage": "C1-R3",
    "material": "C3-R5",
    "work": "C3-R1",
}
FIXED_STATION_NODE_IDS = frozenset(STATION_NODE_IDS.values())


def node_ids() -> list[str]:
    """除去四个洞以外的全部格点，按行排列。"""

    nodes = []
    for row in range(1, 6):
        for col in range(1, 6):
            node_id = f"C{col}-R{row}"
            if node_id not in HOLE_IDS:
                nodes.append(node_id)
    return nodes


def node_xy(node_id: str) -> tuple[float, float]:
    col, row = parse_node_id(node_id)
    return AXIS_MM[col - 1], AXIS_MM[row - 1]


def protected_node_ids(zone: int = MANUAL_PLAN_ZONE) -> frozenset[str]:
    """站点格点和所选启停区接入格，不能设置障碍。"""

    return FIXED_STATION_NODE_IDS | {START_ZONE_NODE_IDS[zone]}


def selectable_node_ids(zone: int = MANUAL_PLAN_ZONE) -> list[str]:
    protected = protected_node_ids(zone)
    return [node_id for node_id in node_ids() if node_id not in protected]


def nearest_node_id(x_mm: float, y_mm: float) -> str | None:
    """离触点最近的格点；超过半个道路宽度的触点不响应。"""

    best = min(node_ids(), key=lambda node_id: _distance_sq(node_xy(node_id), (x_mm, y_mm)))
    if _distance_sq(node_xy(best), (x_mm, y_mm)) <= (ROAD_WIDTH_MM / 2) ** 2:
        return best
    return None


def to_wire_mm(value: float) -> int:
    """四舍五入到整数 mm（半数向上取整）。round() 对 .5 采用银行家舍入，这里不用。"""

    return int(math.floor(value + 0.5))


def wire_obstacles(obstacle_ids: list[str] | tuple[str, ...]) -> list[tuple[int, int]]:
    """以右下角为原点的发送坐标：x' = x − 2400，y' = y。"""

    points = []
    for node_id in obstacle_ids:
        x_mm, y_mm = node_xy(node_id)
        points.append((to_wire_mm(x_mm - ORIGIN_X_MM), to_wire_mm(y_mm)))
    return points


def parse_node_id(node_id: str) -> tuple[int, int]:
    col_part, row_part = node_id.split("-")
    return int(col_part[1:]), int(row_part[1:])


def _distance_sq(first: tuple[float, float], second: tuple[float, float]) -> float:
    return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2
