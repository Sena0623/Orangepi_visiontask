"""比赛地图的 5×5 格点，与电脑端 route_sim 的几何保持一致。

坐标单位 mm，本地绘制和触摸仍使用。发给 32 位端的障碍只发送格子编号（1..21）：
按 node_ids() 的顺序编号，行优先，R1 → R5，每行 C1 → C5，去掉四个洞。
本模块不做路径规划；堵路判断在 32 位端完成。
"""
from __future__ import annotations

AXIS_MM = (275.0, 737.5, 1200.0, 1662.5, 2125.0)
HOLE_IDS = frozenset({"C2-R2", "C4-R2", "C2-R4", "C4-R4"})
ROAD_WIDTH_MM = 550.0
MAP_SIZE_MM = 2400.0
# 地图绘制的原点标记在右下角 (ORIGIN_X_MM, 0)，仅用于显示。
ORIGIN_X_MM = MAP_SIZE_MM

MANUAL_PLAN_ZONE = 2  # 默认启停区；路径规划页可切换为 1，并随 0x05 帧一起发送。
START_ZONES = (1, 2)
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


def zone_for_node(node_id: str) -> int | None:
    """启停区接入格对应的启停区编号（1 或 2）；其它格点返回 None。"""

    for zone, zone_node in START_ZONE_NODE_IDS.items():
        if zone_node == node_id:
            return zone
    return None


def protected_node_ids(zone: int = MANUAL_PLAN_ZONE) -> frozenset[str]:
    """站点格点，以及两个启停区接入格，都不能设置障碍。

    与 route_sim.geometry.protected_node_ids 和固件 route_node_is_protected 一致：
    全局禁行与当前选哪个启停区无关，所以两个接入格都保护。zone 参数保留以便调用方不变。
    """

    del zone  # 保护集合与启停区无关（全局禁行）
    return FIXED_STATION_NODE_IDS | frozenset(START_ZONE_NODE_IDS.values())


def selectable_node_ids(zone: int = MANUAL_PLAN_ZONE) -> list[str]:
    protected = protected_node_ids(zone)
    return [node_id for node_id in node_ids() if node_id not in protected]


def nearest_node_id(x_mm: float, y_mm: float) -> str | None:
    """离触点最近的格点；超过半个道路宽度的触点不响应。"""

    best = min(node_ids(), key=lambda node_id: _distance_sq(node_xy(node_id), (x_mm, y_mm)))
    if _distance_sq(node_xy(best), (x_mm, y_mm)) <= (ROAD_WIDTH_MM / 2) ** 2:
        return best
    return None


def cell_number(node_id: str) -> int:
    """格子编号 1..21：node_ids() 中的位置加 1。不存在的格子抛 ValueError。"""

    try:
        return CELL_NUMBERS[node_id]
    except KeyError as error:
        raise ValueError("unknown grid cell: %s" % node_id) from error


def wire_cells(obstacle_ids: list[str] | tuple[str, ...]) -> list[int]:
    """发给 32 位端的障碍：格子编号列表。"""

    return [cell_number(node_id) for node_id in obstacle_ids]


def parse_node_id(node_id: str) -> tuple[int, int]:
    col_part, row_part = node_id.split("-")
    return int(col_part[1:]), int(row_part[1:])


def _distance_sq(first: tuple[float, float], second: tuple[float, float]) -> float:
    return (first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2


CELL_NUMBERS: dict[str, int] = {node_id: index + 1 for index, node_id in enumerate(node_ids())}
CELL_COUNT = len(CELL_NUMBERS)
