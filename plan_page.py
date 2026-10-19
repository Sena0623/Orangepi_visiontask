"""路径规划页：触摸设置障碍。页面只显示状态，不直接发送串口。

进入本页的条件是控制器处于手动规划状态（0x05）。每次障碍改动先保存到控制器，
再调用 on_change（窗口选择 0x05 状态），由状态给定后发送。规划不在香橙派上执行。
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import route_grid
import runtime_config
from state_machine import StateError

_BACKGROUND = QColor("#05080a")
_FIELD = QColor("#1b252d")
_ROAD = QColor("#2b3945")
_NODE = QColor("#8b98a7")
_OBSTACLE = QColor("#b3413f")
_STATION = QColor("#ffd166")
_START = QColor("#2ec4c7")
_STATION_LABELS = {
    "C5-R1": "启停区2",
    "C5-R3": "扫码",
    "C1-R3": "暂存",
    "C3-R5": "原料",
    "C3-R1": "粗加工",
}


class GridMapWidget(QWidget):
    """800×480 中的 2400 mm 比赛地图，点击格点切换障碍。"""

    def __init__(self, on_tap, parent: QWidget | None = None):
        super().__init__(parent)
        self._on_tap = on_tap
        self.obstacles: tuple[str, ...] = ()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def _transform(self) -> tuple[float, float, float]:
        side = min(self.width(), self.height()) - 16
        origin_x = (self.width() - side) / 2
        origin_y = (self.height() - side) / 2
        return side / route_grid.MAP_SIZE_MM, origin_x, origin_y

    def _to_screen(self, x_mm: float, y_mm: float) -> QPointF:
        scale, origin_x, origin_y = self._transform()
        return QPointF(origin_x + x_mm * scale, origin_y + (route_grid.MAP_SIZE_MM - y_mm) * scale)

    def _to_world(self, px: float, py: float) -> tuple[float, float]:
        scale, origin_x, origin_y = self._transform()
        return (px - origin_x) / scale, route_grid.MAP_SIZE_MM - (py - origin_y) / scale

    def mousePressEvent(self, event):
        node_id = route_grid.nearest_node_id(*self._to_world(event.position().x(), event.position().y()))
        if node_id is not None:
            self._on_tap(node_id)

    def paintEvent(self, event):
        scale, _, _ = self._transform()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), _BACKGROUND)
        painter.fillRect(
            QRectF(self._to_screen(0, route_grid.MAP_SIZE_MM), self._to_screen(route_grid.MAP_SIZE_MM, 0)),
            _FIELD,
        )
        self._draw_roads(painter, scale)
        self._draw_nodes(painter)
        self._draw_obstacles(painter, scale)
        painter.end()

    def _draw_roads(self, painter: QPainter, scale: float):
        pen = QPen(_ROAD, route_grid.ROAD_WIDTH_MM * scale)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        existing = set(route_grid.node_ids())
        for node_id in route_grid.node_ids():
            col, row = route_grid.parse_node_id(node_id)
            for neighbour in (f"C{col + 1}-R{row}", f"C{col}-R{row + 1}"):
                if neighbour in existing:
                    first = self._to_screen(*route_grid.node_xy(node_id))
                    second = self._to_screen(*route_grid.node_xy(neighbour))
                    painter.drawLine(first, second)

    def _draw_nodes(self, painter: QPainter):
        font = QFont()
        font.setPixelSize(12)
        painter.setFont(font)
        for node_id in route_grid.node_ids():
            centre = self._to_screen(*route_grid.node_xy(node_id))
            if node_id == route_grid.START_ZONE_NODE_IDS[route_grid.MANUAL_PLAN_ZONE]:
                painter.setPen(QPen(_START, 2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(centre, 11, 11)
            painter.setPen(QPen(_NODE, 1))
            painter.setBrush(_NODE)
            painter.drawEllipse(centre, 3, 3)
            label = _STATION_LABELS.get(node_id)
            if label:
                painter.setPen(_STATION)
                painter.drawText(centre + QPointF(12, -8), label)

    def _draw_obstacles(self, painter: QPainter, scale: float):
        side = route_grid.ROAD_WIDTH_MM * 0.7 * scale
        painter.setPen(QPen(_OBSTACLE, 1))
        painter.setBrush(_OBSTACLE)
        for node_id in self.obstacles:
            centre = self._to_screen(*route_grid.node_xy(node_id))
            painter.drawRect(QRectF(centre.x() - side / 2, centre.y() - side / 2, side, side))


class PlanPage(QWidget):
    """手动规划页。障碍的真实值保存在控制器中，本页只保存撤销历史和提示文字。"""

    def __init__(self, controller, on_change, on_back, parent: QWidget | None = None):
        super().__init__(parent)
        self._controller = controller
        self._on_change = on_change
        self._on_back = on_back
        self._history: list[tuple[str, ...]] = []
        self._message = "点击格点设置障碍"
        self._map = GridMapWidget(self._tap, self)
        self._build_ui()
        self.refresh(self._controller.status())

    def _build_ui(self):
        self._count_label = QLabel(objectName="status")
        self._zone_label = QLabel(
            f"启停区 {route_grid.MANUAL_PLAN_ZONE}（固定，不单独发送）", objectName="status"
        )
        self._status = QLabel(objectName="status")
        self._status.setWordWrap(True)
        self._status.setMinimumHeight(64)
        self._status.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        self._manual_button = QPushButton("手动规划")
        self._manual_button.setCheckable(True)
        self._manual_button.setChecked(True)
        self._auto_button = QPushButton("自动观察（待开发）")
        self._auto_button.setEnabled(False)

        self._undo_button = QPushButton("撤销")
        self._clear_button = QPushButton("清空")
        self._undo_button.clicked.connect(self._undo)
        self._clear_button.clicked.connect(self._clear)
        back_button = QPushButton("返回调试")
        back_button.clicked.connect(self._on_back)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self._manual_button, 1)
        mode_row.addWidget(self._auto_button, 1)

        edit_row = QHBoxLayout()
        edit_row.addWidget(self._undo_button, 1)
        edit_row.addWidget(self._clear_button, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        side.addWidget(QLabel("路径规划", objectName="title"))
        side.addLayout(mode_row)
        side.addWidget(self._zone_label)
        side.addWidget(self._count_label)
        side.addLayout(edit_row)
        side.addWidget(back_button)
        side.addWidget(self._status, 1)

        side_widget = QWidget(self)
        side_widget.setLayout(side)
        side_widget.setFixedWidth(260)

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)
        root.addWidget(self._map, 1)
        root.addWidget(side_widget)

    def _current(self) -> tuple[str, ...]:
        return self._controller.get_manual_obstacles()

    def _tap(self, node_id: str):
        if node_id in route_grid.protected_node_ids():
            self._message = f"{node_id} 是站点或接入格，不能设置障碍"
            self.refresh(self._controller.status())
            return
        current = self._current()
        if node_id in current:
            new = tuple(item for item in current if item != node_id)
            message = f"已取消 {node_id}"
        elif len(current) >= runtime_config.MANUAL_PLAN_MAX_OBSTACLES:
            self._message = f"障碍已达上限 {runtime_config.MANUAL_PLAN_MAX_OBSTACLES} 个"
            self.refresh(self._controller.status())
            return
        else:
            new = current + (node_id,)
            message = f"已设置 {node_id}"
        self._apply(new, message, keep_history=True)

    def _undo(self):
        if self._history:
            self._apply(self._history.pop(), "已撤销上一次障碍修改", keep_history=False)

    def _clear(self):
        if self._current():
            self._apply((), "已清空障碍", keep_history=True)

    def _apply(self, new: tuple[str, ...], message: str, keep_history: bool):
        """保存障碍到控制器，再选择手动规划状态，由状态完成发送。"""
        previous = self._current()
        try:
            self._controller.set_manual_obstacles(new)
        except StateError as exc:
            self._message = str(exc)
            self.refresh(self._controller.status())
            return
        if keep_history:
            self._history.append(previous)
        self._message = message
        self._on_change()
        self.refresh(self._controller.status())

    def refresh(self, status: dict):
        """按控制器状态刷新地图、计数和提示。错误优先显示，否则显示最近一次操作的提示。"""
        obstacles = tuple(status.get("manual_obstacles", ()))
        self._map.obstacles = obstacles
        self._map.update()
        self._count_label.setText(
            f"障碍：{len(obstacles)} / {runtime_config.MANUAL_PLAN_MAX_OBSTACLES}"
        )
        self._undo_button.setEnabled(bool(self._history))
        self._clear_button.setEnabled(bool(obstacles))
        error = status.get("error") or ""
        self._status.setText(f"发送失败：{error}" if error else self._message)
