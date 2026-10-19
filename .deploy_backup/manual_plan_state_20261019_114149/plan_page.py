"""路径规划页：触摸设置障碍，把障碍坐标交给 32 位端。规划不在香橙派上执行。

本页是调试页的子页面，只能由调试页侧边按钮进入，不参与长按切换。
模式条中“自动观察”暂未实现，按钮保持禁用。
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
    """手动规划的侧栏和地图；障碍坐标通过 send_plan 交给串口层。"""

    def __init__(self, send_plan, back, parent: QWidget | None = None):
        super().__init__(parent)
        self._send_plan = send_plan
        self._history: list[tuple[str, ...]] = []
        self._obstacles: tuple[str, ...] = ()
        self._map = GridMapWidget(self._tap, self)
        self._build_ui(back)
        self._refresh()

    def _build_ui(self, back):
        self._count_label = QLabel(objectName="status")
        self._zone_label = QLabel(
            f"启停区 {route_grid.MANUAL_PLAN_ZONE}（固定，不发送）", objectName="status"
        )
        self._status = QLabel("点击格点设置障碍", objectName="status")
        self._status.setWordWrap(True)
        self._status.setMinimumHeight(64)
        self._status.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        self._manual_button = QPushButton("手动规划")
        self._manual_button.setCheckable(True)
        self._manual_button.setChecked(True)
        self._auto_button = QPushButton("自动观察（待开发）")
        self._auto_button.setEnabled(False)

        undo = QPushButton("撤销")
        clear = QPushButton("清空")
        undo.clicked.connect(self._undo)
        clear.clicked.connect(self._clear)
        self._undo_button = undo
        self._clear_button = clear

        send = QPushButton("发送规划")
        send.clicked.connect(self._send)
        back_button = QPushButton("返回调试")
        back_button.clicked.connect(back)

        mode_row = QHBoxLayout()
        mode_row.addWidget(self._manual_button, 1)
        mode_row.addWidget(self._auto_button, 1)

        edit_row = QHBoxLayout()
        edit_row.addWidget(undo, 1)
        edit_row.addWidget(clear, 1)

        action_row = QHBoxLayout()
        action_row.addWidget(send, 1)
        action_row.addWidget(back_button, 1)

        side = QVBoxLayout()
        side.setSpacing(8)
        side.addWidget(QLabel("路径规划", objectName="title"))
        side.addLayout(mode_row)
        side.addWidget(self._zone_label)
        side.addWidget(self._count_label)
        side.addLayout(edit_row)
        side.addLayout(action_row)
        side.addWidget(self._status, 1)

        side_widget = QWidget(self)
        side_widget.setLayout(side)
        side_widget.setFixedWidth(260)

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)
        root.addWidget(self._map, 1)
        root.addWidget(side_widget)

    @property
    def obstacles(self) -> tuple[str, ...]:
        return self._obstacles

    def _tap(self, node_id: str):
        if node_id in route_grid.protected_node_ids():
            self._status.setText(f"{node_id} 是站点或接入格，不能设置障碍")
            return
        if node_id in self._obstacles:
            new = tuple(item for item in self._obstacles if item != node_id)
        elif len(self._obstacles) >= runtime_config.MANUAL_PLAN_MAX_OBSTACLES:
            self._status.setText(f"障碍已达上限 {runtime_config.MANUAL_PLAN_MAX_OBSTACLES} 个")
            return
        else:
            new = self._obstacles + (node_id,)
        self._commit(new, f"已{'取消' if len(new) < len(self._obstacles) else '设置'} {node_id}")

    def _undo(self):
        if self._history:
            self._obstacles = self._history.pop()
            self._refresh()
            self._status.setText("已撤销上一次障碍修改")

    def _clear(self):
        if self._obstacles:
            self._commit((), "已清空障碍")

    def _commit(self, new: tuple[str, ...], message: str):
        self._history.append(self._obstacles)
        self._obstacles = new
        self._refresh()
        self._status.setText(message)

    def _send(self):
        points = route_grid.wire_obstacles(self._obstacles)
        self._status.setText(self._send_plan(points))

    def show_response(self, response: dict):
        self._status.setText(f"32 位端应答：任务 0x{response['task']:02X}，状态 {response['status']}")

    def _refresh(self):
        self._map.obstacles = self._obstacles
        self._map.update()
        self._count_label.setText(
            f"障碍：{len(self._obstacles)} / {runtime_config.MANUAL_PLAN_MAX_OBSTACLES}"
        )
        self._undo_button.setEnabled(bool(self._history))
        self._clear_button.setEnabled(bool(self._obstacles))

