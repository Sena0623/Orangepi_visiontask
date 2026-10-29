"""原生 800x480 触摸界面：默认扫码显示，任意位置长按切换调试界面。"""
from __future__ import annotations

import logging
from PySide6.QtCore import QEvent, QPoint, QRect, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QMouseEvent, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import runtime_config
from plan_page import PlanPage
from serial_responder import CONTINUOUS, MANUAL, REQUEST

log = logging.getLogger("qt_window")

SCAN_MODE = "scan"
DEBUG_MODE = "debug"
# 圆环状态的两种显示：轮廓四宫格（原圆环按钮）与数字 YOLO 画面（第六个按钮）。只影响显示，不影响流水线。
RING_VIEW_CONTOUR = "contour"
RING_VIEW_DIGIT = "digit"
DIGIT_BUTTON_KEY = "digit"
SCAN_FONT_MAX_PX = 320
SCAN_FONT_MIN_PX = 24
SCAN_TEXT_FLAGS = int(
    Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextWrapAnywhere
)


class ScanPage(QWidget):
    """White full-screen page that shows only the latest decoded text."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("scanPage")
        self._text = ""

    def text(self) -> str:
        return self._text

    def set_text(self, text: str):
        if text == self._text:
            return
        self._text = text
        self.update()

    def clear_text(self):
        self.set_text("")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#ffffff"))
        if self._text:
            rect = self.rect().adjusted(16, 16, -16, -16)
            font, text = self._fit_text(rect)
            painter.setFont(font)
            painter.setPen(QColor("#000000"))
            painter.drawText(rect, SCAN_TEXT_FLAGS, text)
        painter.end()

    def _fit_text(self, rect: QRect) -> tuple[QFont, str]:
        font = QFont()
        for size in range(SCAN_FONT_MAX_PX, SCAN_FONT_MIN_PX - 1, -4):
            font.setPixelSize(size)
            if self._fits(font, rect, self._text):
                return font, self._text

        font.setPixelSize(SCAN_FONT_MIN_PX)
        low, high = 0, len(self._text)
        while low < high:
            middle = (low + high + 1) // 2
            if self._fits(font, rect, self._text[:middle] + "…"):
                low = middle
            else:
                high = middle - 1
        return font, self._text[:low] + "…"

    @staticmethod
    def _fits(font: QFont, rect: QRect, text: str) -> bool:
        bounds = QFontMetrics(font).boundingRect(rect, SCAN_TEXT_FLAGS, text)
        return bounds.width() <= rect.width() and bounds.height() <= rect.height()


class QtVisionWindow(QMainWindow):
    """Scan-first touch window; a 1.5 s long press toggles the debug controls."""

    STATES = (
        (runtime_config.STATE_RING, "圆环识别", "Ring"),
        (runtime_config.STATE_QR, "二维码识别", "QR"),
        (runtime_config.STATE_COLOR, "颜色识别", "Color"),
        (runtime_config.STATE_COLOR_YOLO, "颜色 YOLO", "Color YOLO"),
        (runtime_config.STATE_BLACK_CYLINDER, "黑色圆柱", "Black Cylinder"),
    )

    def __init__(self, controller, parent: QWidget | None = None, mode: str = SCAN_MODE, serial_worker=None):
        super().__init__(parent)
        self.controller = controller
        self._serial_worker = serial_worker
        self._buttons: dict[int | str, QPushButton] = {}
        self._ring_view = RING_VIEW_CONTOUR
        self._mode = mode
        self._press_origin: QPoint | None = None
        self._press_stamp = None
        self._long_fired = False
        self._suppress_click = False
        self._build_ui()

        self._long_press_timer = QTimer(self)
        self._long_press_timer.setSingleShot(True)
        self._long_press_timer.setInterval(int(runtime_config.LONG_PRESS_SECONDS * 1000))
        self._long_press_timer.timeout.connect(self._on_long_press)

        self._timer = QTimer(self)
        self._timer.setInterval(runtime_config.DISPLAY_REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
        QApplication.instance().installEventFilter(self)
        self._stack.setCurrentWidget(self._debug_page if mode == DEBUG_MODE else self._scan_page)
        if mode == SCAN_MODE:
            self._apply_serial_mode(REQUEST, scan_display=True)
        else:
            self._apply_serial_mode(self._serial_mode_for_debug())
        self.refresh()

    def _build_ui(self):
        self.setWindowTitle("香橙派视觉识别终端")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #111820; color: #f2f5f7; }
            QLabel#title { font-size: 22px; font-weight: bold; }
            QLabel#state { color: #8fd3ff; font-size: 15px; }
            QLabel#status { color: #b9c5cc; font-size: 13px; }
            QLabel#error { color: #ff8a8a; font-size: 13px; }
            QFrame#screen { background: #05080a; border: 1px solid #394750; }
            QPushButton {
                background: #26343e; color: #f2f5f7; border: 1px solid #526570;
                border-radius: 7px; min-height: 48px; font-size: 16px;
            }
            QPushButton:pressed { background: #1a252c; }
            QPushButton:checked { background: #1479a8; border: 2px solid #8fd3ff; }
            QPushButton:disabled { color: #687680; }
            """
        )

        self._stack = QStackedWidget(self)
        self._scan_page = ScanPage(self._stack)
        self._debug_page = self._build_debug_page()
        self._plan_page = PlanPage(self.controller, on_back=self._back_to_debug, parent=self._stack)
        self._stack.addWidget(self._scan_page)
        self._stack.addWidget(self._debug_page)
        self._stack.addWidget(self._plan_page)
        self.setCentralWidget(self._stack)

    def _build_debug_page(self) -> QWidget:
        page = QWidget(self._stack)
        root = QVBoxLayout(page)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        header = QHBoxLayout()
        self.title_label = QLabel("视觉识别终端", objectName="title")
        self.state_label = QLabel("状态：--", objectName="state")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.state_label)
        root.addLayout(header)

        self.screen = QLabel("等待识别画面…", objectName="screen")
        self.screen.setFrameShape(QFrame.Shape.StyledPanel)
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Ignore the pixmap's natural sizeHint: otherwise QLabel's pixmap can
        # feed back into the parent layout and grow the fullscreen window.
        self.screen.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        middle = QHBoxLayout()
        middle.setSpacing(8)
        middle.addWidget(self.screen, 1)
        side = QVBoxLayout()
        self.serial_toggle = QPushButton("串口：连续发送", objectName="serialToggle")
        self.serial_toggle.setCheckable(True)
        self.serial_toggle.setFixedWidth(132)
        self.serial_toggle.toggled.connect(self._on_serial_toggled)
        side.addWidget(self.serial_toggle)
        self._plan_button = QPushButton("路径规划", objectName="planButton")
        self._plan_button.setFixedWidth(132)
        self._plan_button.clicked.connect(self._enter_plan_state)
        side.addWidget(self._plan_button)
        side.addStretch(1)
        middle.addLayout(side)
        root.addLayout(middle, 1)

        self.status_label = QLabel("正在初始化…", objectName="status")
        self.status_label.setFixedHeight(20)
        root.addWidget(self.status_label)
        self.error_label = QLabel("", objectName="error")
        self.error_label.setFixedHeight(20)
        root.addWidget(self.error_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        for state, label, _short_name in self.STATES:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.clicked.connect(lambda checked=False, value=state: self._on_state_clicked(value))
            self._buttons[state] = button
            buttons.addWidget(button, 1)
        digit_button = QPushButton("数字 YOLO")
        digit_button.setCheckable(True)
        digit_button.setAutoExclusive(True)
        digit_button.clicked.connect(lambda checked=False: self._on_digit_clicked())
        self._buttons[DIGIT_BUTTON_KEY] = digit_button
        buttons.addWidget(digit_button, 1)
        root.addLayout(buttons)
        return page

    def show_fullscreen(self):
        """Use the complete display area so desktop panels cannot crop controls."""
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def enter_debug(self):
        """Show the original controls and start the default debug recognizer."""
        self._clear_scan_text()
        self._mode = DEBUG_MODE
        self._ring_view = RING_VIEW_CONTOUR
        self._stack.setCurrentWidget(self._debug_page)
        self.select_state(runtime_config.DEBUG_DEFAULT_STATE)
        self._apply_serial_mode(self._serial_mode_for_debug())

    def enter_scan(self):
        """White-screen mode: idle until a 32-side request; each request runs its task once."""
        self._clear_scan_text()
        self._mode = SCAN_MODE
        self._stack.setCurrentWidget(self._scan_page)
        self.error_label.clear()
        self._apply_serial_mode(REQUEST, scan_display=True)
        self.repaint()
        try:
            self.controller.stop()
        except Exception:
            log.exception("进入白屏模式失败")
        self.refresh()

    def _clear_scan_text(self):
        self._scan_page.clear_text()
        if self._serial_worker is not None:
            self._serial_worker.clear_scan_text()

    def _enter_plan_state(self):
        """Path planning: select state 0x05 (stops the camera) and stream the locked obstacles."""
        self._stack.setCurrentWidget(self._plan_page)
        self._apply_serial_mode(MANUAL)
        self.select_state(runtime_config.STATE_MANUAL_PLAN)

    def _back_to_debug(self):
        """Back to the debug page: default recognizer and the serial mode chosen by the toggle."""
        self._stack.setCurrentWidget(self._debug_page)
        self.select_state(runtime_config.DEBUG_DEFAULT_STATE)
        self._apply_serial_mode(self._serial_mode_for_debug())

    def _serial_mode_for_debug(self):
        return REQUEST if self.serial_toggle.isChecked() else CONTINUOUS

    def _apply_serial_mode(self, mode, request_tasks=None, scan_display=False):
        if self._serial_worker is None:
            return
        self._serial_worker.set_mode(mode, request_tasks, scan_display=scan_display)

    def _update_serial_toggle_text(self, checked):
        self.serial_toggle.setText("串口：等待请求" if checked else "串口：连续发送")

    def _on_serial_toggled(self, checked):
        if self._suppress_click:
            self.serial_toggle.blockSignals(True)
            self.serial_toggle.setChecked(not checked)
            self.serial_toggle.blockSignals(False)
            return
        self._update_serial_toggle_text(checked)
        if self._mode == DEBUG_MODE:
            self._apply_serial_mode(self._serial_mode_for_debug())

    def select_state(self, state: int):
        """Switch synchronously so only one pipeline owns hardware at a time."""
        self._clear_image("正在切换识别功能…")
        self.error_label.clear()
        try:
            self.controller.set_state(state)
        except Exception as exc:
            log.exception("切换状态 0x%02X 失败", state)
            self._set_checked_state(None)
            self.refresh()
            self.error_label.setText(f"切换失败：{exc}")
            return
        self._set_checked_state(state)
        self.refresh()

    def _set_checked_state(self, state: int | None):
        digit_shown = state == runtime_config.STATE_RING and self._ring_view == RING_VIEW_DIGIT
        for value, button in self._buttons.items():
            if value == DIGIT_BUTTON_KEY:
                button.setChecked(digit_shown)
            else:
                button.setChecked(value == state and not digit_shown)

    def _clear_image(self, message: str):
        self.screen.setPixmap(QPixmap())
        self.screen.setText(message)

    def _pipeline_jpeg(self, state: int, pipeline) -> bytes | None:
        if state == runtime_config.STATE_RING:
            if self._ring_view == RING_VIEW_DIGIT:
                return pipeline.yolo_jpeg()
            return pipeline.contour_jpeg()
        if state == runtime_config.STATE_QR:
            return pipeline.display_jpeg()
        return pipeline.main_jpeg()

    def refresh(self):
        if self._mode == SCAN_MODE:
            self._refresh_scan()
            return

        status = self.controller.status()
        state = status.get("state_code", runtime_config.DEFAULT_STATE)
        if state == runtime_config.STATE_MANUAL_PLAN:
            self._stack.setCurrentWidget(self._plan_page)
            self._plan_page.refresh(status)
            return
        if self._stack.currentWidget() is self._plan_page:
            self._stack.setCurrentWidget(self._debug_page)
        state_name = dict((value, label) for value, label, _ in self.STATES).get(state, "未知状态")
        self.title_label.setText(state_name)
        self.state_label.setText(f"状态：0x{state:02X}")

        if self._buttons and status.get("active"):
            self._set_checked_state(state)
        elif self._buttons:
            self._set_checked_state(None)

        pipeline = self.controller.get_pipeline()
        if pipeline is None or not status.get("active"):
            self._clear_image("当前功能未启动，请点击下方按钮重试")
            error = status.get("error") or ""
            self.status_label.setText("未运行")
            self.error_label.setText(f"错误：{error}" if error else "")
            return

        try:
            jpeg = self._pipeline_jpeg(state, pipeline)
        except Exception as exc:
            log.exception("读取状态 0x%02X 画面失败", state)
            self._clear_image("读取识别画面失败")
            self.error_label.setText(f"画面错误：{exc}")
            return

        if jpeg:
            image = QImage.fromData(jpeg, "JPEG")
            if not image.isNull():
                pixmap = QPixmap.fromImage(image)
                self.screen.setText("")
                self.screen.setPixmap(
                    pixmap.scaled(
                        self.screen.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.FastTransformation,
                    )
                )
            else:
                self._clear_image("识别画面格式错误")
        else:
            self._clear_image("等待摄像头画面…")

        pipeline_status = status.get("pipeline") or {}
        camera_status = pipeline_status.get("camera") or {}
        camera_error = camera_status.get("error") or ""
        view_error = ""
        for key in ("contour", "display", "yolo"):
            view_error = (pipeline_status.get(key) or {}).get("error") or view_error
        self.status_label.setText(
            f"运行中 · 摄像头 {camera_status.get('output_resolution', '--')} · "
            f"重连 {camera_status.get('reconnects', 0)} 次"
        )
        if state == runtime_config.STATE_BLACK_CYLINDER:
            self.status_label.setText(
                self.status_label.text() + f" · 黑色圆柱 {pipeline_status.get('detection_count', 0)} 个"
            )
        serial_error = self._serial_worker.last_error if self._serial_worker is not None else ""
        error = camera_error or view_error or serial_error or status.get("error") or ""
        self.error_label.setText(f"提示：{error}" if error else "")

    def _refresh_scan(self):
        # Read only the serial worker's last reply: controller.status() can block
        # while a pipeline starts, and the page must keep the last decoded text.
        if self._serial_worker is None:
            return
        text = self._serial_worker.screen_text
        if text:
            self._scan_page.set_text(text)

    def eventFilter(self, watched, event):
        if not isinstance(watched, QWidget) or watched.window() is not self:
            return False

        kind = event.type()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.TouchBegin):
            if kind == QEvent.Type.MouseButtonPress and event.button() != Qt.MouseButton.LeftButton:
                return False
            point = self._event_point(event)
            if point is None or event.timestamp() == self._press_stamp:
                return False
            self._press_stamp = event.timestamp()
            self._press_origin = point
            self._long_fired = False
            self._long_press_timer.start()
            return False

        if kind in (QEvent.Type.MouseMove, QEvent.Type.TouchUpdate):
            point = self._event_point(event)
            if self._press_origin is None or point is None:
                return False
            moved = (point - self._press_origin).manhattanLength()
            if moved > runtime_config.LONG_PRESS_MOVE_TOLERANCE_PX:
                self._long_press_timer.stop()
            return False

        if kind in (QEvent.Type.MouseButtonRelease, QEvent.Type.TouchEnd, QEvent.Type.TouchCancel):
            if kind == QEvent.Type.MouseButtonRelease and event.button() != Qt.MouseButton.LeftButton:
                return False
            if self._press_origin is None:
                return False
            self._long_press_timer.stop()
            fired = self._long_fired
            self._press_origin = None
            self._long_fired = False
            if fired:
                self._suppress_click = True
                QTimer.singleShot(0, self._clear_click_suppression)
            return False

        return False

    @staticmethod
    def _event_point(event) -> QPoint | None:
        if isinstance(event, QMouseEvent):
            return event.globalPosition().toPoint()
        points = event.points()
        return points[0].globalPosition().toPoint() if points else None

    def _on_state_clicked(self, state: int):
        if self._suppress_click:
            return
        if state == runtime_config.STATE_RING:
            self._ring_view = RING_VIEW_CONTOUR
        self.select_state(state)

    def _on_digit_clicked(self):
        """Sixth button: reuse the ring pipeline and only switch the picture to the digit YOLO view."""
        if self._suppress_click:
            return
        self._ring_view = RING_VIEW_DIGIT
        self.select_state(runtime_config.STATE_RING)

    def _clear_click_suppression(self):
        self._suppress_click = False

    def _on_long_press(self):
        self._long_fired = True
        if self.controller.status().get("state_code") == runtime_config.STATE_MANUAL_PLAN:
            return  # 路径规划状态不响应长按，避免误触丢失障碍设置
        if self._mode == SCAN_MODE:
            self.enter_debug()
        else:
            self.enter_scan()

    def closeEvent(self, event):
        self._timer.stop()
        self._long_press_timer.stop()
        QApplication.instance().removeEventFilter(self)
        try:
            self.controller.stop()
        finally:
            super().closeEvent(event)
