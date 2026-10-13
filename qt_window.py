"""原生 800x480 触摸界面。"""
from __future__ import annotations

import logging
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

import runtime_config

log = logging.getLogger("qt_window")


class QtVisionWindow(QMainWindow):
    """Display one active pipeline and provide four touch-sized selectors."""

    STATES = (
        (runtime_config.STATE_RING, "圆环识别", "Ring"),
        (runtime_config.STATE_QR, "二维码识别", "QR"),
        (runtime_config.STATE_COLOR, "颜色识别", "Color"),
        (runtime_config.STATE_COLOR_YOLO, "颜色 YOLO", "Color YOLO"),
    )

    def __init__(self, controller, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self._buttons: dict[int, QPushButton] = {}
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()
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

        central = QWidget(self)
        root = QVBoxLayout(central)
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
        root.addWidget(self.screen, 1)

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
            button.clicked.connect(lambda checked=False, value=state: self.select_state(value))
            self._buttons[state] = button
            buttons.addWidget(button, 1)
        root.addLayout(buttons)
        self.setCentralWidget(central)

    def show_fullscreen(self):
        """Use the complete display area so desktop panels cannot crop controls."""
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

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
        for value, button in self._buttons.items():
            button.setChecked(value == state)

    def _clear_image(self, message: str):
        self.screen.setPixmap(QPixmap())
        self.screen.setText(message)

    def _pipeline_jpeg(self, state: int, pipeline) -> bytes | None:
        if state == runtime_config.STATE_RING:
            return pipeline.contour_jpeg()
        if state == runtime_config.STATE_QR:
            return pipeline.display_jpeg()
        return pipeline.main_jpeg()

    def refresh(self):
        status = self.controller.status()
        state = status.get("state_code", runtime_config.DEFAULT_STATE)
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
        serial_status = pipeline_status.get("serial") or {}
        serial_error = serial_status.get("error", "") if isinstance(serial_status, dict) else ""
        error = camera_error or view_error or serial_error or status.get("error") or ""
        self.error_label.setText(f"提示：{error}" if error else "")

    def closeEvent(self, event):
        self._timer.stop()
        try:
            self.controller.stop()
        finally:
            super().closeEvent(event)


