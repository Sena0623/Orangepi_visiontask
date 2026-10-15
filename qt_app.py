"""Qt application bootstrap for the local touch terminal."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from qt_window import QtVisionWindow


def create(controller, argv=None, serial_worker=None):
    """Create the Qt event loop and window without starting the loop."""
    qt_app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    window = QtVisionWindow(controller, serial_worker=serial_worker)
    return qt_app, window
