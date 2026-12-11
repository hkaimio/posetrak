# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The project tree keeps its width when the page on the right asks for much room."""
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QWidget

from app.ui import main_window
from app.ui.main_window import MainWindow
from posetrak.db.db import create_registry


def test_a_wide_page_does_not_squeeze_the_tree_and_the_tree_can_be_widened(qapp, tmp_path, monkeypatch):
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings", lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    window.resize(1000, 700)
    window.show()
    QApplication.processEvents()
    splitter = window._splitter
    before = splitter.sizes()[0]
    page = QWidget()
    page.setMinimumSize(1600, 500)                        # like the dot view with the sheet beside the cameras
    window._swap_content(page)
    QApplication.processEvents()
    assert splitter.sizes()[0] == before
    splitter.setSizes([480, splitter.width() - 480 - splitter.handleWidth()])      # widened without a wider window
    QApplication.processEvents()
    assert splitter.sizes()[0] == 480
    window.close()
