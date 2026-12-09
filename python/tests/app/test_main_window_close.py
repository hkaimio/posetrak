# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Closing the main window shuts down the open content panel."""
from PySide6.QtWidgets import QWidget

from app.ui.main_window import MainWindow
from posetrak.db.db import create_registry


class _Panel(QWidget):
    shutdowns = 0

    def shutdown(self):
        self.shutdowns += 1


def test_close_shuts_down_the_open_panel(qapp, tmp_path):
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    panel = _Panel()
    window._swap_content(panel)
    window.close()
    window.close()
    assert panel.shutdowns == 1
    assert window._content.count() == 1
