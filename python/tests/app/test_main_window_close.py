# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Closing the main window shuts down the open content panel."""
from PySide6.QtWidgets import QWidget

from app.ui.main_window import MainWindow
from posetrak.db.db import create_registry, create_session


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


def test_the_whole_reading_of_a_video_is_shown_and_ends_with_the_window(qapp, tmp_path, monkeypatch):
    from posetrak.analysis import whole_fallback

    class Reader:
        def __init__(self, path, show):
            self.path, self.show, self.calls = path, show, []
            readers.append(self)

        def __getattr__(self, name):
            return lambda: self.calls.append(name)

    readers = []
    monkeypatch.setattr(whole_fallback, "WholeFallback", Reader)
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    for name in ("a", "b"):
        create_session(tmp_path / f"{name}.db").close()
        assert window.open_session_file(tmp_path / f"{name}.db")
    a, b = readers
    assert a.calls == ["start", "close"] and b.calls == ["start"]
    b.show("capture", "Left: reading the whole video, 40 %", False)
    assert window._whole_label.text() == "Left: reading the whole video, 40 %"
    assert not window._whole_stop.isHidden()
    window._whole_stop.click()
    b.show("capture", "", True)
    assert window._whole_label.isHidden() and window._whole_stop.isHidden()
    window.close()
    assert b.calls == ["start", "stop", "close"]
