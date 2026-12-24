# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What the main window shows beside the tree."""
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QWidget

from app.ui import main_window
from app.ui.main_window import MainWindow
from posetrak.db.db import create_mocap_session, create_registry, create_session


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    """(window, session path, ids of captures shown, wizard launches)."""
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    shown, launched = [], []

    def show_capture(self, capture_id):
        shown.append(capture_id)
        self._swap_content(QWidget())

    monkeypatch.setattr(MainWindow, "_show_capture", show_capture)
    monkeypatch.setattr(MainWindow, "_launch_capture_wizard", lambda self: launched.append(1))
    conn = create_session(tmp_path / "session.db")
    session_id = create_mocap_session(conn)
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('c',?,1)", (session_id,))
    conn.commit()
    conn.close()
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    yield window, tmp_path / "session.db", shown, launched
    window.close()


def test_empty_pane_offers_a_new_capture_once_a_session_is_open(window):
    window, path, _, launched = window
    assert "Open a session database" in window._empty_label.text()
    assert window._empty_capture_btn.isHidden()

    window.open_session_file(path)

    assert window._content.currentIndex() == 0
    assert "Open a session database" not in window._empty_label.text()
    assert not window._empty_capture_btn.isHidden()
    window._empty_capture_btn.click()
    assert launched == [1]


def test_reopening_a_session_shows_the_selected_item(window):
    window, path, shown, _ = window
    window.open_session_file(path)
    window._tree.setCurrentItem(window._tree.topLevelItem(0))

    window.open_session_file(path)

    assert shown == ["c", "c"]
    assert window._content.currentIndex() == 1


def test_a_moved_session_says_so_beside_its_path_without_a_question(window, monkeypatch):
    window, path, _, _ = window
    told = ["This session was moved: 1 video found here."]
    real = main_window.open_session

    def open_session(path, *, on_move, **kwargs):
        for text in told:
            on_move(text)
        return real(path, **kwargs)

    monkeypatch.setattr(main_window, "open_session", open_session)
    assert window.open_session_file(path)
    assert window._status_label.text() == f"Session: {path} · {told.pop()}"
    assert window.open_session_file(path)
    assert window._status_label.text() == f"Session: {path}"
