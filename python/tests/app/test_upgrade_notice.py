# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The application says where the copy of an upgraded database is."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from app.ui import main_window
from app.ui.main_window import MainWindow, open_or_create_registry
from posetrak.db import db


def _older_session(path):
    conn = db.create_session(path)
    db.create_mocap_session(conn)
    conn.executescript(
        "DROP TABLE capture_video_indexes; DROP TABLE video_index_frames;"
        "DROP TABLE video_stream_indexes; DROP TABLE video_source_locations;"
        "DROP TABLE video_source_assets;"
    )
    conn.execute("PRAGMA user_version = 82")
    conn.commit()
    conn.close()


def test_opening_an_older_session_names_the_copy_once(qapp, tmp_path, monkeypatch):
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    shown = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: shown.append(args[2]))
    errors = []                       # an unpatched error box would block for ever
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[2]))
    path = tmp_path / "session.db"
    _older_session(path)
    window = MainWindow(open_or_create_registry(tmp_path / "registry.db"))

    assert window.open_session_file(path), errors
    assert len(shown) == 1 and str(tmp_path / "session.v82-backup.db") in shown[0]

    assert window.open_session_file(path)
    assert len(shown) == 1
    window.close()
