# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Location and notes of a session in the main window."""
import sqlite3

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QDialogButtonBox

from app.ui import main_window
from app.ui.main_window import MainWindow
from posetrak.db.db import (
    create_mocap_session,
    create_registry,
    create_session,
    open_session,
    read_mocap_session,
)

OK = QDialogButtonBox.StandardButton.Ok
CANCEL = QDialogButtonBox.StandardButton.Cancel


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    yield window
    window.close()


def _press(monkeypatch, button, **typed):
    """Each details dialog shown: record its texts, type *typed*, press *button*."""
    shown = []

    def run(dialog):
        shown.append((dialog.location_edit.text(), dialog.notes_edit.toPlainText()))
        if "location" in typed:
            dialog.location_edit.setText(typed["location"])
        if "notes" in typed:
            dialog.notes_edit.setPlainText(typed["notes"])
        dialog.buttons.button(button).click()
        return dialog.result()

    monkeypatch.setattr(main_window.SessionDetailsDialog, "exec", run)
    return shown


def _stored(path):
    conn = open_session(path)
    try:
        [(session_id,)] = conn.execute("SELECT id FROM mocap_sessions").fetchall()
        return read_mocap_session(conn, session_id)
    finally:
        conn.close()


def _saved_session(path, **details):
    conn = create_session(path)
    create_mocap_session(conn, **details)
    conn.close()
    return path


def _new_session(window, monkeypatch, path):
    monkeypatch.setattr(main_window.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(main_window.QMessageBox, "question",
                        lambda *a: main_window.QMessageBox.StandardButton.Yes)
    [new] = [a for a in window.findChildren(QAction)
             if a.text() == "&New session database\u2026"]
    new.trigger()


def test_new_session_stores_what_was_typed(window, tmp_path, monkeypatch):
    _press(monkeypatch, OK, location=" Dojo ", notes="two cameras\nlow light")
    _new_session(window, monkeypatch, tmp_path / "new.db")

    stored = _stored(tmp_path / "new.db")
    assert (stored.location, stored.notes) == ("Dojo", "two cameras\nlow light")
    assert window.session_path == tmp_path / "new.db"


def test_cancelled_new_session_keeps_the_existing_file(window, tmp_path, monkeypatch):
    existing = tmp_path / "keep.db"
    existing.write_bytes(b"something")
    _press(monkeypatch, CANCEL, location="Dojo")
    _new_session(window, monkeypatch, existing)

    assert existing.read_bytes() == b"something"
    assert window.session_conn is None


def test_details_are_edited_later(window, tmp_path, monkeypatch):
    path = _saved_session(tmp_path / "session.db", location="Gym", notes="first")
    assert not window._session_details_act.isEnabled()
    window.open_session_file(path)

    shown = _press(monkeypatch, CANCEL, location="elsewhere")
    window._session_details_act.trigger()
    assert shown == [("Gym", "first")]
    assert _stored(path).location == "Gym"

    _press(monkeypatch, OK, location="Hall", notes="")
    window._session_details_act.trigger()
    assert (_stored(path).location, _stored(path).notes) == ("Hall", "")


def test_the_summary_is_that_of_the_open_session(window, tmp_path, monkeypatch):
    path = _saved_session(tmp_path / "session.db", recorded_at="2025-03-04", location="Gym")
    conn = open_session(path)
    [(session_id,)] = conn.execute("SELECT id FROM mocap_sessions").fetchall()
    for number in (1, 2):
        conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES (?,?,?)",
                     (f"c{number}", session_id, number))
    conn.commit()
    conn.close()
    window.open_session_file(path)
    seen = []

    def run(dialog):
        seen.append((dialog.windowTitle(), dialog.recorded_label.text(),
                     dialog.captures_label.text(), dialog.location))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(main_window.SessionDetailsDialog, "exec", run)
    window._session_details_act.trigger()

    assert seen == [("Session details", "2025-03-04", "2", "Gym")]


def test_a_failed_write_keeps_the_typed_text(window, tmp_path, monkeypatch):
    window.open_session_file(_saved_session(tmp_path / "session.db"))
    errors, shown = [], []
    answers = [QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected]

    def run(dialog):
        shown.append(dialog.location)
        dialog.location_edit.setText("Hall")
        return answers.pop(0)

    def locked(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(main_window.SessionDetailsDialog, "exec", run)
    monkeypatch.setattr(main_window, "update_mocap_session", locked)
    monkeypatch.setattr(main_window.QMessageBox, "critical", lambda *a: errors.append(a[2]))
    window._session_details_act.trigger()

    assert errors == ["database is locked"]
    assert shown == ["", "Hall"]
