# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The application keeps capture folders up to date and shows whether they are."""
import shutil
import time

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QMessageBox, QProgressDialog

from app.ui import folder_writer as app_writer
from app.ui.folder_writer import FolderRow
from app.ui.main_window import MainWindow
from posetrak.db.capture_db import FILE_NAME, capture_db_id, take_charge
from posetrak.db.db import create_registry, open_session
from posetrak.db.file_lock import FileLock
from posetrak.db.folder_writer import folder_state, recording_lock, write_changed
from tests.db.test_capture_db import _own_hash_store, laptop  # noqa: F401


@pytest.fixture
def folder(laptop):  # noqa: F811
    path = laptop.path.parent / "capture-001"
    (path / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
    conn = open_session(laptop.path)
    assert take_charge(conn, "capture", path)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def window(qapp, laptop, folder, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(app_writer, "TICK_MS", 50)
    monkeypatch.setattr(app_writer, "IDLE_S", 0.6)
    monkeypatch.setattr(MainWindow, "_restore_tree_selection", lambda *a: None)
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    assert window.open_session_file(laptop.path)
    yield window
    window.close()


def _until(qapp, condition, seconds=30.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, [w.label.text() for w in qapp.allWidgets() if isinstance(w, FolderRow)]
        qapp.processEvents()
        time.sleep(0.01)


def _state(host) -> str:
    conn = open_session(host.path)
    try:
        return folder_state(conn, "capture").state
    finally:
        conn.close()


def _row(window) -> FolderRow:
    return FolderRow(window._folders, "capture", window)


def test_a_change_of_any_program_is_written_after_a_pause(qapp, laptop, folder, window):  # noqa: F811
    row = _row(window)
    # Opening the session makes up for a write that an earlier program did not do.
    _until(qapp, lambda: row.label.text().startswith("Folder up to date"))
    assert row.write_button.isHidden() and not row.show_button.isHidden()
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    first = capture_db_id(folder)

    window.session_conn.execute("UPDATE trials SET name = 'Ikkyo'")
    window.session_conn.commit()
    _until(qapp, lambda: row.label.text() == "Folder: changes not written yet")
    assert not row.write_button.isHidden() and row.write_button.text() == "Write now"
    assert capture_db_id(folder) == first
    _until(qapp, lambda: row.label.text().startswith("Folder up to date"))
    second = capture_db_id(folder)
    assert second != first

    laptop.sql("UPDATE trials SET name = 'Nikyo'")  # another program
    _until(qapp, lambda: capture_db_id(folder) != second)


def test_a_finished_run_is_written_at_once_and_a_running_one_waits(qapp, laptop, folder, window, monkeypatch):  # noqa: F811
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    monkeypatch.setattr(app_writer, "IDLE_S", 1000.0)
    laptop.sql("UPDATE detection_runs SET status = 'running'")
    _until(qapp, lambda: window._folders._due_since is not None)
    window._folders.tick()
    assert not window._folders.writing
    laptop.sql("UPDATE detection_runs SET status = 'complete'")
    _until(qapp, lambda: window._folders.writing)


def test_write_now_and_retry(qapp, laptop, folder, window, monkeypatch):  # noqa: F811
    row = _row(window)
    _until(qapp, lambda: row.label.text().startswith("Folder up to date") and not window._folders.writing)
    monkeypatch.setattr(app_writer, "IDLE_S", 1000.0)
    laptop.sql("UPDATE capture_folder_writes SET duration_s = 51")
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _until(qapp, lambda: "(takes about 51 s, so it is done on closing)" in row.label.text())
    row.write_button.click()
    assert row.label.text() == "Folder: writing…" and not row.write_button.isEnabled()
    _until(qapp, lambda: row.label.text().startswith("Folder up to date"))

    # A file that no program of this session wrote is not replaced; the reason is shown.
    (folder / FILE_NAME).write_bytes(b"something else")
    laptop.sql("UPDATE trials SET name = 'Nikyo'")
    _until(qapp, lambda: row.label.text().startswith("Folder could not be written: its capture.db has work"))
    assert row.write_button.text() == "Retry"
    (folder / FILE_NAME).unlink()
    _until(qapp, lambda: row.write_button.isEnabled())
    row.write_button.click()
    _until(qapp, lambda: row.label.text().startswith("Folder up to date"))


def test_show_folder_writes_first(qapp, laptop, folder, window, monkeypatch):  # noqa: F811
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append((url.toLocalFile(), _state(laptop))))
    row = _row(window)
    _until(qapp, lambda: row.label.text().startswith("Folder up to date") and not window._folders.writing)
    monkeypatch.setattr(app_writer, "IDLE_S", 1000.0)
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    row.show_button.click()
    _until(qapp, lambda: opened)
    assert opened == [(folder.as_posix(), "current")]


def test_closing_writes_what_is_left_also_large_captures(qapp, laptop, folder, window, monkeypatch):  # noqa: F811
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    laptop.sql("UPDATE capture_folder_writes SET duration_s = 51")
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _until(qapp, lambda: window._folders._left)
    assert _state(laptop) == "pending"
    window.close()
    assert _state(laptop) == "current" and window.session_conn is None


def test_closing_can_leave_a_long_write_for_later(qapp, laptop, folder, window, monkeypatch):  # noqa: F811
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    shown = []
    # A write that waits for another program's.
    lock = FileLock(laptop.path.with_name(laptop.path.name + ".folder-writer"))
    assert lock.acquire()
    monkeypatch.setattr(QProgressDialog, "show", lambda self: (
        shown.append(self.labelText()), QTimer.singleShot(50, self.canceled.emit)))
    window.close()
    lock.release()
    assert shown == ["Writing the capture folders, so that they can be copied…"]
    assert _state(laptop) == "pending"


def test_nothing_is_written_while_the_daemon_records(qapp, laptop, folder, window):  # noqa: F811
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    lock = recording_lock(laptop.path)
    assert lock.acquire()
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    _until(qapp, lambda: window._folders.writing)
    _until(qapp, lambda: not window._folders.writing)
    assert _state(laptop) == "pending" and window._folders._due_since is not None  # tried again later
    lock.release()


def test_a_capture_without_a_folder_shows_nothing_and_closes_at_once(qapp, laptop, tmp_path, monkeypatch):  # noqa: F811
    window = MainWindow(create_registry(tmp_path / "registry.db"))
    assert window.open_session_file(laptop.path)
    row = _row(window)
    _until(qapp, lambda: window._folders.state() is not None)
    assert row.isHidden()
    monkeypatch.setattr(window._folders, "_start", lambda *a, **k: pytest.fail("nothing to write"))
    window.close()


def test_a_copied_session_file_writes_only_when_a_person_decides_it(
        qapp, laptop, folder, tmp_path, monkeypatch):  # noqa: F811
    write_changed(laptop.path)
    first = capture_db_id(folder)
    copy = laptop.path.with_name("copy.db")
    shutil.copy(laptop.path, copy)
    monkeypatch.setattr(app_writer, "TICK_MS", 50)
    monkeypatch.setattr(app_writer, "IDLE_S", 0.3)
    monkeypatch.setattr(MainWindow, "_restore_tree_selection", lambda *a: None)
    opened, asked, answer = [], [], [QMessageBox.StandardButton.No]
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    monkeypatch.setattr(QMessageBox, "question", lambda parent, title, text: (asked.append(text), answer[0])[1])

    def open_copy():
        window = MainWindow(create_registry(tmp_path / f"registry{len(asked)}.db"))
        assert window.open_session_file(copy)
        row = _row(window)
        _until(qapp, lambda: row.label.text().startswith("Folder is kept up to date by another session file: "))
        return window, row

    window, row = open_copy()
    window.session_conn.execute("UPDATE trials SET name = 'Copy'")
    window.session_conn.commit()
    _until(qapp, lambda: window._folders._due_since is not None)
    _until(qapp, lambda: window._folders._due_since is None and not window._folders.writing)
    assert laptop.path.name in row.label.text() and row.write_button.text() == "Write now"
    row.show_button.click()
    assert opened == [folder.as_posix()] and not window._folders.writing
    row.write_button.click()
    assert "the other one no longer writes there" in asked[0] and not window._folders.writing
    window.close()
    assert capture_db_id(folder) == first and _state(laptop) == "current"

    window, row = open_copy()
    answer[0] = QMessageBox.StandardButton.Yes
    row.write_button.click()
    _until(qapp, lambda: row.label.text().startswith("Folder up to date"))
    window.close()
    assert capture_db_id(folder) != first and _state(laptop) == "failed"
