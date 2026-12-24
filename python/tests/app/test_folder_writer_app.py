# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The capture page exports the capture and tells when that was last done."""
import time

import pytest
from PySide6.QtGui import QDesktopServices

from app.ui.folder_writer import FolderRow
from app.ui.main_window import MainWindow
from app.ui.missing_videos import Databases
from posetrak.db.capture_db import FILE_NAME, open_capture_db
from posetrak.db.db import create_registry
from tests.db.test_capture_db import _own_hash_store, laptop  # noqa: F401


@pytest.fixture
def folder(laptop):  # noqa: F811
    path = laptop.path.parent / "capture-001"
    (path / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
    return path


@pytest.fixture
def make(qapp, laptop, tmp_path):  # noqa: F811
    create_registry(tmp_path / "registry.db").close()
    rows = []

    def row(text: str) -> FolderRow:
        rows.append(FolderRow(Databases(laptop.path, tmp_path / "registry.db"), "capture"))
        _until(qapp, rows[-1], text)
        return rows[-1]

    yield row
    for made in rows:
        made.deleteLater()


def _until(qapp, row, text, seconds=60.0):
    end = time.monotonic() + seconds
    while text not in row.label.text():
        assert time.monotonic() < end, row.label.text()
        qapp.processEvents()
        time.sleep(0.01)


def test_export_and_show_folder(qapp, laptop, folder, make, monkeypatch):  # noqa: F811
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    row = make("Not exported yet")
    row.show_button.click()
    assert opened == [folder.as_posix()] and not (folder / FILE_NAME).exists()
    laptop.sql("UPDATE trials SET name = 'Ikkyo'")
    assert row.export_button.text() == "Export capture"
    row.export_button.click()
    assert row.label.text() == "Exporting…" and not row.export_button.isEnabled()
    other = make("Exporting…")  # the page was left and opened again
    for shown in (row, other):
        _until(qapp, shown, "Last exported ")
        assert shown.export_button.isEnabled()
    with open_capture_db(folder) as conn:
        assert conn.execute("SELECT name FROM trials").fetchone()[0] == "Ikkyo"


def test_a_file_with_other_work_stays_and_the_reason_is_shown(qapp, folder, make):
    (folder / FILE_NAME).write_bytes(b"something else")
    row = make("Cannot be exported: its capture.db has work that is not in this session")
    row.export_button.click()
    _until(qapp, row, "The capture was not exported: its capture.db has work")
    assert (folder / FILE_NAME).read_bytes() == b"something else"


def test_the_page_has_the_row_and_closing_writes_nothing(qapp, laptop, folder, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(MainWindow, "_restore_tree_selection", lambda *a: None)
    window = MainWindow(create_registry(tmp_path / "own.db"))
    assert window.open_session_file(laptop.path)
    window._show_capture("capture")
    [row] = window.findChildren(FolderRow)
    _until(qapp, row, "Not exported yet")
    window.session_conn.execute("UPDATE trials SET name = 'Ikkyo'")
    window.session_conn.commit()
    window.close()
    assert not (folder / FILE_NAME).exists()


def test_a_capture_without_a_folder_shows_nothing(qapp, make):
    assert make("No capture folder").isHidden()
