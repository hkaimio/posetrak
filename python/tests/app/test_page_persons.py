# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The wizard page "Persons and objects" and marker body import, pressed with the mouse."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from app.setup.db_context import DBContext
from app.setup.page_persons import PersonsPage
from posetrak.db.db import create_capture, create_mocap_session, create_session

LEFT = Qt.MouseButton.LeftButton

BODY_YAML = """name: bokken
markers:
  - {name: tip, type: reflective_dot, center: [0.0, 0.0, 1.0]}
"""


@pytest.fixture()
def session(tmp_path: Path):
    conn = create_session(tmp_path / "session.db")
    capture_id = create_capture(conn, create_mocap_session(conn), label="cap1")
    conn.execute("INSERT INTO skeletons(id,name,yaml_content,created_at) "
                 "VALUES ('skel','Default male','x','2026-01-01')")
    conn.commit()
    yield conn, capture_id
    conn.close()


@pytest.fixture()
def page(qapp, session):
    conn, capture_id = session
    page = PersonsPage()
    wizard = MagicMock()
    wizard.session_conn, wizard.new_shot_ids = conn, [capture_id]
    wizard.db_context = DBContext(conn, "session")
    page.wizard = MagicMock(return_value=wizard)
    page.initializePage()
    page.show()
    yield page
    page.close()


def _choose_file(monkeypatch, tmp_path, content: str, name="body.yaml") -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))


def _click(widget) -> None:
    QTest.mouseClick(widget, LEFT)


def _type(edit, text: str) -> None:
    edit.selectAll()
    QTest.keyClicks(edit, text)


def _rows(conn, table, column):
    return [tuple(r) for r in conn.execute(f"SELECT name, {column} FROM {table} ORDER BY name")]


def test_empty_page_creates_nothing(page, session) -> None:
    conn, _ = session
    assert page.title() == "Persons and objects"
    assert page.validatePage()
    assert _rows(conn, "capture_persons", "default_skeleton_id") == []


def test_rows_are_written_with_their_choices(page, session, monkeypatch, tmp_path) -> None:
    conn, _ = session
    _click(page._add_person_btn)
    _click(page._add_person_btn)
    assert [r.name.text() for r in page._persons] == ["Person 1", "Person 2"]
    _type(page._persons[0].name, "Ana")
    page._persons[0].choice.setCurrentIndex(1)  # the session's skeleton
    _click(page._persons[1].remove_button)

    _click(page._add_object_btn)
    _choose_file(monkeypatch, tmp_path, BODY_YAML)
    _click(page._import_btn)
    _type(page._objects[0].name, "Bokken")
    assert page._objects[0].choice.currentText() == "bokken"

    assert page.validatePage(), page._error_label.text()
    assert _rows(conn, "capture_persons", "default_skeleton_id") == [("Ana", "skel")]
    body_id = conn.execute("SELECT id FROM marker_body_definitions").fetchone()[0]
    assert _rows(conn, "capture_objects", "marker_body_definition_id") == [("Bokken", body_id)]


def test_import_without_an_object_row_adds_one(page, monkeypatch, tmp_path) -> None:
    _choose_file(monkeypatch, tmp_path, BODY_YAML)
    _click(page._import_btn)
    assert [r.choice.currentText() for r in page._objects] == ["bokken"]
    _click(page._import_btn)  # the same file again
    assert page._objects[0].choice.count() == 2  # "choose" and the body


@pytest.mark.parametrize("content", ["name: empty\n", "markers: [{type: aruco}]\n", "- a list\n"])
def test_unusable_marker_body_file_is_refused(page, session, monkeypatch, tmp_path, content) -> None:
    conn, _ = session
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    _choose_file(monkeypatch, tmp_path, content)
    _click(page._import_btn)
    assert len(warnings) == 1 and "body.yaml is not a usable marker body" in warnings[0]
    assert conn.execute("SELECT COUNT(*) FROM marker_body_definitions").fetchone()[0] == 0
    assert page._objects == []


@pytest.mark.parametrize("person, thing, reason", [
    ("", None, "Enter a name"),
    ("Ana", "Ana", "Two rows are named “Ana”"),
    ("Ana", "Bokken", "Choose a marker body for “Bokken”"),
])
def test_rows_that_cannot_be_written_are_refused(page, session, person, thing, reason) -> None:
    conn, _ = session
    _click(page._add_person_btn)
    page._persons[0].name.setText(person)
    if thing is not None:
        _click(page._add_object_btn)
        page._objects[0].name.setText(thing)
    assert not page.validatePage()
    assert reason in page._error_label.text() and page._error_label.isVisible()
    assert _rows(conn, "capture_persons", "default_skeleton_id") == []
