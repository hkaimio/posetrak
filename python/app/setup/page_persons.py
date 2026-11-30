# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""page_persons.py — Wizard page "Persons and objects": who and what is tracked
in the new capture.

Public classes
--------------
PersonsPage
    QWizardPage, the wizard's last: one row per person (name, skeleton) and per
    object tracked with markers (name, marker body).  Both are optional and can
    be changed later on the capture page.  Finishing the wizard writes the rows
    and the imported marker bodies in one transaction; given the videos page,
    the capture itself is written in it too, and otherwise the rows go to the
    capture that page has already created.
"""
from __future__ import annotations

import sqlite3

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from app.setup.page_shots import ShotsPage
from app.ui.content_panels import choose_marker_body_file
from posetrak.db.manage_marker_body import MarkerBodyFile, insert_marker_body, list_marker_bodies
from posetrak.db.manage_skeleton import session_skeleton_labels
from posetrak.db.manage_subject import NewObject, NewPerson, create_capture_subjects

_NAME_W, _CHOICE_W, _REMOVE_W = 240, 280, 28


class _Row(QWidget):
    """A name, one choice, and a button that removes the row."""

    remove_requested = Signal(object)  # the row

    def __init__(self, name: str, choices: dict[str | None, str], parent=None) -> None:
        super().__init__(parent)
        self.name = QLineEdit(name)
        self.name.setFixedWidth(_NAME_W)
        self.choice = QComboBox()
        self.choice.setFixedWidth(_CHOICE_W)
        for value, label in choices.items():
            self.choice.addItem(label, value)
        self.remove_button = QPushButton("✕")
        self.remove_button.setFixedWidth(_REMOVE_W)
        self.remove_button.setToolTip("Remove this row")
        self.remove_button.setAutoDefault(False)
        self.remove_button.clicked.connect(lambda: self.remove_requested.emit(self))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in (self.name, self.choice, self.remove_button):
            layout.addWidget(widget)
        layout.addStretch()


def _headings(name: str, choice: str) -> QHBoxLayout:
    row = QHBoxLayout()
    for title, width in ((name, _NAME_W), (choice, _CHOICE_W)):
        label = QLabel(title)
        label.setStyleSheet("font-weight: bold;")
        label.setFixedWidth(width)
        row.addWidget(label)
    row.addStretch()
    return row


class PersonsPage(QWizardPage):
    def __init__(self, parent=None, *, videos: ShotsPage | None = None) -> None:
        super().__init__(parent)
        self._videos = videos
        self._imported: dict[str, MarkerBodyFile] = {}  # not yet in the session
        self.setTitle("Persons and objects")
        self.setSubTitle(
            "Who and what is tracked in this capture? You can add or change them "
            "later on the capture page."
        )
        self._persons: list[_Row] = []
        self._objects: list[_Row] = []
        self._skeletons: dict[str | None, str] = {}
        self._bodies: dict[str | None, str] = {}

        self._add_person_btn = QPushButton("+ Add person")
        self._add_person_btn.clicked.connect(self._add_person)
        self._add_object_btn = QPushButton("+ Add object")
        self._add_object_btn.clicked.connect(self._add_object)
        self._import_btn = QPushButton("Import marker body…")
        self._import_btn.clicked.connect(self._import_marker_body)
        for button in (self._add_person_btn, self._add_object_btn, self._import_btn):
            button.setAutoDefault(False)

        content = QWidget()
        body = QVBoxLayout(content)
        body.addLayout(_headings("Person", "Skeleton"))
        self._person_rows = QVBoxLayout()
        body.addLayout(self._person_rows)
        row = QHBoxLayout()
        row.addWidget(self._add_person_btn)
        row.addStretch()
        body.addLayout(row)
        body.addSpacing(24)
        body.addLayout(_headings("Object tracked with markers", "Marker body"))
        self._object_rows = QVBoxLayout()
        body.addLayout(self._object_rows)
        row = QHBoxLayout()
        row.addWidget(self._add_object_btn)
        row.addWidget(self._import_btn)
        row.addStretch()
        body.addLayout(row)
        body.addSpacing(16)
        later = QLabel("Timing and camera positions are set on the capture page.")
        later.setStyleSheet("color: grey;")
        body.addWidget(later)
        body.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        self._error_label = QLabel()
        self._error_label.setStyleSheet("color: red;")
        self._error_label.setWordWrap(True)
        self._error_label.hide()
        layout = QVBoxLayout(self)
        layout.addWidget(scroll)
        layout.addWidget(self._error_label)

    def initializePage(self) -> None:  # noqa: N802
        conn: sqlite3.Connection = self.wizard().session_conn
        self._skeletons = {None: "no skeleton", **session_skeleton_labels(conn)}
        self._bodies = {None: "— choose —",
                        **{r["id"]: r["name"] for r in list_marker_bodies(conn)},
                        **{body.id: body.name for body in self._imported.values()}}

    def cleanupPage(self) -> None:  # noqa: N802
        """Back keeps the rows; Qt's default would reset the fields."""

    def validatePage(self) -> bool:  # noqa: N802
        """Write everything; False, with the reason shown and nothing written, if it cannot be."""
        self._error_label.hide()
        persons = [NewPerson(r.name.text().strip(), r.choice.currentData()) for r in self._persons]
        objects = [NewObject(r.name.text().strip(), r.choice.currentData()) for r in self._objects]
        names = [subject.name for subject in (*persons, *objects)]
        repeated = next((n for n in names if names.count(n) > 1), None)
        unbodied = next((o.name for o in objects if o.marker_body_definition_id is None), None)
        if "" in names:
            return self._refuse("Enter a name in every row, or remove the row.")
        if repeated is not None:
            return self._refuse(
                f"Two rows are named “{repeated}”. Persons and objects of a capture need "
                "different names.")
        if unbodied is not None:
            return self._refuse(
                f"Choose a marker body for “{unbodied}”, import one, or remove the row.")
        wizard = self.wizard()
        ctx = wizard.db_context
        try:
            ctx.begin_page()
            capture_ids = self._videos.write(ctx) if self._videos else wizard.new_shot_ids
            for body in self._imported.values():
                insert_marker_body(wizard.session_conn, body.yaml_content, name=body.name)
            create_capture_subjects(wizard.session_conn, capture_ids[0], persons, objects)
            ctx.commit_page()
        except Exception as error:  # noqa: BLE001 -- database, video file
            ctx.rollback_page()
            return self._refuse(f"Nothing was saved. {error}")
        wizard.new_shot_ids = capture_ids
        return True

    def _refuse(self, reason: str) -> bool:
        self._error_label.setText(reason)
        self._error_label.show()
        return False

    def _add_row(self, rows: list[_Row], layout: QVBoxLayout, name: str,
                 choices: dict[str | None, str]) -> _Row:
        row = _Row(name, choices)

        def remove(_row) -> None:
            rows.remove(row)
            row.hide()
            row.deleteLater()

        row.remove_requested.connect(remove)
        rows.append(row)
        layout.addWidget(row)
        row.name.setFocus()
        return row

    def _add_person(self) -> None:
        taken = {r.name.text() for r in self._persons}
        number = next(n for n in range(1, len(taken) + 2) if f"Person {n}" not in taken)
        self._add_row(self._persons, self._person_rows, f"Person {number}", self._skeletons)

    def _add_object(self) -> None:
        row = self._add_row(self._objects, self._object_rows, "", self._bodies)
        if len(self._bodies) == 2:  # the only marker body there is
            row.choice.setCurrentIndex(1)

    def _import_marker_body(self) -> None:
        body = choose_marker_body_file(self)
        if body is None:
            return
        body_id = body.id
        new = body_id not in self._bodies
        if new:
            self._imported[body_id] = body
            self._bodies[body_id] = body.name
        for row in self._objects:
            if new:
                row.choice.addItem(body.name, body_id)
            if row.choice.currentData() is None:
                row.choice.setCurrentIndex(row.choice.findData(body_id))
        if not self._objects:
            self._add_object()
            self._objects[-1].choice.setCurrentIndex(self._objects[-1].choice.findData(body_id))
