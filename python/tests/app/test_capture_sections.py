# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The sections below the camera pictures of the capture page, pressed with the mouse."""
import pytest
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QToolButton,
)

from app.ui import content_panels, main_window
from app.ui.content_panels import CapturePanel, SegmentationRunPanel
from posetrak.db.db import create_registry, create_session
from posetrak.db.deletion import Kind, delete

LEFT = Qt.MouseButton.LeftButton


def _session(path):
    conn = create_session(path)
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','2026-01-01')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    conn.execute("INSERT INTO marker_body_definitions(id,name,yaml_content,created_at) "
                 "VALUES ('body','bokken','x','2026-01-01')")
    conn.execute("INSERT INTO seg_quality_runs(id,shot_id,time_start_s,time_end_s,created_at) "
                 "VALUES ('seg','capture',1.5,22.0,'2026-01-02T10:11:12')")
    conn.commit()
    return conn


@pytest.fixture
def conn(tmp_path):
    conn = _session(tmp_path / "session.db")
    yield conn
    conn.close()


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def open_panel(qapp, tmp_path, conn, settings):
    panels = []

    def make():
        panel = CapturePanel(conn, "capture", tmp_path / "session.db", settings=settings)
        panel.resize(1100, 650)
        panel.show()
        qapp.processEvents()
        panels.append(panel)
        return panel

    yield make
    for panel in panels:
        panel.shutdown()
        panel.close()


def _button(panel, text):
    """The visible button or section toggle that reads *text*."""
    found = [b for kind in (QPushButton, QToolButton) for b in panel.findChildren(kind)
             if b.text().startswith(text) and b.isVisible()]
    assert len(found) == 1, (text, [b.text() for b in found])
    return found[0]


def _click(panel, text):
    QTest.mouseClick(_button(panel, text), LEFT)
    QApplication.processEvents()


def _texts(panel):
    return [w.text() for w in panel.findChildren(QPushButton) if w.isVisible()]


def _answer(monkeypatch, dialog, name):
    def accept(self):
        self._name_edit.setText(name)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(dialog, "exec", accept)


def test_sections_are_closed_and_leave_the_height_to_the_pictures(open_panel):
    panel = open_panel()
    splitter = panel._sections

    assert splitter.sizes()[1] < 50
    assert splitter.handleWidth() == 0
    shown = _texts(panel)
    assert "Add person…" in shown and "Add object…" in shown
    assert not {"Rename…", "Fix camera assignment…", "Edit…", "Cameras…"} & set(shown)
    assert _button(panel, "Persons").text() == "Persons (0) · objects (0) · segmentations (1)"


def test_one_section_is_open_at_a_time(open_panel):
    panel = open_panel()

    _click(panel, "Persons")
    assert panel._sections.sizes()[1] > 150 and panel._sections.handleWidth() > 0
    shown = _texts(panel)
    assert shown.count("Add person…") == 1 and "Skeleton…" in shown and "Open…" in shown

    _click(panel, "Advanced")
    shown = _texts(panel)
    assert {"Fix camera assignment…", "Edit…", "Change…", "Add person…"} <= set(shown)
    assert "Skeleton…" not in shown
    assert "Default tracker settings:" in [w.text() for w in panel.findChildren(QLabel) if w.isVisible()]

    _click(panel, "Advanced")
    assert panel._sections.sizes()[1] < 50
    assert "Fix camera assignment…" not in _texts(panel)


def test_add_while_closed_updates_the_counts(open_panel, conn, monkeypatch):
    panel = open_panel()
    _answer(monkeypatch, content_panels._AddPersonDialog, "Ana")
    _answer(monkeypatch, content_panels._AddObjectDialog, "Bokken")

    _click(panel, "Add person…")
    _click(panel, "Add object…")

    assert _button(panel, "Persons").text() == "Persons (1) · objects (1) · segmentations (1)"
    assert panel._sections.sizes()[1] < 50  # adding does not open the section
    assert conn.execute("SELECT name FROM capture_persons").fetchone()[0] == "Ana"
    assert conn.execute("SELECT name FROM capture_objects").fetchone()[0] == "Bokken"


def test_camera_assignment_opens_from_advanced(open_panel, monkeypatch):
    from app.ui.reassign_camera_dialog import ReassignCameraDialog

    opened = []
    monkeypatch.setattr(ReassignCameraDialog, "exec", lambda self: opened.append(1))
    panel = open_panel()
    _click(panel, "Advanced")
    _click(panel, "Fix camera assignment…")
    assert opened == [1]


def _drag_divider(splitter, dy):
    handle = splitter.handle(1)
    start = QPointF(handle.rect().center())
    for kind, offset, buttons in ((QEvent.Type.MouseButtonPress, 0, LEFT),
                                  (QEvent.Type.MouseMove, dy, LEFT),
                                  (QEvent.Type.MouseButtonRelease, dy, Qt.MouseButton.NoButton)):
        local = start + QPointF(0, offset)
        QApplication.sendEvent(handle, QMouseEvent(
            kind, local, handle.mapToGlobal(local), LEFT, buttons, Qt.KeyboardModifier.NoModifier))
    QApplication.processEvents()


def test_open_section_and_its_height_are_remembered(open_panel):
    first = open_panel()
    _click(first, "Persons")
    before = first._sections.sizes()[1]
    _drag_divider(first._sections, -60)
    dragged = first._sections.sizes()[1]
    assert dragged > before + 40

    second = open_panel()
    assert second._sections.sizes()[1] == pytest.approx(dragged, abs=2)
    assert "Skeleton…" in _texts(second)

    _click(second, "Persons")
    assert "Skeleton…" not in _texts(open_panel())


def _select_segmentation(panel):
    section = panel.findChild(content_panels.CaptureSegmentationsSection)
    item = section._list.item(0)
    QTest.mouseClick(section._list.viewport(), LEFT, pos=section._list.visualItemRect(item).center())
    return section


def test_segmentation_is_listed_opened_renamed_and_deleted(open_panel, conn, monkeypatch):
    panel = open_panel()
    opened, changed = [], []
    panel.navigate_segmentation.connect(opened.append)
    panel.data_changed.connect(lambda: changed.append(1))
    _click(panel, "Persons")
    section = _select_segmentation(panel)
    assert section._list.item(0).text() == "Segmentation 2026-01-02 10:11  —  1.500–22.000 s"

    _click(panel, "Open…")
    assert opened == ["seg"]

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Pair work", True))
    QTest.mouseClick(section._rename_btn, LEFT)
    assert section._list.item(0).text().startswith("Pair work  —  ")
    assert conn.execute("SELECT name FROM seg_quality_runs").fetchone()[0] == "Pair work"

    asked = []
    monkeypatch.setattr(QMessageBox, "exec",
                        lambda self: asked.append(self.text()) or QMessageBox.StandardButton.Yes)
    _select_segmentation(panel)
    QTest.mouseClick(section._delete_btn, LEFT)
    assert "Pair work" in asked[0]
    assert conn.execute("SELECT COUNT(*) FROM seg_quality_runs").fetchone()[0] == 0
    assert section._list.count() == 0 and section._hint.isVisible()
    assert _button(panel, "Persons").text().endswith("segmentations (0)")
    assert changed == [1, 1]


def test_main_window_opens_the_segmentation_page(qapp, tmp_path, monkeypatch):
    path = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(path, QSettings.Format.IniFormat))
    _session(tmp_path / "session.db").close()
    window = main_window.MainWindow(create_registry(tmp_path / "registry.db"))
    window.open_session_file(tmp_path / "session.db")
    window.resize(1366, 697)
    window.show()
    try:
        window._show_capture("capture")
        qapp.processEvents()
        panel = window._content.widget(1)
        _click(panel, "Persons")
        _select_segmentation(panel)
        QTest.mouseClick(
            panel.findChild(content_panels.CaptureSegmentationsSection)._open_btn, LEFT)
        qapp.processEvents()
        assert isinstance(window._content.widget(1), SegmentationRunPanel)
    finally:
        window.close()


def _hidden_buttons(panel):
    """Buttons of the open section and its header that are not entirely in view."""
    bottom = panel._sections.widget(1)
    return [b.text() for kind in (QPushButton, QToolButton) for b in bottom.findChildren(kind)
            if b.isVisible() and b.visibleRegion().boundingRect() != b.rect()]


@pytest.mark.parametrize("width, height", [(1100, 640), (1650, 950)])
@pytest.mark.parametrize("points", [9, 13])  # the application font size
def test_every_button_of_an_open_section_is_in_view(
        qapp, open_panel, conn, monkeypatch, width, height, points):
    font = qapp.font()
    larger = qapp.font()
    larger.setPointSize(points)
    qapp.setFont(larger)
    try:
        delete(conn, Kind.SEGMENTATION, "seg")  # the empty list explains itself
        panel = open_panel()
        panel.resize(width, height)
        _click(panel, "Persons")
        splitter = panel._sections
        sections = [panel.findChild(kind) for kind in (
            content_panels.CapturePersonsSection, content_panels.CaptureObjectsSection,
            content_panels.CaptureSegmentationsSection)]
        default = splitter.sizes()[1]
        rows = sections[0]._list
        assert _hidden_buttons(panel) == []
        assert rows.viewport().height() >= 3 * rows.fontMetrics().height()

        _drag_divider(splitter, 2000)  # as low as it goes
        smallest = splitter.sizes()[1]
        assert smallest <= default
        assert _hidden_buttons(panel) == []

        _drag_divider(splitter, -120)
        assert splitter.sizes()[1] > smallest
        assert _hidden_buttons(panel) == []
        _click(panel, "Advanced")
        assert _hidden_buttons(panel) == []
    finally:
        qapp.setFont(font)


def test_long_lists_scroll_inside_their_box(open_panel, conn):
    for number in range(40):
        conn.execute("INSERT INTO capture_persons(id,capture_id,name,created_at) "
                     "VALUES (?,'capture',?,'2026-01-01')", (f"p{number}", f"Person {number}"))
    conn.commit()
    panel = open_panel()
    _click(panel, "Persons")
    persons = panel.findChild(content_panels.CapturePersonsSection)
    before = persons._list.viewport().height()
    assert persons._list.verticalScrollBar().maximum() > 0
    assert _hidden_buttons(panel) == []

    _drag_divider(panel._sections, -100)
    assert persons._list.viewport().height() >= before + 80
    assert _hidden_buttons(panel) == []
