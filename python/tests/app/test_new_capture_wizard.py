# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The New capture wizard of the main window, pressed with the mouse."""
import sqlite3
import time

import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton, QWizard

from app.setup import page_shots
from app.setup.video_hash import video_hasher
from app.setup.video_probe import VideoProbeResult
from app.ui import main_window
from app.ui.content_panels import CapturePanel
from posetrak.db import manage_subject
from posetrak.db.db import create_registry, create_session

LEFT = Qt.MouseButton.LeftButton
BODY_YAML = "name: bokken\nmarkers:\n  - {name: tip, type: reflective_dot, center: [0, 0, 1]}\n"
# Everything the wizard may write.
TABLES = ("captures", "capture_videos", "capture_persons", "capture_objects", "capture_subjects",
          "marker_body_definitions", "camera_models", "camera_instances", "camera_modes",
          "intrinsics_calibrations", "session_cameras")


def _registry(path):
    """Two cameras of one mode each; only the first has a lens calibration."""
    conn = create_registry(path)
    conn.execute("PRAGMA foreign_keys = OFF")  # a mode and its default refer to each other
    conn.execute("INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('model','m','n')")
    conn.execute("INSERT INTO camera_models (id, manufacturer, model_name) VALUES ('other','m','o')")
    for camera, model, serial, calibration in (("cam1", "model", "S1", "calib"),
                                               ("cam2", "other", "S2", None)):
        conn.execute("INSERT INTO camera_instances (id,camera_model_id,serial_number,label)"
                     " VALUES (?,?,?,?)", (camera, model, serial, camera))
        conn.execute(
            "INSERT INTO camera_modes (id,camera_model_id,width_px,height_px,nominal_fps,"
            "default_intrinsics_calibration_id) VALUES (?,?,1920,1080,30,?)",
            (f"mode-{camera}", model, calibration))
    conn.execute("INSERT INTO intrinsics_calibrations (id,camera_mode_id,calibrated_at,"
                 "distortion_model,fx,fy,cx,cy)"
                 " VALUES ('calib','mode-cam1','2026-03-01T10:00:00','opencv',1,1,1,1)")
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    settings = str(tmp_path / "settings.ini")
    monkeypatch.setattr(main_window, "QSettings",
                        lambda *_: QSettings(settings, QSettings.Format.IniFormat))
    conn = create_session(tmp_path / "session.db")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','2026-01-01')")
    conn.commit()
    conn.close()
    videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for path in videos:
        path.write_bytes(path.name.encode())
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        lambda *a: ([str(p) for p in videos], ""))
    monkeypatch.setattr(page_shots, "probe_video", lambda path: VideoProbeResult(
        width=1920, height=1080, container_fps=30.0, frame_count=300,
        serial_number="S1" if path.name == "a.mp4" else "S2"))
    window = main_window.MainWindow(_registry(tmp_path / "registry.db"))
    window.open_session_file(tmp_path / "session.db")
    window.resize(1366, 697)
    window.show()
    qapp.processEvents()
    yield window
    window.close()


def _drive(window, steps):
    """Open the wizard from the main window and run *steps* inside its modal loop."""
    failures = []

    def run():
        wizard = QApplication.activeModalWidget()
        if not isinstance(wizard, QWizard):
            QTimer.singleShot(20, run)
            return
        try:
            steps(wizard)
        except BaseException as error:  # shown after the loop ends
            failures.append(error)
        if wizard.isVisible():
            wizard.reject()

    QTimer.singleShot(0, run)
    window._empty_capture_btn.click()
    if failures:
        raise failures[0]


def _wait(until):
    deadline = time.monotonic() + 5
    while not until():
        assert time.monotonic() < deadline
        QApplication.processEvents()
        time.sleep(0.01)


def _add_videos(wizard):
    page = wizard.currentPage()
    add = next(b for b in page.findChildren(QPushButton) if b.text() == "Add videos…")
    QTest.mouseClick(add, LEFT)
    panel = next(iter(page._panels.values()))
    rows = list(panel._video_rows.values())
    _wait(lambda: not panel._workers and all(r._entry.probe for r in rows))
    return panel, rows


def _custom(wizard):
    return wizard.button(QWizard.WizardButton.CustomButton1)


def test_two_pages_create_the_capture_and_open_it(window):
    seen = {}

    def steps(wizard):
        seen["pages"] = [wizard.page(i).title() for i in wizard.pageIds()]
        assert _custom(wizard).isVisible() and _custom(wizard).text() == "Manage cameras…"
        panel, rows = _add_videos(wizard)
        panel._label_edit.setText("walk 1")
        assert [r._cam_combo.currentData() for r in rows] == ["cam1", "cam2"]
        assert all(r._serial_label.isVisible() for r in rows)
        assert [r._calib_label.text() for r in rows] == ["✓ 2026-03-01", "⚠ none"]
        warning = panel._lens_warning.text()
        assert warning.startswith("cam2: ") and "wand timing cannot use" in warning
        assert "cam1" not in warning
        assert wizard.width() <= 1366

        QTest.mouseClick(wizard.button(QWizard.WizardButton.NextButton), LEFT)
        finish = wizard.button(QWizard.WizardButton.FinishButton)
        assert finish.isVisible() and finish.text() == "Create capture"
        assert not _custom(wizard).isVisible()
        QTest.mouseClick(finish, LEFT)

    _drive(window, steps)

    assert seen["pages"] == ["Videos", "Persons and objects"]
    capture = window.session_conn.execute("SELECT id, label FROM captures").fetchone()
    assert capture["label"] == "walk 1"
    panel = window._content.widget(1)
    assert isinstance(panel, CapturePanel) and panel._capture_id == capture["id"]
    assert window._tree._current_id() == capture["id"]
    video_hasher().shutdown()


def test_choosing_cameras_survives_a_visit_to_manage_cameras(window, monkeypatch):
    from app.setup.camera_registry import CameraRegistryWidget

    def calibrate_second_camera(dialog):
        registry = window.registry_conn
        registry.execute("PRAGMA foreign_keys = OFF")
        registry.execute("UPDATE camera_modes SET default_intrinsics_calibration_id='calib'"
                         " WHERE id='mode-cam2'")
        registry.commit()
        dialog.cameras_changed.emit()

    monkeypatch.setattr(CameraRegistryWidget, "exec", calibrate_second_camera)

    def steps(wizard):
        panel, rows = _add_videos(wizard)
        assert panel._lens_warning.isVisible()
        QTest.mouseClick(_custom(wizard), LEFT)
        assert [r._cam_combo.currentData() for r in rows] == ["cam1", "cam2"]
        assert [r._mode_combo.currentData() for r in rows] == ["mode-cam1", "mode-cam2"]
        assert not panel._lens_warning.isVisible()
        assert rows[1]._entry.intrinsics_calibration_id == "calib"

        QTest.mouseClick(rows[1]._remove_btn, LEFT)
        assert [e.path for e in panel._entry.videos] == [rows[0]._entry.path]

    _drive(window, steps)


def _written(window):
    conn = window.session_conn
    return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}


def _press(wizard, which):
    QTest.mouseClick(wizard.button(getattr(QWizard.WizardButton, which)), LEFT)
    QApplication.processEvents()


def _fill_second_page(wizard, monkeypatch, tmp_path):
    """One person and one object with an imported marker body, by the page's buttons."""
    body = tmp_path / "bokken.yaml"
    body.write_text(BODY_YAML, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(body), ""))
    page = wizard.currentPage()
    QTest.mouseClick(page._add_person_btn, LEFT)
    QTest.mouseClick(page._add_object_btn, LEFT)
    page._objects[0].name.setText("Bokken")
    QTest.mouseClick(page._import_btn, LEFT)
    assert page._objects[0].choice.currentText() == "bokken"
    return page


@pytest.mark.parametrize("leave, second_page", [
    ("cancel", False), ("close", False), ("cancel", True), ("close", True), ("escape", True)])
def test_leaving_the_wizard_writes_nothing(window, monkeypatch, tmp_path, leave, second_page):
    before = _written(window)

    def steps(wizard):
        _add_videos(wizard)
        if second_page:
            _press(wizard, "NextButton")
            _fill_second_page(wizard, monkeypatch, tmp_path)
            assert _written(window) == before
        if leave == "cancel":
            _press(wizard, "CancelButton")
        elif leave == "close":
            wizard.close()
        else:
            QTest.keyClick(wizard, Qt.Key.Key_Escape)
        assert not wizard.isVisible()

    _drive(window, steps)

    assert _written(window) == before
    assert not window.session_conn.in_transaction


def test_back_then_next_creates_one_capture(window, monkeypatch, tmp_path):
    def steps(wizard):
        panel, _rows = _add_videos(wizard)
        panel._label_edit.setText("first name")
        _press(wizard, "NextButton")
        _fill_second_page(wizard, monkeypatch, tmp_path)
        _press(wizard, "BackButton")
        assert wizard.currentPage() is not None and wizard.currentId() == wizard.pageIds()[0]
        panel._label_edit.setText("second name")
        _press(wizard, "NextButton")
        page = wizard.currentPage()
        assert [r.name.text() for r in page._persons + page._objects] == ["Person 1", "Bokken"]
        _press(wizard, "FinishButton")

    _drive(window, steps)

    written = _written(window)
    assert [written[t] for t in ("captures", "capture_videos", "capture_persons",
                                 "capture_objects", "marker_body_definitions",
                                 "session_cameras")] == [1, 2, 1, 1, 1, 2]
    assert window.session_conn.execute("SELECT label FROM captures").fetchone()[0] == "second name"
    video_hasher().shutdown()


def test_a_failing_write_leaves_nothing_and_can_be_retried(window, monkeypatch, tmp_path):
    before = _written(window)
    insert = manage_subject.insert_capture_object

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(manage_subject, "insert_capture_object", fail)  # the last write

    def steps(wizard):
        _add_videos(wizard)
        _press(wizard, "NextButton")
        page = _fill_second_page(wizard, monkeypatch, tmp_path)
        _press(wizard, "FinishButton")
        assert wizard.isVisible()
        assert page._error_label.text() == "Nothing was saved. disk is full"
        assert _written(window) == before and not window.session_conn.in_transaction
        monkeypatch.setattr(manage_subject, "insert_capture_object", insert)
        _press(wizard, "FinishButton")
        assert not wizard.isVisible()

    _drive(window, steps)

    assert _written(window)["captures"] == 1 and _written(window)["capture_objects"] == 1
    video_hasher().shutdown()


def test_videos_that_cannot_be_written_are_told_on_the_videos_page(window, monkeypatch):
    before = _written(window)
    from posetrak.analysis import native_video

    def refuse(path):
        raise ValueError("unsupported picture orientation")

    monkeypatch.setattr(native_video, "file_view", refuse)

    def steps(wizard):
        _add_videos(wizard)
        _press(wizard, "NextButton")
        page = wizard.currentPage()
        assert wizard.currentId() == wizard.pageIds()[0]
        assert "unsupported picture orientation" in page._error_label.text()

    _drive(window, steps)

    assert _written(window) == before and not window.session_conn.in_transaction
