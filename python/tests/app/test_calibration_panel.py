# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The calibration panel of the capture page, driven through its real buttons."""

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QLabel, QPushButton

from app.setup import box_video_dialog, page_extrinsics, wand_extrinsics_dialog
from app.ui.calibration_panel import (
    CalibrationPanel, Method, UseCalibrationDialog, method_refusals,
)
from app.ui.content_panels import CapturePanel
from posetrak.db.calibrations import local_time
from posetrak.db.capture_status import TimingKind, TimingStatus
from tests.app.test_policy_scrub import _import_policy, _select, _session

_WAND = TimingStatus(TimingKind.WAND, "c", "policy-time-map-v2", None, True, 2, 2)


@pytest.fixture
def videos(review_videos):
    return review_videos


@pytest.fixture
def conn(tmp_path, videos):
    conn = _session(tmp_path, videos)
    conn.execute("INSERT INTO captures(id,session_id,capture_number,label) "
                 "VALUES ('earlier','session',9,'Calibration take')")
    _select(conn, _import_policy(conn, videos))
    conn.commit()
    yield conn
    conn.close()


def _calibration(conn, key, cameras="ab", source="earlier", provisional=0, at="2026-01-02"):
    conn.execute(
        "INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at,method,source_capture_id,"
        "source_capture_label,floor,provisional) VALUES (?,'session',?,'rig-anchor',?,"
        "(SELECT label FROM captures WHERE id=?),0,?)", (key, at, source, source, provisional))
    for letter in cameras:
        conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,"
                     "R,t,fit_px) VALUES (?,?,zeroblob(72),zeroblob(24),2.25)",
                     (key, f"cam-{letter}"))
    conn.commit()


def _in_use(conn):
    return conn.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id='capture'").fetchone()[0]


@pytest.fixture
def page(qapp, tmp_path, conn):
    panels = []

    def make():
        panel = CapturePanel(conn, "capture", tmp_path / "session.db")
        panels.append(panel)
        panel.resize(1100, 700)
        panel.show()
        qapp.processEvents()
        return panel

    yield make
    for panel in panels:
        panel.shutdown()
        panel.close()


def _click(qapp, button):
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    qapp.processEvents()


def _row(panel: CalibrationPanel, key):
    return [c.calibration_id for c in panel.calibrations].index(key)


def _use_button(panel: CalibrationPanel, key):
    return panel.table.cellWidget(_row(panel, key), 5)


def _cells(panel: CalibrationPanel, key):
    return [panel.table.item(_row(panel, key), column).text() for column in range(5)]


def _answer(qapp, button_of, seen, *, consent=False):
    """Click the real use *button_of* and answer the question that opens."""

    def answer():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, UseCalibrationDialog), dialog
        seen.append(dialog_text(dialog))
        if consent:
            _click(qapp, dialog.consent)
        _click(qapp, button_of(dialog))
        if dialog.isVisible():  # a disabled button: give up
            seen.append("stayed open")
            dialog.reject()

    QTimer.singleShot(0, answer)


def dialog_text(dialog):
    return "\n".join([dialog.windowTitle(), *(w.text() for w in dialog.findChildren(QLabel)),
                      *(w.text() for w in dialog.findChildren(QPushButton))])


def test_another_captures_calibration_is_used_after_the_question(qapp, conn, page):
    _calibration(conn, "one", cameras="a")
    panel = page()
    listed = panel._calibrations
    assert not listed.isVisible()
    _click(qapp, next(b for b in panel._steps.findChildren(QPushButton) if b.text() == "Set camera positions…"))
    assert listed.isVisible()
    assert _cells(listed, "one")[1:] == [
        "Calibration take", "⚠ 1 of 2", "2.2 px", "⚠ no floor"]

    seen = []
    _answer(qapp, lambda d: d.cancel_button, seen)
    _click(qapp, _use_button(listed, "one"))
    assert _in_use(conn) is None
    for words in ("Use this calibration?", "<b>Calibration take</b>", "2026-01-02",
                  "1 of this capture's 2 cameras", "Have the cameras moved since then?",
                  "No stage markers are saved", "Not moved: use it"):
        assert words in seen[0], words

    changes = []
    panel.data_changed.connect(lambda: changes.append(1))
    _answer(qapp, lambda d: d.accept_button, seen)
    _click(qapp, _use_button(listed, "one"))
    assert _in_use(conn) == "one" and changes == [1]
    assert panel._steps.state.positions.state.endswith("1 of 2 cameras")
    assert not listed.isVisible()


def test_replacing_names_the_runs_and_needs_consent_for_the_lens(qapp, conn, page):
    _calibration(conn, "old", source="capture")
    _calibration(conn, "new", provisional=1, at="2026-01-03")
    conn.execute("UPDATE captures SET extrinsic_calibration_id='old' WHERE id='capture'")
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("INSERT INTO pose_observation_sequences(id,shot_id,sync_config_id,time_start_s,"
                 "time_end_s) VALUES ('seq','capture','x',0,1)")
    conn.execute("INSERT INTO tracking_runs(id,observation_sequence_id,tracker_config_id,"
                 "skeleton_id,extrinsic_calibration_id,sync_config_id,ran_at,posetrak_version,"
                 "active_camera_ids,marker_names,name) VALUES ('run','seq','t','s','old','x',"
                 "'2026-01-04T08:00:00Z','1','[]','[]','First take')")
    conn.commit()
    panel = page()
    assert not panel._calibrations.isVisible()
    _click(qapp, next(b for b in panel._steps.findChildren(QPushButton) if b.text() == "Change…"))
    listed = panel._calibrations
    assert listed.isVisible() and listed.table.item(_row(listed, "old"), 5).text() == "in use"
    assert _cells(listed, "old")[0].endswith(" *")

    seen = []
    _answer(qapp, lambda d: d.accept_button, seen)  # without the consent
    _click(qapp, _use_button(listed, "new"))
    assert _in_use(conn) == "old" and "stayed open" in seen
    for words in ("Replace the camera calibration?", "1 tracking run of this capture was made",
                  f"First take · {local_time('2026-01-04T08:00:00Z')}", "different world frames",
                  "Not moved: replace"):
        assert words in seen[0], words

    _answer(qapp, lambda d: d.accept_button, seen, consent=True)
    _click(qapp, _use_button(listed, "new"))
    assert _in_use(conn) == "new" and not listed.isVisible()


def test_rename_changes_the_list_and_the_step(qapp, conn, page, monkeypatch):
    _calibration(conn, "one")
    conn.execute("UPDATE captures SET extrinsic_calibration_id='one' WHERE id='capture'")
    conn.commit()
    panel = page()
    _click(qapp, next(b for b in panel._steps.findChildren(QPushButton) if b.text() == "Change…"))
    listed = panel._calibrations
    assert not listed.rename_button.isEnabled()
    listed.table.selectRow(0)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Studio", True))
    _click(qapp, listed.rename_button)
    assert _cells(listed, "one")[0] == "Studio" and listed.isVisible()
    assert panel._steps.state.positions.state.startswith("Studio")


def test_each_method_opens_its_window(qapp, conn, page, monkeypatch):
    conn.execute("INSERT INTO scene_marker_bodies(id,session_id,label,R,t,updated_at) "
                 "VALUES ('marker','session','tag',zeroblob(72),zeroblob(24),'now')")
    conn.commit()
    opened = []

    def window(name):
        class Window:
            def __init__(self, *args, **options):
                pass

            def exec(self):
                opened.append(name)
        return Window

    monkeypatch.setattr(page_extrinsics, "ExtrinsicsImportDialog", window("import"))
    monkeypatch.setattr(box_video_dialog, "BoxVideoDialog", window("box"))
    monkeypatch.setattr(wand_extrinsics_dialog, "WandExtrinsicsDialog", window("wand"))
    monkeypatch.setattr(page_extrinsics, "open_calibration_window",
                        lambda *_args: opened.append("control points"))
    panel = page()
    _click(qapp, next(b for b in panel._steps.findChildren(QPushButton) if b.text() == "Set camera positions…"))
    buttons = panel._calibrations.method_buttons
    # Wand timing: no box video yet, and no registry for the wand window here.
    assert not buttons[Method.BOX].isEnabled() and not buttons[Method.WAND].isEnabled()
    assert "does not work on wand timing yet" in (
        panel._calibrations.method_texts[Method.BOX].text())
    for method in (Method.CONTROL_POINTS, Method.STAGE_MARKERS, Method.IMPORT):
        _click(qapp, buttons[method])
    assert opened == ["control points", "control points", "import"]
    panel._open_method(Method.WAND)
    panel._open_method(Method.BOX)
    assert opened[-2:] == ["wand", "box"]


def test_methods_say_why_they_cannot_be_used():
    manual = TimingStatus(TimingKind.MANUAL, "c", "legacy", cameras_timed=2, cameras=2)
    none = TimingStatus(TimingKind.NONE, cameras=2)
    usable = lambda timing, **kw: {  # noqa: E731
        m for m, why in method_refusals(timing, **kw).items() if not why}
    plain = {"registry": True, "stage_markers": False}
    assert usable(_WAND, **plain) == {Method.WAND, Method.CONTROL_POINTS, Method.IMPORT}
    assert usable(manual, **plain) == {Method.BOX, Method.CONTROL_POINTS, Method.IMPORT}
    assert usable(none, **plain) == {Method.CONTROL_POINTS, Method.IMPORT}
    assert method_refusals(none, **plain)[Method.STAGE_MARKERS] == (
        "no stage markers saved in this session")


@pytest.mark.parametrize("accept", [False, True])
def test_an_import_asks_before_replacing_but_not_whether_cameras_moved(
        qapp, conn, accept):
    _calibration(conn, "old", source="capture")
    _calibration(conn, "imported", source=None, at="2026-01-03")
    conn.execute("UPDATE captures SET extrinsic_calibration_id='old' WHERE id='capture'")
    conn.commit()
    dialog = page_extrinsics.ExtrinsicsImportDialog(conn, "session", ["capture"])
    seen = []
    _answer(qapp, lambda d: d.accept_button if accept else d.cancel_button, seen)
    dialog._widget.imported.emit("imported")
    assert _in_use(conn) == ("imported" if accept else "old")
    assert "Replace the camera calibration?" in seen[0]
    assert "moved" not in seen[0] and "saved in the session either way" in seen[0]
    dialog.close()
