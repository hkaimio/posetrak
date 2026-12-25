# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The to-do lines and "Details" of the capture page: their windows, and what they show after them."""
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton

from app.setup import page_extrinsics, page_sync, solutions_dialog, wand_sync_dialog
from app.ui.content_panels import CapturePanel
from pipeline.capture import wand_ingestion
from posetrak.analysis import wand_demonstrator as demo
from tests.app.conftest import wait_until
from tests.app.test_policy_scrub import _import_policy, _legacy_config, _select, _session

_WINDOWS = {"wand": (wand_sync_dialog, "CreateWandSyncDialog"),
            "solutions": (solutions_dialog, "SolutionsDialog"),
            "manual": (page_sync, "SyncDialog"),
            "extrinsics": (page_extrinsics, "ExtrinsicsStatusDialog")}


def _stand_in(monkeypatch, name, on_exec):
    """Replace a window of the capture page: opening it only calls *on_exec*."""

    class Window:
        def __init__(self, *args, **options):
            pass

        def exec(self):
            on_exec()

    monkeypatch.setattr(*_WINDOWS[name], Window)


@pytest.fixture
def videos(review_videos):
    return review_videos


@pytest.fixture
def opened(monkeypatch):
    """Names of the windows opened, instead of showing them."""
    names = []
    for name in _WINDOWS:
        _stand_in(monkeypatch, name, lambda name=name: names.append(name))
    return names


@pytest.fixture
def conn(tmp_path, videos):
    conn = _session(tmp_path, videos)
    yield conn
    conn.close()


def _calibrate(conn, cameras, calibration="cal"):
    conn.execute("INSERT INTO extrinsic_calibrations(id,session_id,calibrated_at,method) "
                 "VALUES (?,'session','2026-01-02','rig-anchor')", (calibration,))
    for letter in cameras:
        conn.execute("INSERT INTO extrinsic_entries(extrinsic_calibration_id,camera_instance_id,"
                     "R,t) VALUES (?,?,zeroblob(72),zeroblob(24))", (calibration, f"cam-{letter}"))
    conn.execute("UPDATE captures SET extrinsic_calibration_id=? WHERE id='capture'",
                 (calibration,))


@pytest.fixture
def open_panel(qapp, tmp_path, conn):
    panels = []

    def make(**options):
        panel = CapturePanel(conn, "capture", tmp_path / "session.db", **options)
        panels.append(panel)
        panel.resize(1100, 700)
        panel.show()
        qapp.processEvents()
        return panel

    yield make
    for panel in panels:
        panel.shutdown()
        panel.close()


def _button(panel, text):
    found = [b for b in panel.findChildren(QPushButton) if b.text() == text and b.isVisible()]
    assert len(found) == 1, (text, [b.text() for b in panel.findChildren(QPushButton)
                                    if b.isVisible()])
    return found[0]


def _press(qapp, panel, text):
    QTest.mouseClick(_button(panel, text), Qt.MouseButton.LeftButton)
    qapp.processEvents()


def _filled(panel):
    return [b.text() for b in panel.findChildren(QPushButton)
            if b.property("primary") and b.isVisible()]


@pytest.mark.parametrize("timing, presses", [
    ("none", {"Find timing…": "wand", "Set manually…": "manual", "All timings…": "solutions"}),
    ("manual", {"Find timing…": "wand", "Edit manually…": "manual", "All timings…": "solutions"}),
    ("wand", {"Time again…": "wand", "All timings…": "solutions"}),
    ("old", {"Find timing…": "wand", "All timings…": "solutions"}),
])
def test_every_window_opens_from_details(
        qapp, conn, videos, open_panel, opened, timing, presses):
    if timing == "manual":
        _legacy_config(conn, videos)
    elif timing == "wand":
        _select(conn, _import_policy(conn, videos))
    elif timing == "old":
        conn.execute("INSERT INTO sync_configs(id,shot_id,format) "
                     "VALUES ('old','capture','policy-time-map-v1')")
    panel = open_panel()
    old = {"Set up sync…", "Create wand sync…", "Solutions…"}
    assert not old & {b.text() for b in panel.findChildren(QPushButton)}
    assert not any(b.text().startswith("Extrinsics") for b in panel.findChildren(QPushButton))
    panel._steps.details_button.click()
    for text, window in presses.items():
        opened.clear()
        qapp.processEvents()
        button = [b for b in panel.findChildren(QPushButton) if b.text() == text and b.isVisible()][-1]
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        assert opened == [window], text


def test_page_follows_a_calibration_made_in_the_window(
        qapp, conn, videos, open_panel, monkeypatch):
    _select(conn, _import_policy(conn, videos))
    panel = open_panel()
    changes = []
    panel.data_changed.connect(lambda: changes.append(1))
    assert panel._steps.state.lines[0].headline == "No camera positions"
    assert _filled(panel) == ["Set camera positions…"] and not panel._calibrations.isVisible()
    _press(qapp, panel, "Set camera positions…")
    assert _filled(panel) == ["Control points and markers…"]  # no registry for the wand

    monkeypatch.setattr(page_extrinsics, "open_calibration_window",
                        lambda *_args: _calibrate(conn, "ab"))
    _press(qapp, panel, "Control points and markers…")

    assert panel._steps.state.positions.state.endswith("2 of 2 cameras")
    wait_until(qapp, lambda: not panel._videos.busy)
    assert panel._steps.state.lines[0].headline == "All ready"
    panel._steps.details_button.click()
    qapp.processEvents()
    assert changes == [1] and _filled(panel) == []
    assert not panel._calibrations.isVisible()

    _press(qapp, panel, "Change…")
    assert panel._calibrations.isVisible()
    _press(qapp, panel, "Close")
    assert not panel._calibrations.isVisible()


def _unplaced(panel):
    return [line for line in panel._steps.state.lines if "no position" in line.headline]


def test_message_about_a_missing_camera_is_dismissed_per_calibration(
        qapp, tmp_path, conn, videos, open_panel):
    _select(conn, _import_policy(conn, videos))
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
                 "first_video_frame,last_video_frame,actual_fps) "
                 "VALUES ('video-c','capture','cam-c','none.mp4',0,9,30.0)")
    _calibrate(conn, "ab")
    conn.commit()  # the videos are looked at on another connection
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    panel = open_panel(settings=settings)
    wait_until(qapp, lambda: not panel._videos.busy)
    assert [line.headline for line in panel._steps.state.lines] == ["Video of cam-c missing", "cam-c has no position"]

    _press(qapp, panel, "Dismiss")
    assert not _unplaced(panel)
    assert panel._steps.state.positions.state.endswith("2 of 3 cameras")
    assert not _unplaced(open_panel(settings=settings))

    _calibrate(conn, "ab", "newer")
    assert _unplaced(open_panel(settings=settings))


def test_new_trial_is_filled_once_the_range_is_marked(qapp, conn, videos, open_panel):
    _select(conn, _import_policy(conn, videos))
    _calibrate(conn, "ab")
    panel = open_panel()
    panel._scrubber.load_timing()
    assert _filled(panel) == []
    panel._scrubber.seek_synced(0.5)
    _press(qapp, panel, "Mark Start")
    assert _filled(panel) == []
    panel._scrubber.seek_synced(1.0)
    _press(qapp, panel, "Mark End")
    assert _filled(panel) == ["New trial…"]


def test_nothing_is_offered_twice(qapp, conn, videos, open_panel):
    _select(conn, _import_policy(conn, videos))
    panel = open_panel()
    panel._sections.open_section("advanced")
    qapp.processEvents()
    texts = {b.text() for b in panel._sections.findChildren(QPushButton) if b.isVisible()}
    assert not texts & {"Set up manually…", "Timing details…", "Missing videos…"}
    assert {"Fix camera assignment…", "Set intrinsics…"} <= texts and panel._config_row.isVisible()


@pytest.fixture
def daemon(tmp_path):
    """Writes the state of the capture as a living daemon does."""
    root = wand_ingestion.default_root(tmp_path / "session.db")
    root.mkdir()
    lock = wand_ingestion._alive_lock(root)
    assert lock.acquire()

    def write(state, **values):
        demo.replace_json(wand_ingestion.state_path(root, "capture"),
                          dict(capture_id="capture", state=state, cameras=[], **values))

    yield write
    lock.release()


def _said(panel):
    line = panel._steps.state.lines[0]
    return line.headline, line.percent


def test_a_timing_of_the_daemon_is_shown_and_its_result_taken_at_the_same_moment(
        qapp, conn, videos, open_panel, daemon):
    _select(conn, _import_policy(conn, videos))
    conn.commit()
    panel = open_panel()
    panel._scrubber.load_timing()
    panel._scrubber.seek_synced(moment := panel._scrubber.current_timestamp + 0.1)
    daemon("running", percent=45, step="reading the videos")
    wait_until(qapp, lambda: _said(panel) == ("Timing…", 45))  # by its own look
    daemon("running", percent=60, step="reading the videos")
    panel._look_at_timing()
    assert _said(panel) == ("Timing…", 60)
    view = panel._video_view
    newer = _import_policy(conn, videos)
    conn.execute("UPDATE capture_sync_selections SET sync_config_id=? WHERE capture_id='capture'", (newer,))
    conn.commit()
    daemon("stored")
    panel._look_at_timing()
    assert _said(panel)[0] != "Timing…" and panel._status.timing.config_id == newer
    assert panel._video_view is not view and panel._scrubber.current_timestamp == pytest.approx(moment)


def test_a_result_waits_for_an_open_window_and_a_visible_page(qapp, conn, videos, open_panel, monkeypatch):
    panel = open_panel()
    _select(conn, wanted := _import_policy(conn, videos))
    window = QDialog(panel)
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: window)
    panel._look_at_timing()
    assert panel._status.timing.config_id != wanted
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: None)
    panel.hide()
    panel._look_at_timing()
    assert panel._status.timing.config_id != wanted
    panel.show()
    panel._look_at_timing()
    assert panel._status.timing.config_id == wanted


def test_a_state_that_cannot_be_read_just_now_changes_nothing(qapp, conn, open_panel, daemon, monkeypatch):
    panel = open_panel()
    daemon("running", percent=45, step="reading the videos")
    panel._look_at_timing()

    def refused(*_args):
        raise PermissionError("written just now")

    monkeypatch.setattr(wand_ingestion, "read_state", refused)
    panel._look_at_timing()
    assert _said(panel) == ("Timing…", 45)
