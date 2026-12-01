# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The step strip on the capture page: its windows, what it shows after them, and
what the page keeps under Advanced."""
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from app.setup import page_extrinsics, page_sync, solutions_dialog, wand_sync_dialog
from app.ui.content_panels import CapturePanel
from app.ui.main_window import MainWindow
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
    ("none", {"Find timing from wand…": "wand", "Set manually…": "manual",
              "Details…": "solutions"}),
    ("manual", {"Find from wand instead…": "wand", "Edit manually…": "manual",
                "Details…": "solutions"}),
    ("wand", {"Find again from wand…": "wand", "Details…": "solutions"}),
    ("old", {"Find timing from wand…": "wand", "Details…": "solutions"}),
])
def test_every_window_opens_from_the_strip(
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
    for text, window in presses.items():
        opened.clear()
        _press(qapp, panel, text)
        assert opened == [window], text


def test_page_follows_a_calibration_made_in_the_window(
        qapp, conn, videos, open_panel, monkeypatch):
    _select(conn, _import_policy(conn, videos))
    panel = open_panel()
    changes = []
    panel.data_changed.connect(lambda: changes.append(1))
    assert panel._steps.state.positions.state == "no calibration"
    assert _filled(panel) == ["Control points and markers…"]  # no registry for the wand

    monkeypatch.setattr(page_extrinsics, "open_calibration_window",
                        lambda *_args: _calibrate(conn, "ab"))
    _press(qapp, panel, "Control points and markers…")

    assert panel._steps.state.positions.state == "✓ 2 of 2 cameras"
    assert changes == [1] and _filled(panel) == []
    assert not panel._calibrations.isVisible()

    _press(qapp, panel, "Change…")
    assert panel._calibrations.isVisible()
    _press(qapp, panel, "Close")
    assert not panel._calibrations.isVisible()


def test_message_about_a_missing_camera_is_dismissed_per_calibration(
        qapp, tmp_path, conn, videos, open_panel):
    _select(conn, _import_policy(conn, videos))
    conn.execute("INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
                 "first_video_frame,last_video_frame,actual_fps) "
                 "VALUES ('video-c','capture','cam-c','none.mp4',0,9,30.0)")
    _calibrate(conn, "ab")
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    panel = open_panel(settings=settings)
    assert panel._steps.state.message.headline == "cam-c is not in the calibration in use."

    _press(qapp, panel, "Dismiss")
    assert panel._steps.state.message is None
    assert panel._steps.state.positions.state == "⚠ 2 of 3 cameras"
    assert open_panel(settings=settings)._steps.state.message is None

    _calibrate(conn, "ab", "newer")
    assert open_panel(settings=settings)._steps.state.message is not None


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


def test_manual_sync_under_advanced_says_why_it_cannot_be_used(
        qapp, conn, videos, open_panel, opened):
    panel = open_panel()
    panel._sections.open_section("advanced")
    qapp.processEvents()
    _press(qapp, panel, "Set up manually…")
    _press(qapp, panel, "Timing details…")
    assert opened == ["manual", "solutions"] and panel._sync_hint.text() == ""

    _select(conn, _import_policy(conn, videos))
    panel = open_panel()
    panel._sections.open_section("advanced")
    qapp.processEvents()
    assert not _button(panel, "Set up manually…").isEnabled()
    assert panel._sync_hint.isVisible() and "wand timing" in panel._sync_hint.text()
    assert panel._config_row.isVisible()


def test_a_trial_opens_from_the_strip(qapp, conn, videos, open_panel):
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) "
                 "VALUES ('trial','capture','Walk',0.1,1.0)")
    panel = open_panel()
    asked = []
    panel.navigate_trial.connect(asked.append)
    _press(qapp, panel, "Open Walk")
    assert asked == ["trial"]


def test_main_window_shows_the_trial_opened_on_the_capture_page(qapp, tmp_path, conn):
    conn.execute("DELETE FROM capture_videos")
    conn.execute("INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) "
                 "VALUES ('trial','capture','Walk',0.1,1.0)")
    conn.commit()
    window = MainWindow(None)
    try:
        assert window.open_session_file(tmp_path / "session.db")
        window._tree.restore_selection("capture")
        capture = window._content.currentWidget()
        _button_hidden, = [b for b in capture.findChildren(QPushButton)
                           if b.text() == "Open Walk"]
        _button_hidden.click()
        assert window._tree._current_id() == "trial"
    finally:
        window.close()
