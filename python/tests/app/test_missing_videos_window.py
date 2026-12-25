# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The windows for a capture's missing videos: states, skipping, searching and adding files."""
import errno
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QMessageBox, QPushButton

from app.setup import camera_registry
from app.setup.db_context import DBContext
from app.setup.page_sync import SyncWidget
from app.ui import missing_videos as ui
from app.ui.capture_steps import Action
from app.ui.content_panels import CapturePanel
from app.ui.main_window import MainWindow
from app.ui.missing_videos import AddVideoDialog, MissingVideosDialog, VideosLook
from posetrak.db import missing_videos as mv
from posetrak.db.db import create_registry
from tests.app.conftest import wait_until
from tests.db.test_missing_videos import START, cap  # noqa: F401
from tests.db.transfer_fixture import insert

YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


@pytest.fixture(autouse=True)
def tasks_end():
    """No task of one test runs into the next."""
    yield
    ui._wait_for_tasks()


@pytest.fixture
def asked(monkeypatch):
    """The questions asked; each is answered with the first of ``answers``, or Yes."""
    class Asked(list):
        answers = []

    asked = Asked()

    def question(_parent, _title, text, *_buttons):
        asked.append(text)
        return asked.answers.pop(0) if asked.answers else YES

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def _settled(qapp, window):
    wait_until(qapp, lambda: window._task is None)
    return window


@pytest.fixture
def window(qapp, cap):  # noqa: F811
    window = MissingVideosDialog(cap.conn, "cap")
    window.show()
    yield _settled(qapp, window)
    window._closing = True
    window.close()


def _rows(window):
    """Camera -> what its row says and the buttons it has."""
    rows = {}
    for row in range(window._grid.rowCount()):
        widgets = [item.widget() for column in range(6) if (item := window._grid.itemAtPosition(row, column))]
        if widgets:
            rows[widgets[0].text()] = [w.text() for w in widgets if isinstance(w, QLabel)][1:], [
                w.text() for w in widgets if isinstance(w, QPushButton)]
    return rows


def _press(qapp, window, camera, text):
    for row in range(window._grid.rowCount()):
        widgets = [item.widget() for column in range(6) if (item := window._grid.itemAtPosition(row, column))]
        if widgets and widgets[0].text() == camera:
            next(w for w in widgets if w.text() == text).click()
            return _settled(qapp, window)
    raise AssertionError(camera)


def _choose(monkeypatch, path):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(path), ""))


def _matches(window):
    """Camera column -> (file, ticked, reason) of each proposal; and the files that are none."""
    items = [window.found.topLevelItem(i) for i in range(window.found.topLevelItemCount())]
    proposals = {i.text(0): (i.text(1), i.checkState(0) is Qt.CheckState.Checked, i.text(3))
                 for i in items if i.data(0, Qt.ItemDataRole.UserRole)}
    rest = {i.child(n).text(1): i.child(n).text(3) for i in items for n in range(i.childCount())}
    return proposals, rest


def test_every_camera_has_its_state_and_what_can_be_done(qapp, cap, window):  # noqa: F811
    rows = _rows(window)
    assert window.summary_label.text() == "Videos of 1 of 3 cameras"
    assert rows["cam_a"] == (["has a video", rows["cam_a"][0][1], ""], [])
    assert rows["cam_b"][0][0] == "copy failed" and "B1.MP4" in rows["cam_b"][0][2]
    assert rows["cam_c"][0][0] == "missing" and rows["cam_c"][0][1].startswith("recorded ")
    assert rows["cam_b"][1] == rows["cam_c"][1] == ["Choose file…", "Skip"]
    # The command says the same.
    said = cap.run("missing")[1]
    assert f"cam_c: missing, {rows['cam_c'][0][1]}: {rows['cam_c'][0][2]}" in said

    _press(qapp, window, "cam_c", "Skip")
    assert window.summary_label.text() == "Videos of 1 of 3 cameras, 1 skipped" and cap.states()["cam_c"] == "skipped"
    assert _rows(window)["cam_c"][0][0] == "skipped" and _rows(window)["cam_c"][1] == ["Choose file…", "Undo skip"]
    _press(qapp, window, "cam_c", "Undo skip")
    assert cap.states()["cam_c"] == "missing" and not window.changed


def test_only_certain_matches_are_ticked_and_added(qapp, cap, window):  # noqa: F811
    cap.on_card("C1.MP4", at=START + 1, shade=9)  # no serial number: only a person can tell
    cap.on_card("other-take.MP4", serial="SB", seconds=8)
    window.search(cap.card)
    _settled(qapp, window)
    proposals, rest = _matches(window)
    assert proposals == {"✓ cam_b": ("B1.MP4", True, "it is the file the camera listed"),
                         "? cam_c": ("C1.MP4", False, "length and time of day match")}
    assert "another take" in rest["other-take.MP4"]
    assert len(cap.videos()) == 1 and window.add_button.text() == "Add 1 video"
    window.found.topLevelItem(1).setCheckState(0, Qt.CheckState.Checked)
    assert window.add_button.text() == "Add 2 videos"
    window.add_button.click()
    _settled(qapp, window)
    assert set(cap.states().values()) == {"video"} and window.changed
    assert (cap.folder / "cam_b/100CAM/B1.MP4").is_file() and cap.lost.is_file()
    assert "cam_b: B1.MP4 was added." in window.result_label.text() and not window.timing_button.isHidden()
    assert window.found.isHidden()
    window.timing_button.click()
    assert window.timing_wanted and not window.isVisible()


def test_nothing_found_is_said(qapp, cap, window, tmp_path):  # noqa: F811
    (tmp_path / "empty").mkdir()
    window.search(tmp_path / "empty")
    _settled(qapp, window)
    assert "no video of the cameras above" in window.result_label.text() and not window.add_button.isEnabled()


def test_a_file_that_seems_wrong_is_added_only_after_asking(qapp, cap, window, monkeypatch, asked):  # noqa: F811
    _choose(monkeypatch, cap.on_card("x.MP4", serial="SA", shade=5))
    asked.answers = [NO]
    _press(qapp, window, "cam_b", "Choose file…")
    assert "recorded by cam_a" in asked[0] and len(cap.videos()) == 1
    assert "was not added" in window.result_label.text()
    _press(qapp, window, "cam_b", "Choose file…")
    assert len(asked) == 2 and len(cap.videos()) == 2 and "was added" in window.result_label.text()


def test_other_problems_are_explained_and_not_asked_about(qapp, cap, window, monkeypatch, asked):  # noqa: F811
    cap.lost.write_bytes(b"no video")
    _choose(monkeypatch, cap.lost)
    _press(qapp, window, "cam_c", "Choose file…")
    assert "cannot be read as a video" in window.result_label.text() and not asked and len(cap.videos()) == 1


def test_a_file_in_no_mode_of_the_camera_asks_for_one(qapp, cap, window, monkeypatch, asked):  # noqa: F811
    _choose(monkeypatch, cap.on_card("strange.MP4", size=(32, 32), shade=6))
    offered = []
    monkeypatch.setattr(QInputDialog, "getItem", lambda _p, _t, _l, names, *a: (offered.append(names), (names[0], True))[1])
    cap.conn.execute("UPDATE capture_events SET camera_mode_id = NULL")
    insert(cap.conn, "camera_modes", id="mode-60", camera_model_id="m", width_px=128, height_px=96, nominal_fps=60)
    cap.conn.commit()
    _press(qapp, window, "cam_c", "Choose file…")
    assert offered == [["128x96 at 60 fps", "64x48 at 30 fps"]] and "Note: the file is 32x32" in window.result_label.text()
    assert cap.videos("camera_mode_id, verify_status")[1] == ("mode-60", "mode_mismatch")


def test_a_file_can_be_used_where_it_is_but_not_on_a_card(qapp, cap, window, monkeypatch):  # noqa: F811
    _choose(monkeypatch, cap.lost)
    window.in_place_button.setChecked(True)
    _press(qapp, window, "cam_b", "Choose file…")
    assert cap.videos()[1][1] == cap.lost.as_posix() and "does not come along" in window.result_label.text()
    monkeypatch.setattr(ui, "is_removable", lambda path: True)
    _choose(monkeypatch, cap.on_card("C1.MP4", shade=9))
    _press(qapp, window, "cam_c", "Choose file…")
    assert cap.videos()[2][1] == (cap.folder / "cam_c" / "C1.MP4").as_posix()


def test_the_note_about_the_copy_list_is_shown(qapp, cap, window, monkeypatch):  # noqa: F811
    monkeypatch.setattr(mv.offload_manifest, "record", lambda *a: (_ for _ in ()).throw(PermissionError("protected")))
    _choose(monkeypatch, cap.lost)
    _press(qapp, window, "cam_b", "Choose file…")
    assert "was added. Note: the video was added, but the copy list" in window.result_label.text()


def _slow_copy(monkeypatch):
    """Hold the first copy in its middle until it is cancelled; the event says that it is there."""
    there, real = threading.Event(), mv._copy

    def copy(source, target, sha256, progress, cancelled):
        def held():
            if target.with_name(target.name + ".partial").exists():
                there.set()
                while not cancelled():
                    time.sleep(0.005)
            return cancelled()
        real(source, target, sha256, progress, held)

    monkeypatch.setattr(mv, "_copy", copy)
    return there


def test_cancel_in_the_middle_of_a_copy_leaves_nothing(qapp, cap, window, monkeypatch):  # noqa: F811
    before, there = cap.files(), _slow_copy(monkeypatch)
    window.search(cap.card)
    _settled(qapp, window)
    window.add_button.click()
    wait_until(qapp, there.is_set)
    qapp.processEvents()
    assert "Copying B1.MP4" in window.status.text() and not window.add_button.isEnabled()
    window.cancel_button.click()
    _settled(qapp, window)
    assert cap.files() == before and len(cap.videos()) == 1 and cap.lost.is_file()
    assert "cancelled" in window.result_label.text() and not window.changed


def test_closing_during_a_copy_asks_and_leaves_nothing(qapp, cap, window, monkeypatch, asked):  # noqa: F811
    before, there = cap.files(), _slow_copy(monkeypatch)
    _choose(monkeypatch, cap.lost)
    window.add_files([ui.Request("inst-b", "cam_b", cap.lost)])
    wait_until(qapp, there.is_set)
    asked.answers = [NO]
    window.close()
    assert window.isVisible() and len(asked) == 1 and not window._task.cancelled()
    window.close()
    wait_until(qapp, lambda: not window.isVisible())
    assert cap.files() == before and len(cap.videos()) == 1


def test_a_window_closed_while_a_drive_does_not_answer_does_not_wait(qapp, cap, monkeypatch):  # noqa: F811
    release = threading.Event()
    monkeypatch.setattr(ui, "capture_cameras", lambda *a: (release.wait(20), [])[1])
    window = MissingVideosDialog(cap.conn, "cap")
    window.show()
    qapp.processEvents()
    started = time.monotonic()
    window.close()
    assert not window.isVisible() and time.monotonic() - started < 1
    release.set()


def test_a_full_disk_is_said_and_leaves_nothing(qapp, cap, window, monkeypatch):  # noqa: F811
    before = cap.files()
    monkeypatch.setattr(mv.os, "fsync", lambda _: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space")))
    _choose(monkeypatch, cap.lost)
    _press(qapp, window, "cam_b", "Choose file…")
    assert window.result_label.text() == "cam_b: B1.MP4 was not added: the disk is full"
    assert cap.files() == before and not window.changed


def test_a_drive_removed_while_it_is_searched_is_said(qapp, cap, window, monkeypatch):  # noqa: F811
    real = mv.read_file

    def read(path):
        cap.card.rename(cap.card.with_name("gone"))
        return real(path)

    monkeypatch.setattr(mv, "read_file", read)
    window.search(cap.card)
    _settled(qapp, window)
    assert "was the drive removed?" in window.result_label.text() and window.found.isHidden()


def test_a_new_drive_is_offered_and_not_searched(qapp, cap, monkeypatch):  # noqa: F811
    connected = {"C:\\"}
    monkeypatch.setattr(ui, "DRIVE_POLL_S", 0.02)
    monkeypatch.setattr(ui, "drives", lambda: set(connected))
    window = MissingVideosDialog(cap.conn, "cap")
    window.show()
    _settled(qapp, window)
    time.sleep(0.1)
    qapp.processEvents()
    assert window.drive_button.isHidden()
    connected.add(str(cap.card))
    wait_until(qapp, lambda: not window.drive_button.isHidden())
    assert window.drive_label.text() == f"{cap.card} was connected." and window._task is None and window.found.isHidden()
    window.drive_button.click()
    _settled(qapp, window)
    assert "✓ cam_b" in _matches(window)[0] and window.drive_button.isHidden()
    window.close()
    assert window._watcher.cancelled()


def test_the_drives_of_this_computer_can_be_listed():
    assert any(Path(__file__).is_relative_to(drive) for drive in ui.drives())


# --- adding a video of any camera -------------------------------------------------------------------------


def _add_dialog(qapp, cap, camera, path, registry=None):  # noqa: F811
    window = AddVideoDialog(cap.conn, "cap", registry)
    window.show()
    _settled(qapp, window)
    assert window.camera_box.currentIndex() == -1 and not window.add_button.isEnabled()
    window.file_edit.setText(str(path))
    window.camera_box.setCurrentIndex(next(i for i in range(window.camera_box.count())
                                           if window.camera_box.itemText(i).startswith(camera)))
    assert window.add_button.isEnabled()
    window.add_button.click()
    return _settled(qapp, window)


def test_a_video_of_a_camera_of_the_capture(qapp, cap):  # noqa: F811
    window = _add_dialog(qapp, cap, "cam_b (copy failed)", cap.lost)
    assert window.changed and not window.isVisible()  # there is nothing to read, so it closes
    assert cap.videos("camera_instance_id, camera_mode_id, intrinsics_calibration_id")[1] == ("inst-b", "mode-30", "lens-30")


def test_a_refused_video_after_an_added_one_is_explained(qapp, cap, asked):  # noqa: F811
    window = AddVideoDialog(cap.conn, "cap")
    window.show()
    _settled(qapp, window)
    window.in_place_button.setChecked(True)  # its note keeps the window open
    window.add_files([ui.Request("inst-b", "cam_b", cap.lost)])
    _settled(qapp, window)
    assert window.changed and window.isVisible()
    wrong = cap.on_card("x.MP4", serial="SA", shade=5)
    window.file_edit.setText(str(wrong))
    asked.answers = [NO]
    window.add_files([ui.Request("inst-c", "cam_c", wrong)])
    _settled(qapp, window)
    assert window.isVisible() and window.file_edit.text() == str(wrong)
    assert "was not added" in window.result_label.text() and "recorded by cam_a" in window.result_label.text()
    window.close()


def test_a_video_of_another_camera_of_the_session(qapp, cap):  # noqa: F811
    _add_dialog(qapp, cap, "cam_d", cap.on_card("D1.MP4", shade=4)).close()
    assert cap.states()["cam_d"] == "video" and cap.videos("camera_mode_id")[-1] == ("mode-30",)
    assert cap.conn.execute("SELECT COUNT(*) FROM camera_instances").fetchone()[0] == 4


def test_a_video_of_a_camera_only_the_registry_has(qapp, cap, tmp_path):  # noqa: F811
    registry = create_registry(tmp_path / "registry.db")
    insert(registry, "camera_models", id="m2", manufacturer="x", model_name="z")
    insert(registry, "camera_modes", id="mode-z", camera_model_id="m2", width_px=64, height_px=48, nominal_fps=30)
    insert(registry, "camera_instances", id="inst-z", camera_model_id="m2", label="cam_z")
    registry.commit()
    _add_dialog(qapp, cap, "cam_z", cap.on_card("Z1.MP4", shade=4), registry=registry).close()
    registry.close()
    assert cap.videos("camera_instance_id, camera_mode_id")[-1] == ("inst-z", "mode-z")


def test_a_camera_new_to_the_registry_can_be_chosen_once_it_is_made(qapp, cap, tmp_path, monkeypatch):  # noqa: F811
    registry = create_registry(tmp_path / "registry.db")

    def make(_dialog):
        insert(registry, "camera_models", id="m2", manufacturer="x", model_name="z")
        insert(registry, "camera_modes", id="mode-z", camera_model_id="m2", width_px=64, height_px=48, nominal_fps=30)
        insert(registry, "camera_instances", id="inst-z", camera_model_id="m2", label="borrowed")
        registry.commit()

    monkeypatch.setattr(camera_registry.CameraRegistryWidget, "exec", make)
    window = _settled(qapp, AddVideoDialog(cap.conn, "cap", registry))
    assert window.camera_box.findText("borrowed") < 0
    window.manage_button.click()
    _settled(qapp, window)
    assert window.camera_box.findText("borrowed") >= 0
    window.close()
    registry.close()


def test_the_sync_page_adds_a_video_with_its_camera(qapp, cap, monkeypatch):  # noqa: F811
    def add(dialog):
        _settled(qapp, dialog)
        dialog.add_files([ui.Request("inst-b", "cam_b", cap.lost)])
        _settled(qapp, dialog)

    monkeypatch.setattr(AddVideoDialog, "exec", add)
    page = SyncWidget(DBContext(cap.conn, "s"), "cap")
    try:
        page._add_video_btn.click()
        assert [page._ref_combo.itemText(i) for i in range(page._ref_combo.count())] == ["cam_a", "cam_b"]
        assert "The video was added" in page._status_label.text()
    finally:
        page.shutdown()


# --- the capture page -------------------------------------------------------------------------------------


def test_cameras_without_a_video_are_given_up_on_the_capture_page(qapp, cap, monkeypatch):  # noqa: F811
    answers = [QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes]
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or answers.pop(0))
    panel = CapturePanel(cap.conn, "cap", cap.path)
    try:
        def missing():
            wait_until(qapp, lambda: not panel._videos.busy)
            return [line for line in panel._steps.state.lines if "missing" in line.headline]

        assert panel._steps.state.lines[0].headline != "All ready"
        lines = missing()
        assert " ".join(line.headline for line in lines).count("cam_") == 2
        for _ in range(2):  # refused, then confirmed
            cameras = [c for line in missing() for c in line.buttons[1].cameras]
            panel._on_step_action(Action.NO_VIDEO, tuple(cameras))
        assert "cam_b" in asked[1] and "cam_c" in asked[1]
        assert missing() == [] and cap.states()["cam_b"] == "skipped"
        assert "2 skipped" in panel._steps.state.videos.state
    finally:
        panel.shutdown()


def test_a_camera_that_cannot_be_given_up_is_said(qapp, cap):  # noqa: F811
    look = VideosLook(cap.conn, "cap")
    wait_until(qapp, lambda: not look.busy)
    look.refresh(skip=("inst-a",))
    wait_until(qapp, lambda: not look.busy)
    assert "has a video in the capture" in look.problem and len(look.cameras) == 3


@pytest.mark.parametrize("timing", [False, True])
def test_the_page_shows_the_added_video_and_opens_the_timing_window(qapp, cap, monkeypatch, timing):  # noqa: F811
    monkeypatch.setattr(MainWindow, "_restore_tree_selection", lambda *a: None)
    opened = []
    monkeypatch.setattr(CapturePanel, "_open_create_wand_sync", lambda panel: opened.append(len(panel._video_cells)))

    def add(dialog):
        _settled(qapp, dialog)
        dialog.add_files([ui.Request("inst-b", "cam_b", cap.lost)])
        _settled(qapp, dialog)
        if timing:
            dialog.timing_button.click()

    monkeypatch.setattr(MissingVideosDialog, "exec", add)
    window = MainWindow(create_registry(cap.tmp / "registry.db"))
    try:
        assert window.open_session_file(cap.path)
        window._show_capture("cap")
        window._content.widget(1)._on_step_action(Action.FIND_VIDEOS)
        assert [c.label for c in window._content.widget(1)._video_cells] == ["cam_a", "cam_b"]
        assert opened == ([2] if timing else [])
    finally:
        window.close()
