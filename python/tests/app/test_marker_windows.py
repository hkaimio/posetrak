# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The calibrate and mask-from-pose windows: that they choose their runs from the range, say why Run is blocked,
hand the form to the library functions of the commands, show progress, stop, and name the result."""
import time
from importlib.resources import files

import pytest

from app.ui import marker_windows as windows
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.markers import calibrate, placements
from posetrak.markers.calibrate import Cancelled
from tests.db.deletion_session import row
from tests.markers.test_placements import session  # noqa: F401


def _dots(conn, run, first_s, last_s, cameras=("v1", "v2")):
    for video in cameras:
        for f in range(round(first_s * 30), round(last_s * 30) + 1, 10):
            row(conn, "detection_keypoints", detection_run_id=run, shot_video_id=video, video_frame=f, region_type="dots")


def _pose(conn, run, first_s, last_s, **fields):
    row(conn, "tracking_runs", id=run, observation_sequence_id="seq", status="complete", **fields)
    for step in range(round((last_s - first_s) * 10) + 1):
        row(conn, "tracking_results", run_id=run, tracker_step=step, timestamp_s=first_s + step / 10, is_smoothed=1,
            tracking_lost=0)


class NoFrames:
    """``ToolFrames`` that shows nothing: the windows' own tests need no decoding."""

    def __new__(cls, *args):
        from PySide6.QtCore import QObject, Signal

        class Quiet(QObject):
            picture, failed = Signal(str, int, object), Signal(str, str)

            def use(self, sync_id): pass
            def show(self, t, labels): pass
            def close(self): pass
        return Quiet()


@pytest.fixture(autouse=True)
def no_decoding(monkeypatch):
    monkeypatch.setattr(windows, "ToolFrames", NoFrames)


@pytest.fixture
def world(session):  # noqa: F811
    conn, base, path = session
    body = import_skeleton_str(conn, (files("posetrak") / "data/skeletons/default_female.yaml").read_text("utf-8"),
                               name="body")
    row(conn, "detection_runs", id="dots-full", name="Dots 2", shot_id="capture", detector_type="aruco", status="complete",
        config_json='{"dot_detection": {}}', created_at="2026-01-02T10:00:00Z", time_start_s=100.0)
    row(conn, "detection_runs", id="dots-part", name="Dots 1", shot_id="capture", detector_type="aruco", status="complete",
        config_json='{"dot_detection": {}}', created_at="2026-01-03T10:00:00Z", time_start_s=150.0)
    _dots(conn, "dots-full", 100, 220)
    _dots(conn, "dots-part", 150, 160)
    row(conn, "detection_runs", id="poses", shot_id="capture", created_at="2026-01-01T09:00:00Z")
    row(conn, "pose_observation_sequences", id="seq", detection_run_id="poses")
    row(conn, "sequence_persons", sequence_id="seq", person_id=0, subject_id="person")
    _pose(conn, "run1", 100, 220, ran_at="2026-01-02T00:00:00Z", skeleton_id=body)
    row(conn, "seg_quality_runs", id="seg1", shot_id="capture", quality_source="pose-seeded", created_at="x",
        time_start_s=0, time_end_s=300)
    row(conn, "seg_quality_run_subjects", seg_quality_run_id="seg1", subject_id="person", label=1)
    for i in (1, 2):
        row(conn, "capture_videos", id=f"v{i}", shot_id="capture", last_video_frame=9000, actual_fps=30.0)
    conn.commit()
    return conn, base, path


def _rows(base_offset):
    return [placements.Row("p", "bone", base_offset, source="fitted", n_samples=10, n_windows=2, spread_m=0.004),
            placements.Row("q", "bone", (0.0, 0.0, 0.1), source="fitted", locked=True)]


def test_window_chooses_what_covers_the_range_and_offers_no_change_for_one_run(world, qapp):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    assert w.dots_line.value == "dots-full" and w.pose_line.value == "run1"
    assert w.dots_line.label.text().startswith("Dots 2 · 100–220 s · 2 Jan")
    assert not w.dots_line.button.isHidden() and w.pose_line.button.isHidden()      # two dot runs, one pose run
    assert "dots-full" in w.dots_line.label.toolTip() and "dots-full" not in w.dots_line.label.text()
    assert w.mask_line.value == "seg1" and not w.mask_line.button.isHidden()
    assert [c.property("module") for c in w.parts] == ["arm", "head", "leg", "torso"]
    assert w.run_button.isEnabled() and w.status.text() == "Ready" and not w.status.error
    assert [b.name for b in w.time.bands] == ["dots", "pose", "mask"]
    assert not w.stage.isHidden()      # the cameras are in the centre; no plan text
    assert w.why.text() == "" and set(w.stage.views) == {"v1", "v2"}


def test_a_range_not_covered_blocks_run_and_offers_the_covered_part(world, qapp):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(90, 120), dot_run="dots-part")
    assert not w.run_button.isEnabled() and w.status.text() == "Dots data is not available for the selected time range."
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(95, 230))
    assert w.dots_line.value == "dots-full"
    assert not w.run_button.isEnabled() and w.status.text() == "Dots and pose data cover only part of the selected time range."
    assert w.use_button.text() == "Use 100–220 s"
    w.use_button.click()
    assert w.time.range == (100, 220) and w.run_button.isEnabled() and w.use_button.isHidden()


def test_a_subject_without_parts_or_poses_says_so(world, qapp):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="thing", time_range=(111, 219))
    assert not w.run_button.isEnabled() and w.status.text().startswith("stick has no pose data")
    row(conn, "capture_subjects", id="thing", capture_id="capture", kind="object", label=2, name="stick", deleted=0) \
        if False else None
    assert not w.parts


def test_window_runs_the_command_function_and_names_the_set(world, qapp, monkeypatch):
    conn, base, path = world
    seen = {}

    def fake(conn_, subject, dot, pose, t0, t1, modules, **kw):
        seen.update(subject=subject, dot=dot, pose=pose, span=(t0, t1), modules=[m.name for m in modules], kw=kw)
        kw["progress"](1, 2)
        return placements.write_set(conn_, subject, "calibrate", base, _rows((0.1, 0.0, 0.0)), name=kw["name"]), []

    monkeypatch.setattr(calibrate, "calibrate_set", fake)
    asked = []
    monkeypatch.setattr(windows.QMessageBox, "question",
                        lambda *a: asked.append(a) or windows.QMessageBox.Yes)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    w.parts[0].setChecked(False)
    w.run_button.click()
    w.wait()
    qapp.processEvents()
    assert seen["span"] == (111, 219) and (seen["subject"], seen["dot"], seen["pose"]) == ("person", "dots-full", "run1")
    assert seen["modules"] == ["head", "leg", "torso"] and seen["kw"]["seg_run"] == "seg1"
    assert seen["kw"]["parent_set"] is None and seen["kw"]["include_locked"] is False
    screen = w.placements_window                     # the calibrate window ends on the placements screen
    assert asked[0][2] == "Use this skeleton as the default for Ann in this capture?"
    assert screen.set_id == w.set_id and not screen.status.error
    assert screen.status.text() == "Saved as Ann placements 1 · now Ann's default skeleton; Run tracker preselects it"
    assert screen.use_label.text() == "This set is in use." and screen.table.rowCount() >= 2
    assert conn.execute("SELECT default_skeleton_id FROM capture_persons WHERE id='person'").fetchone()[0] \
        == placements.load_set(conn, w.set_id)[0].skeleton_id


def test_stop_ends_the_worker_and_stores_nothing(world, qapp, monkeypatch):
    conn, _, path = world

    def slow(conn_, *a, cancelled, progress, **kw):
        while not cancelled():
            time.sleep(0.01)
        raise Cancelled()

    monkeypatch.setattr(calibrate, "calibrate_set", slow)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    w.run_button.click()
    assert w.run_button.text() == "Stop" and not w.side.isEnabled()
    w.run_button.click()
    w.wait()
    qapp.processEvents()
    assert w.status.text() == "Stopped; nothing was stored" and w.run_button.text() == "Run" and w.side.isEnabled()
    assert conn.execute("SELECT COUNT(*) FROM marker_placement_sets").fetchone()[0] == 0


def test_progress_line_follows_the_windows(world, qapp, monkeypatch):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    w.progress.start()
    w._progress(10, 20)
    assert "elapsed · about" in w.progress.text()
    w._progress(20, 20)
    assert w.status.text() == "Finishing…"
    w.progress.stop()


def test_result_rows_show_the_move_against_the_parent(world):
    conn, base, _ = world
    parent = placements.write_set(conn, "person", "calibrate", base, _rows((0.0, 0.0, 0.0)), name="a")
    child = placements.write_set(conn, "person", "calibrate", base, _rows((0.0, 0.03, 0.04)) + [
        placements.Row("r", "bone", (0, 0, 0), source="fitted")], parent_id=parent, name="b")
    rows = {r["slot"]: r for r in calibrate.result_rows(conn, child)}
    assert rows["p"]["move_mm"] == 50.0 and rows["q"]["state"] == "locked" and rows["q"]["move_mm"] == 0.0
    assert rows["r"]["state"] == "new" and rows["r"]["move_mm"] is None
    assert rows["p"]["samples"] == 10


def test_mask_window_hands_pairs_to_seg_from_pose(world, qapp, monkeypatch):
    conn, _, path = world
    from posetrak.detection import seg_from_pose as module
    seen = {}

    def fake(conn_, subjects, t0, t1, **kw):
        seen.update(subjects=[(s.id, s.pose_run, s.label) for s in subjects], span=(t0, t1), kw=kw)
        kw["progress"](0, 4)
        return "newrun"

    monkeypatch.setattr(module, "seg_from_pose", fake)
    w = windows.MaskWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    assert w.run_button.isEnabled() and [b.name for b in w.time.bands] == ["pose Ann"]
    w.cameras["cam1" if "cam1" in w.cameras else sorted(w.cameras)[0]].setChecked(False)
    w.run_button.click()
    w.wait()
    qapp.processEvents()
    assert seen["subjects"][0][:2] == ("person", "run1") and seen["span"] == (111, 219)
    assert len(seen["kw"]["skip_cameras"]) == 1 and seen["kw"]["seed_every"] == 5.0
    assert w.seg_run == "newrun"


def test_mask_window_starts_from_the_pose_run_it_is_given(world, qapp):
    conn, _, path = world
    from posetrak.db.run_names import CALIBRATION_POSE_VERSION
    _pose(conn, "calib", 100, 220, ran_at="2026-01-03T00:00:00Z", posetrak_version=CALIBRATION_POSE_VERSION)
    conn.commit()

    def chosen(**preset):
        w = windows.MaskWindow(conn, path, "capture", subject_id="person", time_range=(111, 219), **preset)
        return [line.value for sid, _n, _c, line, _k in w.rows if sid == "person"]

    assert chosen() == ["run1"] and chosen(pose_run="calib") == ["calib"]


def test_mask_window_blocks_a_range_the_pose_does_not_cover(world, qapp):
    conn, _, path = world
    w = windows.MaskWindow(conn, path, "capture", subject_id="person", time_range=(90, 230))
    assert not w.run_button.isEnabled() and w.status.text() == "Pose data covers only part of the selected time range."
    w.use_button.click()
    assert w.run_button.isEnabled()


def _trials(conn):
    for tid, name, a, b in (("t1", "trial1", 90.0, 230.0), ("t2", "trial2", 120.0, 160.0), ("t3", "trial3", 300.0, 310.0)):
        row(conn, "trials", id=tid, capture_id="capture", name=name, time_start_s=a, time_end_s=b)
    conn.commit()


def test_range_choice_lists_trials_clipped_to_what_the_runs_cover(world, qapp):
    conn, _, path = world
    _trials(conn)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    items = [(w.time.choice.itemText(i), w.time.choice.model().item(i).isEnabled()) for i in range(w.time.choice.count())]
    assert items == [("trial1 90–230 s (dots and pose cover only 100–220 s)", True), ("trial2 120–160 s", True),
                     ("trial3 300–310 s (no dots or pose data)", False), ("Custom", True)]
    assert w.time.choice.currentText() == "Custom"
    w.time.choice.setCurrentIndex(0)
    w.time.choice.activated.emit(0)
    assert w.time.range == (100.0, 220.0) and w.time.choice.currentText().startswith("trial1")
    assert w.time.playhead == 100.0 and w.run_button.isEnabled()
    w.time.start_box.setValue(105.0)
    w.time.start_box.editingFinished.emit()
    assert w.time.choice.currentText() == "Custom" and w.time.range == (105.0, 220.0)
    moved = []
    w.time.playhead_moved.connect(moved.append)
    w.time.handle_dragged.emit(130.0)              # a dragged range line shows its frame
    assert moved == [130.0] and w.time.playhead == 130.0


def test_window_opens_on_the_trial_it_was_opened_from_clipped(world, qapp):
    conn, _, path = world
    _trials(conn)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", trial_id="t1")
    assert w.time.range == (100.0, 220.0) and w.time.choice.currentText().startswith("trial1 90")
    assert w.run_button.isEnabled() and w.status.text() == "Ready"
    w2 = windows.CalibrateWindow(conn, path, "capture", subject_id="person", trial_id="t2", time_range=(125, 130))
    assert w2.time.range == (125.0, 130.0) and w2.time.choice.currentText() == "Custom"      # the dot view's range wins


def test_errors_are_red_and_the_status_says_it_once(world, qapp):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(50, 219))
    assert not w.run_button.isEnabled() and w.status.error and w.status.text() == "Dots and pose data cover only part of the selected time range."
    w.time.set_range(111, 219, emit=True)
    assert w.run_button.isEnabled() and not w.status.error and w.status.text() == "Ready"


def test_pictures_follow_the_playhead_and_the_timing(world, qapp, monkeypatch):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtGui import QColor, QImage

    made = []

    class Frames(QObject):
        picture, failed = Signal(str, int, object), Signal(str, str)

        def __init__(self, *args):
            super().__init__()
            self.args, self.timings, self.shown, self.closed = args, [], [], False
            made.append(self)

        def use(self, sync_id):
            self.timings.append(sync_id)

        def show(self, t, labels):
            self.shown.append((t, labels))

        def close(self):
            self.closed = True

    monkeypatch.setattr(windows, "ToolFrames", Frames)
    conn, _, path = world
    conn.execute("UPDATE detection_runs SET sync_config_id='sync1' WHERE id LIKE 'dots%'")
    conn.commit()
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    frames = made[0]
    assert frames.args[1] == "capture" and frames.timings[-1] == "sync1"
    assert frames.shown[-1] == (111, ["v1", "v2"])
    image = QImage(64, 36, QImage.Format_RGB32)
    image.fill(QColor("#304050"))
    frames.picture.emit("v1", 3, image)
    assert w.stage.views["v1"].image is not None and w.stage.views["v2"].image is None
    w.time.set_playhead(150.0)
    w.time.playhead_moved.emit(150.0)
    assert frames.shown[-1][0] == 150.0
    w.time.set_range(120, 200, emit=True)
    assert len(made) == 1                                # the same pictures, whatever the range
    frames.failed.emit("v1", "v1: no frame at 5 s\nmore")
    assert w.why.text() == "v1: no frame at 5 s"
    w.close()
    assert frames.closed


def test_mask_window_lists_trials_clipped_to_the_pose_of_the_ticked_subjects(world, qapp):
    conn, _, path = world
    _trials(conn)
    w = windows.MaskWindow(conn, path, "capture", subject_id="person", trial_id="t1")
    assert w.time.range == (100.0, 220.0) and w.status.text() == "Ready"            # opened on its trial, clipped to the pose
    texts = [w.time.choice.itemText(i) for i in range(w.time.choice.count())]
    assert texts == ["trial1 90–230 s (pose cover only 100–220 s)", "trial2 120–160 s",
                     "trial3 300–310 s (no pose data)", "Custom"]
    assert w.time.marks == [("trial1", 90.0, 230.0), ("trial2", 120.0, 160.0), ("trial3", 300.0, 310.0)]
    next(r for r in w.rows if r[0] == "person")[2].setChecked(False)                                                   # nothing ticked: trials as they are
    assert w.time.choice.itemText(0) == "trial1 90–230 s"


def test_messages_name_only_what_is_missing_and_say_no_run():
    assert windows.availability(["dots", "pose"]) == "Dots and pose data are not available for the selected time range."
    assert windows.availability(["pose"], partial=True) == "Pose data covers only part of the selected time range."
    assert windows.availability(["dots", "pose"], partial=True) == \
        "Dots and pose data cover only part of the selected time range."
    assert windows.availability(["pose"], subject="Ann") == "Pose data of Ann is not available for the selected time range."


def test_the_strip_holds_the_whole_capture_with_the_trials_marked_and_other_runs_faint(world, qapp):
    conn, _, path = world
    _trials(conn)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    assert w.time.limits[0] <= 90.0 and w.time.limits[1] >= 310.0           # the last trial is on the strip
    dots = next(b for b in w.time.bands if b.name == "dots")
    assert dots.spans == [(100.0, 220.0)] and dots.others == [(150.0, 160.0)]   # the run not used, faintly
    assert w.time.canvas.height() > w.time.RULER_H + 3 * w.time.ROW_H           # the row of trials is there
    box = w.time.start_box
    assert box.width() == w.time.end_box.width() == box.fontMetrics().horizontalAdvance("9999,999 s") + 20   # narrow


def test_a_range_with_neither_dots_nor_pose_says_both_are_not_available(world, qapp):
    conn, _, path = world
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(300, 310))
    assert w.status.error and w.status.text() == "Dots and pose data are not available for the selected time range."
    assert w.use_button.isHidden() and not w.run_button.isEnabled()
    m = windows.MaskWindow(conn, path, "capture", subject_id="person", time_range=(300, 310))
    assert m.status.text() == "Pose data is not available for the selected time range."
    m.cameras["v1"].setChecked(False)
    m.cameras["v2"].setChecked(False)
    assert m.status.text() == "No camera is selected." and m.status.error


def test_declining_the_question_keeps_the_subjects_skeleton(world, qapp, monkeypatch):
    conn, base, path = world
    set_id = placements.write_set(conn, "person", "calibrate", base, _rows((0.1, 0.0, 0.0)), name="new")
    before = placements.default_skeleton(conn, "person")
    monkeypatch.setattr(windows.QMessageBox, "question", lambda *a: windows.QMessageBox.No)
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    w.finished_ok(set_id)
    assert placements.default_skeleton(conn, "person") == before
    assert w.placements_window.status.text().endswith("· Ann's default skeleton is unchanged")
    assert not w.placements_window.status.error


def test_a_set_without_a_skeleton_is_not_offered_as_the_default(world, qapp, monkeypatch):
    conn, base, path = world
    unusable = [placements.Row("p", "bone", (0.1, 0.0, 0.0), source="nominal", n_samples=1, n_windows=1,
                               spread_m=0.5)]
    set_id = placements.write_set(conn, "person", "calibrate", base, unusable, name="bad")
    monkeypatch.setattr(windows.QMessageBox, "question", lambda *a: pytest.fail("asked about a set with no skeleton"))
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="person", time_range=(111, 219))
    w.finished_ok(set_id)
    assert w.placements_window.status.error
    assert "not used: the set has no usable slot" in w.placements_window.status.text()


def test_without_a_subject_given_the_tracked_one_is_selected(world, qapp):
    conn, _, path = world
    row(conn, "capture_subjects", id="a-thing", capture_id="capture", kind="object", label=3, name="bokken")
    conn.commit()
    assert [s[0] for s in windows.subjects_of(conn, "capture")][0] != "person"
    w = windows.CalibrateWindow(conn, path, "capture", time_range=(111, 219))
    assert w.subject_box.currentData() == "person"


def test_an_untracked_person_is_preselected_before_a_tracked_object(world, qapp):
    conn, _, path = world
    conn.execute("DELETE FROM sequence_persons")                    # the person's pose run is no longer the person's
    row(conn, "capture_subjects", id="a-thing", capture_id="capture", kind="object", label=3, name="bokken")
    conn.commit()
    w = windows.CalibrateWindow(conn, path, "capture", time_range=(111, 219))
    assert w.subject_box.currentData() == "person"
    assert w.subject_box.currentText() == "Ann (no pose data: track Ann first)"
    assert w.windowTitle() == "Calibrate markers · Ann"
    assert w.status.text() == "Ann has no pose data. Track Ann first." and not w.run_button.isEnabled()
    w = windows.CalibrateWindow(conn, path, "capture", subject_id="thing", time_range=(111, 219))
    assert w.subject_box.currentData() == "thing"                  # an object when opened from one


def test_the_dot_switch_makes_proposals_for_the_newest_dot_run(world, qapp, monkeypatch):
    from PySide6.QtWidgets import QWidget

    from app.ui.dot_view import DotSwitch
    from posetrak.markers import proposals

    conn, base, _ = world
    switch = DotSwitch(conn, "capture", QWidget(), "Person tracks")
    assert switch.make_button.isHidden() and not switch.dots_button.isEnabled()
    assert "calibrated markers" in switch.dots_button.toolTip()
    placements.write_set(conn, "person", "calibrate", base, _rows((0.1, 0.0, 0.0)), name="set")
    switch.refresh_runs()
    assert not switch.make_button.isHidden()
    conn.execute("INSERT INTO trials (id, capture_id, name) VALUES ('trial', 'capture', 'moves')")
    conn.execute("UPDATE detection_runs SET time_end_s=160.0 WHERE id='dots-part'")
    switch.refresh_runs()
    assert switch.run_box.itemText(0) == "Dots 1 · 150–160 s · no proposals yet"     # named as in the tree
    assert not switch.show_dots(True) and switch.notice.text() == "Dots 1 has no proposals yet: Make dot proposals"
    seen = []
    monkeypatch.setattr(proposals, "propose_from_sets", lambda conn_, *a, **k: seen.append(a))
    switch.make_button.click()
    thread = switch._job
    assert thread.wait(10000)
    qapp.processEvents()
    (sets, run, poses, t0, t1), = seen
    assert len(sets) == 1 and run == "dots-part" and poses == ["run1"] and 150 <= t0 < t1 <= 160
