# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Manual sync of a camera of a small drawn capture, whose other cameras the real decoder timed."""

import hashlib
import json
import re
from pathlib import Path
import shutil

from click.testing import CliRunner
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
import numpy as np
import pytest
import shiboken6

pytest.importorskip("sync_device.wand_fine")

from app.fine_timing import FineTimingJob, RunTiming
from app.setup.manual_sync_dialog import ManualSyncDialog
from app.setup.wand_sync_dialog import CreateWandSyncDialog
from app.ui.capture_steps import Action
from app.ui.content_panels import CapturePanel
from pipeline.capture.wand_ingestion import stored_record, timing_view, with_manual
from posetrak.analysis import fine_timing as fine, wand_demonstrator as service
from posetrak.analysis.whole_fallback import readings
from posetrak.cli.main import main
from posetrak.db import manual_sync as manual
from posetrak.db.capture_db import import_capture_db, write_capture_db
from posetrak.db.capture_status import timing_status
from posetrak.db.db import create_session, open_session
from posetrak.db.sync_repository import SyncConfigRepository, finest_timing, same_timing
from posetrak.db.trial_sync import create_pinned_trial, trial_effective_config
from posetrak.db.wand_analysis import select_wand_candidate, stored_timings, wand_qualification
from posetrak.sync.policy_frames import camera_timing, load_frame_timing
from posetrak.sync.qualification_text import support_word, timing_words

from tests.analysis.fine_timing_rig import FPS, SECONDS, START_S, make_capture
from tests.app.conftest import qapp, qt_offscreen  # noqa: F401  (fixtures)
from tests.app.test_fine_timing_views import _run

AHEAD = (START_S["middle"] - START_S["left"]) * FPS  # the left camera's frame at the middle one's frame 0


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    """A capture all of whose cameras saw the beacon, and a timing of it without the middle one."""
    folder = tmp_path_factory.mktemp("beacon")
    path, everything = make_capture(folder, dict(left={}, middle={}, right={}))
    conn = open_session(path)
    request, sources = service.default_inputs(conn, "capture", target_path=folder / "target.json", quick=True)
    kept = {k: s for k, s in sources.items() if s["camera_id"] != "middle"}
    request = dict(request, videos=[v for v in request["videos"] if v["video_id"] in kept])
    two = service.analyze(conn, "capture", output=folder / "two", request=request, sources=kept)["sync_config_id"]
    conn.execute("DELETE FROM capture_sync_selections")
    choose(conn, two)
    conn.commit()
    conn.close()
    return folder, two, everything


def choose(conn, config, by="daemon"):
    select_wand_candidate(conn, "capture", config, bundle=wand_qualification(conn, config).bundle,
                          accept_unknown_uncertainty=True, accept_excluded_intervals=True, selected_by=by)


@pytest.fixture
def session(capture, tmp_path):
    conn = open_session(shutil.copy(capture[0] / "session.db", tmp_path / "session.db"))
    yield conn
    conn.close()


def pairs(*frames, off=0):
    return [(n, round(n + AHEAD) + off) for n in frames]


def link(session, moments=None, camera="middle", reference="left"):
    manual.link(session, "capture", camera, reference, moments or pairs(60, 4000))
    session.commit()


def times(session, config, camera):
    timing = load_frame_timing(session, config, consumer="test")
    return np.array([timing.frame_to_global_time(n, f"{camera}-video") for n in range(0, SECONDS * FPS, 7)])


def words(session):
    return timing_status(session, "capture").words


def test_the_camera_gets_a_clock_and_no_other_clock_changes(session, capture):
    two = capture[1]
    clock = SyncConfigRepository(session).load_policy(two).clock()
    trial = create_pinned_trial(session, "capture", "Trial", 20.0, 40.0, two, None,
                                {v: camera_timing(clock, v) for v in clock.videos})
    assert words(session) == "Ready · quick · 2 of 3 cameras"
    link(session)
    version = finest_timing(session, two)
    assert version != two and same_timing(session, two, version) and trial_effective_config(session, trial) == version
    assert {c.config_id for c in SyncConfigRepository(session).list_capture_configs("capture")} == {two, capture[2]}
    now = SyncConfigRepository(session).load_policy(version).clock()
    for camera in ("left", "right"):
        assert now.videos[f"{camera}-video"].to_dict() == clock.videos[f"{camera}-video"].to_dict()
    late = 1000 * (times(session, version, "middle") - START_S["middle"] - np.arange(0, SECONDS * FPS, 7) / FPS)
    assert abs(late).max() < 1000 / FPS
    # It is a kind of its own wherever it is named, and nothing states how accurate it is.
    assert words(session) == "Ready · quick · 2 of 3 cameras, 1 manual sync"
    assert [t.words for t in stored_timings(session, "capture") if t.config_id == two] == [words(session)]
    assert camera_timing(now, "middle-video").level == "manual"
    estimate = now.time_for_frame(now.address("middle-video", 100))
    assert support_word(estimate.support_kind, estimate.reason) == "manual sync"
    model, = now.videos["middle-video"].models
    assert model.to_dict()["uncertainty"]["covariance"] is None
    view = timing_view(with_manual(session, stored_record(session, "capture")))
    assert view["count"] == "quick · 2 of 3 cameras, 1 manual sync"
    assert [c["state"] for c in view["cameras"]] == ["timed", "manual sync", "timed"]
    said, = manual.listed(session, "capture")
    assert said.state == "used" and said.spread_ms is None and "accuracy not known" in said.words
    # A run keeps the version it was made on; new moments make another.
    link(session, pairs(60, 2000, 4000, off=1))
    assert finest_timing(session, two) != version
    before, after = (times(session, v, "middle") for v in (version, finest_timing(session, two)))
    np.testing.assert_allclose(after - before, 1 / FPS, atol=2e-4)
    assert manual.listed(session, "capture")[0].spread_ms < 1000 / FPS


def test_fine_timing_passes_over_it_and_it_follows_the_finer_clock(session, capture):
    two = capture[1]
    link(session)
    assert fine.range_timing(session, "capture", 30, 34).words == "Timing: quick, middle manual sync"
    result = fine.refine_range(session, "capture", 30, 34)
    assert result.words == "Timing: fine · 2 of 3 cameras, middle manual sync"
    assert finest_timing(session, two) == result.sync_config_id
    np.testing.assert_allclose(times(session, result.sync_config_id, "middle"),
                               START_S["middle"] + np.arange(0, SECONDS * FPS, 7) / FPS, atol=1 / FPS)
    clock = SyncConfigRepository(session).load_policy(two).clock()
    trial = create_pinned_trial(session, "capture", "Trial", 30.0, 34.0, two, None,
                                {v: camera_timing(clock, v) for v in clock.videos})
    assert FineTimingJob().trial_refusal(session, trial) == "already fine"  # nothing waits for it
    left = times(session, result.sync_config_id, "left")
    manual.remove(session, "capture", "middle")
    without = finest_timing(session, two)
    np.testing.assert_array_equal(times(session, without, "left"), left)
    assert "middle-video" not in SyncConfigRepository(session).load_policy(without).clock().videos
    # Nothing more is read when it is set after the range was timed.
    link(session)
    again = fine.refine_range(session, "capture", 30, 34)
    assert again.frames_read == 0 and again.words == result.words


def test_the_timing_line_of_a_run_names_it(session, capture, qapp):  # noqa: F811
    session.execute("PRAGMA foreign_keys = OFF")
    link(session)
    _run(session, "before", finest_timing(session, capture[1]), 30, 34)
    _run(session, "after", fine.refine_range(session, "capture", 30, 34).sync_config_id, 30, 34)
    shown = RunTiming()
    said = []
    for run in ("before", "after"):
        shown.show_run(session, run)
        said.append((shown.label.text(), not shown.button.isHidden()))
    assert said == [("Made with quick timing, middle manual sync", True),
                    ("fine · 2 of 3 cameras, middle manual sync", False)]


def test_the_beacons_timing_takes_its_place(session, capture):
    _, two, everything = capture
    link(session)
    choose(session, everything)
    session.commit()
    assert finest_timing(session, everything) == everything
    assert words(session) == "Ready · quick · 3 of 3 cameras"
    said, = manual.listed(session, "capture")
    assert said.state == "beacon" and "the beacon's timing is used" in said.words
    with pytest.raises(ValueError, match="does not replace"):
        link(session)
    with pytest.raises(ValueError, match="nothing to leave out"):
        manual.leave_out(session, "capture", "middle")
    session.execute("UPDATE manual_syncs SET left_out=1, moments_json=NULL, reference_video_id=NULL, video_id=NULL")
    assert words(session) == "Ready · quick · 3 of 3 cameras"  # one left out before it was timed is timed too
    session.rollback()
    # A timing without the camera gets the manual sync again by itself.
    choose(session, two)
    assert words(session).endswith("1 manual sync")


@pytest.mark.parametrize("moments,said", [
    (pairs(60), "two moments at least"),
    (pairs(60, 600), "too close together"),
    ([(60, 203), (4000, 4300)], "cannot all be right"),
    ([(60, 1000), (4060, 2000)], "plays 4 times slower than it was recorded.*Set manually"),
    ([(4000, 203), (60, 4143)], "not in the same order"),
    (pairs(60, 4200), "no frame"),
])
def test_moments_that_cannot_be_right_are_refused(session, moments, said):
    with pytest.raises(ValueError, match=said):
        link(session, moments)
    assert not session.execute("SELECT 1 FROM manual_syncs").fetchone()


def test_only_a_camera_without_timing_is_matched_with_a_timed_one(session):
    with pytest.raises(ValueError, match="left is timed by the beacon"):
        link(session, camera="left", reference="right")
    with pytest.raises(ValueError, match="middle has no timing itself"):
        link(session, camera="middle", reference="middle")


def test_a_camera_left_out_and_taken_back(session, capture):
    link(session)
    linked = times(session, finest_timing(session, capture[1]), "middle")
    manual.leave_out(session, "capture", "middle")
    assert words(session) == "Ready · quick · 2 of 3 cameras, middle left out"
    assert "middle-video" not in SyncConfigRepository(session).load_policy(
        finest_timing(session, capture[1])).clock().videos
    view = timing_view(with_manual(session, stored_record(session, "capture")))
    assert view["cameras"][1] == dict(camera="middle", state="left out", reason=None) and view["advice"] is None
    manual.leave_out(session, "capture", "middle", False)
    np.testing.assert_array_equal(times(session, finest_timing(session, capture[1]), "middle"), linked)
    manual.remove(session, "capture", "middle")
    assert not session.execute("SELECT 1 FROM manual_syncs").fetchone()
    assert words(session) == "Ready · quick · 2 of 3 cameras"


def test_it_says_why_a_sync_is_not_used(session, capture):
    link(session)
    session.execute("UPDATE manual_syncs SET moments_json='[[60, 9999], [4000, 4143]]'")
    assert manual.listed(session, "capture")[0].words.endswith("not used: there is no frame 9999; the video has "
                                                               "frames 0 to 4319")
    session.execute("UPDATE manual_syncs SET moments_json='[[60, 203], [4000, 4143]]', reference_video_id='middle-video'")
    assert manual.listed(session, "capture")[0].words.endswith("not used: middle has no timing")


def test_a_file_that_is_away_is_named_and_not_needed_once_it_is_linked(session, capture, monkeypatch):
    session.execute("UPDATE capture_videos SET sha256=NULL WHERE id='middle-video'")
    link(session)
    assert session.execute("SELECT sha256 FROM capture_videos WHERE id='middle-video'").fetchone()[0]
    session.execute("UPDATE capture_videos SET file_path='gone.mp4' WHERE id='middle-video'")
    manual.leave_out(session, "capture", "middle")
    manual.leave_out(session, "capture", "middle", False)
    assert manual.listed(session, "capture")[0].state == "used"

    def away(*_):
        raise FileNotFoundError("gone.mp4")

    monkeypatch.setattr(manual, "_ledger", away)
    version = finest_timing(session, capture[1])
    assert manual.renew(session, "capture", capture[1]) != version
    said, = manual.listed(session, "capture")
    assert said.state == "waiting" and said.words.endswith("not used: the video of middle cannot be read")
    monkeypatch.undo()
    assert "give the moments again" in manual.listed(session, "capture")[0].words
    link(session)
    assert manual.listed(session, "capture")[0].state == "used"


def test_the_timing_window_has_nothing_left_to_do(session, capture, qapp, tmp_path):  # noqa: F811
    def shown():
        dialog = CreateWandSyncDialog(session, tmp_path / "session.db", "capture",
                                      {f"{c}-video": c for c in ("left", "middle", "right")})
        try:
            text = re.sub("<[^>]*>", "", dialog.headline.text())
            row = dialog._rows["middle-video"]
            return text, re.sub("<[^>]*>", "", row.text.text()), row.tick.isChecked()
        finally:
            dialog.close()
            shiboken6.delete(dialog)  # else it reads the closed session when another test hashes a video

    assert shown()[0] == "⚠ 2 of 3 cameras timed"
    link(session)
    assert shown() == ("✓ Ready · 2 of 3 cameras, 1 manual sync", "manual sync", True)
    request, sources = service.default_inputs(session, "capture", target_path=capture[0] / "target.json", quick=False)
    assert readings(session, "capture", request, sources)["middle-video"] == "whole"  # it can still be read
    manual.leave_out(session, "capture", "middle")
    assert shown() == ("✓ Ready · 2 of 3 cameras, middle left out", "left out", False)


@pytest.fixture
def page(session, tmp_path, qapp):  # noqa: F811
    panel = CapturePanel(session, "capture", tmp_path / "session.db")
    panel.resize(1000, 900)
    panel.show()
    panel._scrubber.load_timing()
    qapp.processEvents()
    yield panel
    panel.shutdown()
    panel.close()


def headline(page):
    return [(line.level, line.headline, line.detail) for line in page._steps.state.lines
            if "position" not in line.headline]


def test_the_page_leaves_a_camera_out_and_takes_it_back(session, page):
    assert headline(page) == [("todo", "middle has no timing", "it was not in the timing")] or (
        headline(page)[0][1] == "middle has no timing")
    page._on_step_action(Action.LEAVE_OUT, ("middle",))
    assert headline(page) == [] and page._steps.state.timing.state == "Ready · quick · 2 of 3 cameras, middle left out"
    assert list(page._timing_band.cameras) == ["left", "right"]
    page._on_step_action(Action.USE_CAMERA, ("middle",))
    assert headline(page)[0][1] == "middle has no timing" and len(page._timing_band.cameras) == 3


def test_a_manual_sync_in_its_window_and_on_the_page(session, page, qapp, monkeypatch):  # noqa: F811
    session.executemany("INSERT INTO capture_events(capture_id,camera_instance_id,confidence,status,start_cmd_ts,start_ack_ts) "
                        "VALUES ('capture',?,'commanded','ok',?,?)", [
                            (c, *(f"2026-01-01T10:00:{START_S[c] + late:09.6f}+00:00" for late in (0, .1)))
                            for c in ("left", "middle", "right")])
    session.commit()
    seen = []

    def use(dialog):
        dialog.show()
        assert [dialog.other_box.itemText(n) for n in range(dialog.other_box.count())] == ["left", "right"]
        # It opens where both cameras recorded, as far apart as they were started.
        own, other = dialog.pair.ref_frame, dialog.pair.target_frame
        assert abs(other - own - AHEAD) <= 1 and own > 0
        assert not dialog.use_button.isEnabled()
        for frames in pairs(60, 4000):
            dialog._go_to(*frames)
            dialog.pair._mark_btn.click()
        assert dialog.moment_list.count() == 2 and not dialog.other_box.isEnabled()
        dialog.use_button.click()
        assert "manual sync with left" in dialog.text.text() and "accuracy not known" in dialog.text.text()
        dialog._player.load_timing()
        dialog._player.seek_synced(30.0)
        own, other = dialog._player.current_frames
        assert abs(other - own - AHEAD) <= 1
        seen.append(dialog)
        dialog.close()

    monkeypatch.setattr(ManualSyncDialog, "exec", use)
    page._on_step_action(Action.MANUAL_SYNC, ("middle",))
    assert seen and page._steps.state.timing.state == "Ready · quick · 2 of 3 cameras, 1 manual sync"
    assert headline(page) == []
    band = page._timing_band
    page._scrubber.load_timing()
    page._scrubber.seek_synced(30.0)
    qapp.processEvents()
    assert band.words_at(30) == "left - quick\nmiddle - manual sync\nright - quick"
    assert band.status.text() == "Quick: 2 of 3 cameras, 1 manual sync"
    assert None not in page._scrubber.current_frames  # the pictures of the page follow it at once

    # Opened again it has the moments, and stepping works while the list has the focus.
    dialog = ManualSyncDialog(session, "capture", "middle")
    dialog.show()
    dialog.activateWindow()
    assert QTest.qWaitForWindowActive(dialog)
    dialog.moment_list.setCurrentRow(1)
    dialog.moment_list.setFocus()
    assert (dialog.pair.ref_frame, dialog.pair.target_frame) == pairs(4000)[0]
    QTest.keyClick(dialog.moment_list, Qt.Key.Key_A)
    QTest.keyClick(dialog.moment_list, Qt.Key.Key_L, Qt.KeyboardModifier.ShiftModifier)
    assert (dialog.pair.ref_frame, dialog.pair.target_frame) == (3999, pairs(4000)[0][1] + 10)
    dialog.remove_button.click()
    dialog.pair._mark_btn.click()
    dialog._moments = [(0, 0), (1, 1)]
    dialog.use_button.click()
    assert dialog._player is None and dialog.text.text() and "Stored" not in dialog.text.text()  # refused, and says why
    dialog.close()
    page._on_step_action(Action.REMOVE_SYNC, ("middle",))
    assert headline(page)[0][1] == "middle has no timing" and band.words_at(30).split("\n")[1] == "middle - no timing"


def test_the_same_frame_has_the_same_time_in_a_moved_and_in_another_session(capture, tmp_path):
    home, away = tmp_path / "home", tmp_path / "away"
    shutil.copytree(capture[0], home)
    conn = open_session(home / "session.db")
    # The drawn videos have made-up ids: their sidecars tell them, as those of a camera would.
    for path in home.glob("*.mp4"):
        path.with_name(path.name + ".json").write_text(
            json.dumps({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}), encoding="utf-8")
        conn.execute("UPDATE capture_videos SET file_path=? WHERE id=?", (path.as_posix(), f"{path.stem}-video"))
    link(conn)
    before = times(conn, finest_timing(conn, capture[1]), "middle")
    write_capture_db(conn, "capture", home)
    conn.commit()
    conn.close()
    shutil.move(home, away)
    conn = open_session(away / "session.db")
    assert Path(conn.execute("SELECT file_path FROM capture_videos").fetchone()[0]).parent == away
    np.testing.assert_array_equal(times(conn, finest_timing(conn, capture[1]), "middle"), before)
    link(conn)  # the video is found at its new place
    conn.close()
    other = create_session(tmp_path / "other.db")
    other.execute("INSERT INTO mocap_sessions (id,recorded_at) VALUES ('here','t')")
    for _ in range(2):
        import_capture_db(other, away, "here")
        other.commit()
        key, = other.execute("SELECT id FROM captures").fetchone()
        assert timing_status(other, key).words == "Ready · quick · 2 of 3 cameras, 1 manual sync"
        config, = other.execute("SELECT sync_config_id FROM capture_sync_selections").fetchone()
        np.testing.assert_array_equal(times(other, finest_timing(other, config), "middle"), before)
        versions = other.execute("SELECT COUNT(*) FROM sync_configs").fetchone()[0]
    assert versions == other.execute("SELECT COUNT(*) FROM sync_configs").fetchone()[0]
    assert manual.listed(other, key)[0].state == "used"
    other.close()


def test_the_commands(session):
    path = session.execute("PRAGMA database_list").fetchone()[2]

    def run(*args, code=0):
        result = CliRunner().invoke(main, ["-s", path, "sync", *args])
        assert result.exit_code == code, result.output
        return result.output

    camera = ("--capture", "1", "--camera", "middle")
    at = [a for pair in pairs(60, 4000) for a in ("--at", "%d=%d" % pair)]
    out = run("link", *camera, "--with", "left", *at)
    assert "2 of 3 cameras, 1 manual sync" in out and "camera middle: manual sync with left, 2 moments" in out
    assert "camera middle: timed" in run("show", "--capture", "1") and "manual sync with left" in run("show", "--capture", "1")
    assert "middle left out" in run("leave-out", *camera)
    assert "1 manual sync" in run("leave-out", *camera, "--undo")
    assert "manual sync" not in run("link", *camera, "--remove")
    assert "--with and --at" in run("link", *camera, code=2)
    assert "120=95" in run("link", *camera, "--with", "left", "--at", "7", code=2)


def test_the_words_of_several():
    assert timing_words("ready", dict(a="fine", b="fine"), False, 5, 2, ["x"]) == (
        "Ready · 2 of 5 cameras, 2 manual syncs, x left out")
