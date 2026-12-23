# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of ranges of a small drawn capture, with the real decoder."""

import json
import shutil

from click.testing import CliRunner
import numpy as np
import pytest

pytest.importorskip("sync_device.wand_fine")

from posetrak.analysis import fine_timing as fine
from posetrak.cli.main import main
from posetrak.db.db import open_session
from posetrak.db.sync_repository import SyncConfigRepository, base_timing, finest_timing, same_timing
from posetrak.db.trial_sync import create_pinned_trial, trial_effective_config
from posetrak.db.wand_analysis import wand_qualification
from posetrak.sync.policy_frames import camera_timing, load_frame_timing

from tests.analysis.fine_timing_rig import FPS, SECONDS, START_S, make_capture, moved, uneven


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    return make_capture(tmp_path_factory.mktemp("beacon"))


@pytest.fixture
def session(capture, tmp_path):
    conn = open_session(shutil.copy(capture[0], tmp_path / "session.db"))
    yield conn
    conn.close()


def times(session, config, camera):
    """The shared time of each frame of a camera."""
    timing = load_frame_timing(session, config, consumer="test")
    return np.array([timing.frame_to_global_time(n, f"{camera}-video") for n in range(SECONDS * FPS)])


def truth(camera):
    at = dict(left=moved, middle=lambda t: t, right=uneven)[camera]
    return np.array([at(n / FPS) for n in range(SECONDS * FPS)]) + START_S[camera]


def blocks(session):
    return session.execute("SELECT COUNT(*) FROM fine_timing_blocks").fetchone()[0]


def states(timing):
    return {c.camera: c.state for c in timing.cameras}


def test_errors_the_quick_timing_did_not_see_are_corrected(session, capture):
    base = capture[1]
    assert fine.range_timing(session, "capture", 17, 29).words == "Timing: quick"
    result = fine.refine_range(session, "capture", 17, 29)
    assert result.words == "Timing: fine · 3 of 3 cameras" and result.base_sync_config_id == base
    left = next(c for c in result.cameras if c.camera == "left")
    assert left.notes == ("1 lost frame at 19.1 s", "1 doubled frame at 27.1 s")
    quick, now, true = (times(session, base, "left"), times(session, result.sync_config_id, "left"), truth("left"))
    inside = (true >= 17) & (true < 29)
    off = 1000 * abs(now - true)[inside]
    # Only where a frame is there twice time is stretched, so that it does not stand still.
    assert np.sum(off > 0.1) <= 2 and off.max() < 1000 / FPS + 0.1 and (np.diff(now) > 0).all()
    assert 1000 * abs(quick - true)[inside].max() > 16
    # The hidden camera is read from just outside the range, and away from the range nothing changes.
    assert states(result)["middle"] == fine.OUTSIDE
    np.testing.assert_array_equal(now[true > 45], quick[true > 45])
    # The shutter time and every reading are kept.
    shutter = [r[0] for r in session.execute("SELECT shutter_ms FROM fine_timing_blocks WHERE shutter_ms IS NOT NULL")]
    assert min(shutter) > 4 and max(shutter) < 6


def test_a_range_beside_another_reads_only_what_is_missing_and_changes_no_time(session, monkeypatch):
    first = fine.refine_range(session, "capture", 40, 44)
    again = fine.refine_range(session, "capture", 41, 43)
    assert first.frames_read > 0 and again.frames_read == 0 and again.sync_config_id == first.sync_config_id
    longer = fine.refine_range(session, "capture", 42, 48)
    assert longer.frames_read < first.frames_read and longer.sync_config_id != first.sync_config_id
    for camera in START_S:
        before, after = (times(session, r.sync_config_id, camera) for r in (first, longer))
        inside = (before >= 40) & (before < 44)
        np.testing.assert_allclose(before[inside], after[inside], atol=1e-9)
    joined = fine.range_timing(session, "capture", 40, 48)
    assert joined.words == "Timing: fine · 3 of 3 cameras" and joined.sync_config_id == longer.sync_config_id
    assert "fine for" in fine.range_timing(session, "capture", 40, 60).words


def test_the_ends_of_the_videos(session):
    start = fine.refine_range(session, "capture", 0, 6)
    assert states(start) == dict(left=fine.FINE, middle=fine.NO_VIDEO, right=fine.FINE)
    end = fine.refine_range(session, "capture", 73, 90)
    assert states(end) == dict.fromkeys(START_S, fine.FINE)
    for camera in START_S:
        now, true = times(session, end.sync_config_id, camera), truth(camera)
        assert 1000 * abs(now - true)[-60:].max() < 0.1


def test_a_camera_that_cannot_be_read_keeps_its_quick_timing(session, capture):
    result = fine.refine_range(session, "capture", 52, 58)
    assert states(result) == dict(left=fine.FINE, middle=fine.FINE, right=fine.UNEVEN)
    assert "right needs a look: uneven frame times; ±" in result.words
    np.testing.assert_allclose(*(times(session, c, "right")[3000:3300] for c in (capture[1], result.sync_config_id)),
                               atol=1e-5)
    hidden = fine.refine_range(session, "capture", 24.5, 26)
    assert hidden.words == "Timing: fine · 2 of 3 cameras, middle quick (beacon hidden)"


def test_a_stopped_run_goes_on_and_a_missing_video_stops_no_other_camera(session, tmp_path, monkeypatch):
    seen = []
    with pytest.raises(InterruptedError):
        fine.refine_range(session, "capture", 40, 50, workers=1, progress=seen.append, cancelled=lambda: len(seen) >= 2)
    kept = blocks(session)
    assert kept >= 2 and finest_timing(session, selected(session)) == selected(session)
    session.execute("UPDATE capture_videos SET file_path=? WHERE id='right-video'", (str(tmp_path / "gone.mp4"),))
    session.commit()
    result = fine.refine_range(session, "capture", 40, 50)
    assert states(result) == dict(left=fine.FINE, middle=fine.FINE, right=fine.FAILED)
    assert result.frames_read <= 2 * 14 * FPS - kept * 2 * FPS + 2 * FPS


def selected(session):
    return session.execute("SELECT sync_config_id FROM capture_sync_selections").fetchone()[0]


def test_versions_are_one_timing_and_an_old_one_stays_as_it_was(session, capture):
    base = capture[1]
    clock = SyncConfigRepository(session).load_policy(base).clock()
    trial = create_pinned_trial(session, "capture", "Trial", 40.0, 46.0, base, None,
                                {v: camera_timing(clock, v) for v in clock.videos})
    old = times(session, base, "left")
    first = fine.refine_range(session, "capture", 40, 44).sync_config_id
    second = fine.refine_range(session, "capture", 40, 46, config_id=first).sync_config_id
    assert len({base, first, second}) == 3 and trial_effective_config(session, trial) == second
    assert all(same_timing(session, a, b) for a, b in ((base, second), (first, second), (second, base)))
    assert finest_timing(session, first) == second and base_timing(session, second) == base
    assert [c.config_id for c in SyncConfigRepository(session).list_capture_configs("capture")] == [base]
    assert wand_qualification(session, second) == wand_qualification(session, base) is not None
    np.testing.assert_array_equal(old, times(session, base, "left"))


def test_work_on_a_detection_run_uses_the_fine_stretches_measured_since(session, capture):
    from posetrak.calibration.session_cameras import load_run_timing

    session.execute("INSERT INTO detection_runs (id, shot_id, sync_config_id, time_start_s, time_end_s, detector_model,"
                    " pose_model, created_at) VALUES ('run', 'capture', ?, 17, 29, 'd', 'p', 'now')", (capture[1],))
    before = load_run_timing(session, "run")[0]
    newest = fine.timing_for_work(session, "capture", 17, 21, capture[1])
    after, frame = load_run_timing(session, "run")[0], int((20 - START_S["left"]) * FPS)
    assert newest != capture[1]
    moved_by = after.frame_to_global_time(frame, "left-video") - before.frame_to_global_time(frame, "left-video")
    assert moved_by == pytest.approx(truth("left")[frame] - times(session, capture[1], "left")[frame], abs=1e-4)


def test_a_block_read_against_another_clock_is_compared_with_the_new_one(session):
    fine.refine_range(session, "capture", 40, 44)
    key = session.execute("SELECT id FROM camera_timings WHERE video_id='left-video'").fetchone()[0]
    columns = [r[1] for r in session.execute("PRAGMA table_info(camera_timings)") if r[1] != "id"]
    session.execute(f"INSERT INTO camera_timings (id,{','.join(columns)}) SELECT 'other',{','.join(columns)} "
                    "FROM camera_timings WHERE id=?", (key,))
    session.execute("UPDATE fine_timing_blocks SET camera_timing_id='other', pieces_json='[]' WHERE camera_timing_id=?", (key,))
    assert states(fine.range_timing(session, "capture", 40, 44))["left"] == fine.FINE


def test_the_commands(session, capture):
    path = session.execute("PRAGMA database_list").fetchone()[2]

    def run(*args):
        result = CliRunner().invoke(main, ["-s", path, "sync", *args])
        assert result.exit_code == 0, result.output
        return result.stdout

    out = run("refine", "--capture", "1", "--start", "40", "--end", "44")
    assert "Timing: fine · 3 of 3 cameras" in out and "camera left: fine" in out
    assert "fine from 40.0 to 44.0 s" in run("show", "--capture", "1")
    out = CliRunner().invoke(main, ["-s", path, "--json", "sync", "refine", "--capture", "1", "--start", "40", "--end", "44"])
    assert json.loads(out.stdout)["frames_read"] == 0
    wrong = CliRunner().invoke(main, ["-s", path, "sync", "refine", "--capture", "1", "--start", "4", "--end", "5",
                                      "--parent", capture[1]])
    assert wrong.exit_code == 2 and "--request" in wrong.output
