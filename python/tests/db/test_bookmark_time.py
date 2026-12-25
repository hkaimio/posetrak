# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for posetrak.db.bookmark_time and the ``capture bookmarks`` command."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.bookmark_time import bookmark_times
from posetrak.db.capture_control import add_bookmark
from posetrak.db.db import create_session
from posetrak.db.time_maps import import_time_map

FIXTURE = Path(__file__).resolve().parents[3] / "testdata/optical-neutral-v3.json"


def approx(value: float):
    """Equal to *value* within 0.1 ms: time map arithmetic is not exact."""
    return pytest.approx(value, abs=1e-4)


def _ts(seconds: float) -> str:
    """ISO time *seconds* after 10:00:00 UTC, with milliseconds."""
    whole, frac = divmod(round(seconds * 1000), 1000)
    minutes, secs = divmod(whole, 60)
    return f"2026-12-20T10:{minutes:02d}:{secs:02d}.{frac:03d}+00:00"


@pytest.fixture()
def capture(tmp_path: Path):
    """A session with one capture, cameras cam-a/cam-b/cam-c, each with one 241-frame 120 fps video."""
    path = tmp_path / "s.db"
    conn = create_session(path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO mocap_sessions (id, recorded_at) VALUES ('s', '2026-12-20')")
    conn.execute("INSERT INTO captures (id, session_id, capture_number) VALUES ('cap', 's', 1)")
    for cam in "abc":
        conn.execute("INSERT INTO camera_instances (id, camera_model_id, label) VALUES (?, 'm', ?)",
                     (f"cam-{cam}", f"cam-{cam}"))
        conn.execute(
            "INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame, "
            "last_video_frame, actual_fps) VALUES (?, 'cap', ?, ?, 0, 240, 120.0)",
            (f"vid-{cam}", f"cam-{cam}", f"{cam}.mp4"))
    conn.commit()
    yield conn, path
    conn.close()


def _event(conn, cam: str, confidence: str, start: tuple, stop: tuple | None = None, status: str = "ok"):
    """capture_events row; *start* and *stop* are (cmd, ack, confirm) seconds after 10:00:00 UTC, None for unknown."""
    stop = stop or (None, None, None)
    conn.execute(
        "INSERT INTO capture_events (capture_id, camera_instance_id, start_cmd_ts, start_ack_ts, start_confirm_ts, "
        "stop_cmd_ts, stop_ack_ts, stop_confirm_ts, confidence, status) VALUES ('cap',?,?,?,?,?,?,?,?,?)",
        (f"cam-{cam}", *[None if t is None else _ts(t) for t in (*start, *stop)], confidence, status))
    conn.commit()


def _time_map(conn, offsets: dict[str, float]) -> str:
    """Select a time map where video *cam*'s shared time is its pts plus offset (pts 10-11 s are frames 0-120)."""
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))["expected_time_map"]
    template = document["videos"]["a"]
    videos = {}
    for cam, offset in offsets.items():
        video = copy.deepcopy(template)
        video.update(camera_id=f"cam-{cam}", mode_id=None)
        video["models"][0]["offset_s"] = offset
        videos[f"vid-{cam}"] = video
    document["videos"] = videos
    config = import_time_map(conn, "cap", document, verify_sources=False)
    conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('cap', ?)", (config,))
    conn.commit()
    return config


def _one(conn, pressed: float, ago_ms: int = 0):
    add_bookmark(conn, "cap", _ts(pressed), pressed_ago_ms=ago_ms, note="clap")
    result = bookmark_times(conn, "cap")
    assert len(result.bookmarks) == 1
    item = result.bookmarks[0]
    return result, item, {c.label: c for c in item.cameras}


def test_no_time_map_gives_each_camera_its_own_video_time(capture):
    conn, _ = capture
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))     # start 0.2 +- 0.1
    _event(conn, "b", "commanded", (0.0, 0.4, None))    # start 0.2 +- 0.2
    _event(conn, "c", "manual", (None, None, None))
    result, item, cams = _one(conn, 1.2)
    assert result.sync_config_id is None and item.shared_time_s is None
    assert cams["cam-a"].video_time_s == approx(1.0)
    assert cams["cam-a"].uncertainty_s == approx(0.1)
    assert cams["cam-b"].uncertainty_s == approx(0.2)
    assert cams["cam-c"].video_time_s is None and cams["cam-c"].flags == ("no start time",)


def test_the_shared_time_is_on_the_timing_asked_for(capture):
    conn, _ = capture
    config = _time_map(conn, {"a": -10.5})
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    _, item, _ = _one(conn, 0.7)
    conn.execute("DELETE FROM capture_sync_selections")
    assert bookmark_times(conn, "cap").bookmarks[0].shared_time_s is None
    asked = bookmark_times(conn, "cap", config_id=config)
    assert asked.sync_config_id == config and asked.bookmarks[0].shared_time_s == item.shared_time_s is not None


def test_shared_time_is_median_of_confirmed_cameras(capture):
    conn, _ = capture
    _time_map(conn, {"a": -10.5, "b": -10.4, "c": -10.6})
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    _event(conn, "b", "confirmed", (0.0, 0.1, 0.3))
    _event(conn, "c", "commanded", (0.0, 0.1, None))     # ignored while a confirmed start exists
    _, item, cams = _one(conn, 0.7)                     # video time 0.5 -> pts 10.5
    assert item.shared_from == "confirmed"
    assert cams["cam-a"].shared_time_s == approx(0.0)
    assert cams["cam-b"].shared_time_s == approx(0.1)
    assert item.shared_time_s == approx(0.05)
    assert item.shared_uncertainty_s == approx(0.1)  # max(median u 0.1, half spread 0.05)


def test_commanded_cameras_used_without_confirmed_ones(capture):
    conn, _ = capture
    _time_map(conn, {"a": -10.5})
    _event(conn, "a", "commanded", (0.0, 0.2, None))
    _, item, _ = _one(conn, 0.6)
    assert item.shared_from == "commanded"
    assert item.shared_time_s == approx(0.0)


def test_hand_started_camera_gets_video_time_from_time_map(capture):
    conn, _ = capture
    _time_map(conn, {"a": -10.5, "c": -10.3})
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    _event(conn, "c", "manual", (None, None, None))
    _, item, cams = _one(conn, 0.7)
    assert item.shared_time_s == approx(0.0)
    c = cams["cam-c"]
    assert c.video_time_from == "time map"
    assert c.video_time_s == approx(0.3)          # shared 0 = pts 10.3
    assert "no start time" in c.flags


def test_inconsistent_recorded_length_is_left_out(capture):
    conn, _ = capture
    _time_map(conn, {"a": -10.5, "b": -10.0})
    recorded = 241 / 120
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3), (0.2 + recorded, 0.2 + recorded, 0.2 + recorded))
    _event(conn, "b", "confirmed", (0.0, 0.1, 0.3), (5.0, 5.0, 5.0))  # stop - start far from 2 s
    _, item, cams = _one(conn, 0.7)
    assert item.shared_time_s == approx(0.0)      # cam-b's 0.5 not in the median
    assert "length mismatch" in cams["cam-b"].flags
    assert cams["cam-b"].video_time_from == "time map"
    assert cams["cam-b"].video_time_s == approx(0.0)
    assert cams["cam-a"].flags == ()


def test_press_before_camera_start_is_clamped_and_flagged(capture):
    conn, _ = capture
    _time_map(conn, {"a": -10.5})
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    _, item, cams = _one(conn, 0.15)                     # 50 ms before start 0.2
    a = cams["cam-a"]
    assert a.flags == ("before start",)
    assert a.video_time_s == 0.0
    assert a.uncertainty_s == approx(0.15)
    assert item.shared_time_s == approx(-0.5)


def test_queued_press_widens_uncertainty(capture):
    conn, _ = capture
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    _, _, cams = _one(conn, 1.2, ago_ms=2000)
    assert cams["cam-a"].uncertainty_s == approx(0.1 + 0.2)


def test_failed_and_deleted(capture):
    conn, _ = capture
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3), status="failed")
    row = add_bookmark(conn, "cap", _ts(1.0))
    conn.execute("UPDATE capture_bookmarks SET deleted = 1 WHERE id = ?", (row["id"],))
    conn.commit()
    assert bookmark_times(conn, "cap").bookmarks == ()
    (item,) = bookmark_times(conn, "cap", include_deleted=True).bookmarks
    assert {c.label: c for c in item.cameras}["cam-a"].video_time_s is None


def test_cli_lists_bookmarks(capture, tmp_path: Path):
    conn, path = capture
    _time_map(conn, {"a": -10.5})
    _event(conn, "a", "confirmed", (0.0, 0.1, 0.3))
    add_bookmark(conn, "cap", _ts(0.7), note="clap")
    registry = tmp_path / "reg.db"
    runner = CliRunner()
    result = runner.invoke(main, ["--session", str(path), "--registry", str(registry), "capture", "bookmarks", "1"])
    assert result.exit_code == 0, result.output
    assert "clap" in result.output and "0.000 +-0.100" in result.output and "0.500 +-0.100" in result.output
    result = runner.invoke(main, ["--session", str(path), "--registry", str(registry), "--json",
                                  "capture", "bookmarks", "cap"])
    assert result.exit_code == 0, result.output
    record = json.loads(result.output.splitlines()[0])
    assert record["shared_time_s"] == approx(0.0)
