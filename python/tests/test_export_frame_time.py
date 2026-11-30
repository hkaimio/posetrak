# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The frame rate of an exported motion follows the stored tracking step times."""
from __future__ import annotations

import importlib
import sqlite3

import pandas as pd
import pytest

N, START_S = 15687, 510.94

SKELETON = "joints:\n  - {name: Hips, parent: null, type: ball, offset: [0, 0, 1]}\n"


def _root_pose_table(step_s: float) -> pd.DataFrame:
    frames = range(1, N + 1)
    return pd.DataFrame({
        "frame": frames, "timestamp": [START_S + f * step_s for f in frames],
        "pos_x": 0.0, "pos_y": 0.0, "pos_z": 1.0,
        "quat_w": 1.0, "quat_x": 0.0, "quat_y": 0.0, "quat_z": 0.0,
    })


def _session_with_video_rate(path, fps: float) -> str:
    """A session database whose capture video of the run has frame rate *fps*."""
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE tracking_runs (id, observation_sequence_id);"
        "CREATE TABLE pose_observation_sequences (id, shot_id);"
        "CREATE TABLE captures (id);"
        "CREATE TABLE capture_videos (shot_id, actual_fps);"
        "INSERT INTO tracking_runs VALUES ('run', 'seq');"
        "INSERT INTO pose_observation_sequences VALUES ('seq', 'cap');"
        "INSERT INTO captures VALUES ('cap');"
    )
    conn.execute("INSERT INTO capture_videos VALUES ('cap', ?)", (fps,))
    conn.commit()
    conn.close()
    return str(path)


# Tracking steps beside the video rate, and a step rate that is not a whole number.
@pytest.mark.parametrize("step_rate", [120.0, 59.94])
@pytest.mark.parametrize("source", ["db", "csv"])
@pytest.mark.parametrize("fmt, writer", [("bvh", "_write_motion"), ("gltf", "_write_gltf"), ("usd", "_write_usd")])
def test_exported_rate_matches_step_times(tmp_path, monkeypatch, fmt, writer, source, step_rate):
    step_s = 1.0 / step_rate
    module = importlib.import_module(f"posetrak.export.{fmt}")
    written = {}
    monkeypatch.setattr(module, writer, lambda *a, **kw: written.update(kw))
    if fmt == "usd":
        monkeypatch.setattr(module, "_check_usd", lambda: None)
    export = getattr(module, f"export_{fmt}")
    out = tmp_path / f"out.{fmt}"

    if source == "db":
        data = {
            "root_pose_df": _root_pose_table(step_s), "skeleton_yaml": SKELETON,
            "joint_angles_df": pd.DataFrame(),
        }
        monkeypatch.setattr("posetrak.db.load_session.load_tracking_run_data", lambda *a, **kw: data)
        session = _session_with_video_rate(tmp_path / "session.db", 119.88011988)
        export(out, session_db=session, run_id="run")
    else:
        _root_pose_table(step_s).to_csv(tmp_path / "root_pose.csv", index=False)
        (tmp_path / "joint_angles.csv").write_text("frame,joint_name,angle_x,angle_y,angle_z\n")
        (tmp_path / "skeleton.yaml").write_text(SKELETON)
        export(out, tracking_dir=tmp_path, skeleton_path=tmp_path / "skeleton.yaml")

    # The last frame plays when it was tracked: no drift over the whole take.
    assert (N - 1) / written["fps"] == pytest.approx((N - 1) * step_s, abs=1e-6)
