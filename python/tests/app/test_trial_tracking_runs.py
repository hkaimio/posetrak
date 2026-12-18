# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The runs of a trial: listed on the trial page whatever links them, and recorded on new runs."""
from __future__ import annotations

import sqlite3

import pytest

from tests.db.deletion_session import row


@pytest.fixture()
def trial_runs(tmp_path):
    """A session with trials A and B; A has a run with trial_id and one that reaches it only through its
    sequence, B one run."""
    from posetrak.db.db import create_session

    path = tmp_path / "session.db"
    conn = create_session(path)
    conn.execute("PRAGMA foreign_keys = OFF")
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "captures", id="cap", session_id="s", capture_number=1, label="Cap")
    for trial, start in (("A", 0.0), ("B", 20.0)):
        row(conn, "trials", id=trial, capture_id="cap", name=trial, time_start_s=start, time_end_s=start + 10)
        row(conn, "detection_runs", id=f"dr{trial}", shot_id="cap", trial_id=trial, created_at="2026-01-01")
        row(conn, "pose_observation_sequences", id=f"seq{trial}", detection_run_id=f"dr{trial}",
            time_start_s=start, time_end_s=start + 10)
    row(conn, "tracking_runs", id="own", observation_sequence_id="seqA", trial_id="A", ran_at="2026-01-02",
        name="with trial")
    row(conn, "tracking_runs", id="through", observation_sequence_id="seqA", ran_at="2026-01-03",
        name="through sequence")
    row(conn, "tracking_runs", id="other", observation_sequence_id="seqB", ran_at="2026-01-04", name="of B")
    conn.commit()
    yield conn, path
    conn.close()


def test_trial_page_lists_runs_without_trial_id_through_their_sequence(qapp, trial_runs):
    from PySide6.QtCore import Qt

    from app.ui.content_panels import TrialPanel

    panel = TrialPanel(trial_runs[0], "A")
    ids = {panel._trk_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(panel._trk_list.count())}
    assert ids == {"own", "through"}


def test_runner_records_the_trial_of_new_runs(trial_runs):
    from posetrak.tracker import runner

    conn, path = trial_runs
    row(conn, "tracking_runs", id="new", observation_sequence_id="seqB", ran_at="2026-01-05")
    conn.execute("UPDATE detection_runs SET trial_id = NULL WHERE id = 'drA'")
    row(conn, "tracking_runs", id="outside", observation_sequence_id="seqA", ran_at="2026-01-06")
    conn.commit()
    runner._record_trial(path, ["new", "outside", None])
    with sqlite3.connect(path) as check:
        trials = dict(check.execute("SELECT id, trial_id FROM tracking_runs WHERE id IN ('new', 'outside', 'own')"))
    assert trials == {"new": "B", "outside": None, "own": "A"}
