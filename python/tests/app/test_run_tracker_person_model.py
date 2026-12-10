# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for phase 5 of the config-improvements design doc: RunTrackerWidget's
people table switching its data source to a trial's capture's
capture_persons when any are defined, falling back to the original
free-text-name discovery when none are (existing captures that haven't
adopted the person model yet).

Pure widget-construction and DB-state assertions -- no display needed (qapp
fixture forces the offscreen Qt platform, see conftest.py).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialogButtonBox, QPushButton

from posetrak.db.db import create_session
from posetrak.db.manage_config import BASELINE_CONFIG_ID
from posetrak.db.manage_person import create_person


@pytest.fixture()
def session_db(tmp_path: Path):
    conn = create_session(tmp_path / "session.db")
    yield conn
    conn.close()


def _make_trial(conn: sqlite3.Connection, capture_id: str = "cap1", trial_id: str = "trial1") -> None:
    conn.execute(
        "INSERT INTO mocap_sessions (id, recorded_at) VALUES ('sess1', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO captures (id, session_id, capture_number) VALUES (?, 'sess1', 1)",
        (capture_id,),
    )
    conn.execute(
        "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
        "VALUES (?, ?, 'take 1', 0.0, 1.0)",
        (trial_id, capture_id),
    )
    conn.commit()


def _make_detection_run_with_sequence(
    conn: sqlite3.Connection,
    *,
    detection_run_id: str,
    seq_id: str,
    capture_id: str,
    trial_id: str,
    person_name: str,
    capture_person_id: str | None,
) -> None:
    """Add a detection run + sequence + sequence_persons row a person's
    row can be discovered from, in either mode."""
    conn.execute(
        "INSERT OR IGNORE INTO sync_configs (id, shot_id) VALUES ('sync1', ?)", (capture_id,)
    )
    conn.execute(
        "INSERT INTO detection_runs "
        "(id, shot_id, sync_config_id, trial_id, time_start_s, time_end_s, "
        " detector_model, pose_model, created_at) "
        "VALUES (?, ?, 'sync1', ?, 0.0, 1.0, 'yolo', 'rtmpose', '2026-01-01')",
        (detection_run_id, capture_id, trial_id),
    )
    conn.execute(
        "INSERT INTO pose_observation_sequences "
        "(id, shot_id, sync_config_id, time_start_s, time_end_s, detection_run_id) "
        "VALUES (?, ?, 'sync1', 0.0, 1.0, ?)",
        (seq_id, capture_id, detection_run_id),
    )
    conn.execute(
        "INSERT INTO sequence_persons (sequence_id, person_id, person_name, capture_person_id) "
        "VALUES (?, 0, ?, ?)",
        (seq_id, person_name, capture_person_id),
    )
    conn.commit()


def _make_skeleton(conn: sqlite3.Connection, skel_id: str, name: str) -> None:
    conn.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) "
        "VALUES (?, ?, 'name: x', '2026-01-01')",
        (skel_id, name),
    )
    conn.commit()


def _select_trial(widget) -> None:
    """Select trial1 the same way the real combo would (added directly,
    bypassing _refresh_trials()'s own detection-run/sequence-join query --
    irrelevant to what these tests are checking)."""
    widget._trial_combo.addItem("trial1", {"trial_id": "trial1"})
    widget._trial_combo.setCurrentIndex(widget._trial_combo.count() - 1)


def test_capture_persons_used_when_defined(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    _make_skeleton(session_db, "skel-a", "Skeleton A")
    person_id = create_person(session_db, "cap1", "Alice", default_skeleton_id="skel-a")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=person_id,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    assert w._people_table.rowCount() == 1
    chk = w._people_table.cellWidget(0, 0)
    assert isinstance(chk, QCheckBox)
    assert chk.text() == "Alice"
    assert chk.isChecked() is True
    assert w._add_person_btn.isHidden() is True

    # Default skeleton pre-filled from the person's own default.
    skel_combo = w._people_table.cellWidget(0, 2)
    assert skel_combo.currentData() == "skel-a"

    # Single detection run -- picker present but not needed, so disabled.
    dr_combo = w._people_table.cellWidget(0, 1)
    assert isinstance(dr_combo, QComboBox)
    assert dr_combo.count() == 1
    assert dr_combo.isEnabled() is False


def test_legacy_free_text_mode_when_no_capture_persons_defined(qapp, session_db) -> None:
    """A capture that hasn't defined any capture_persons yet must keep
    working exactly as before (combo-based row 0, "Add person…" visible)."""
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    _make_skeleton(session_db, "skel-a", "Skeleton A")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=None,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    assert w._people_table.rowCount() == 1
    widget = w._people_table.cellWidget(0, 0)
    assert isinstance(widget, QComboBox)  # legacy person picker, not a checkbox
    assert w._add_person_btn.isHidden() is False


def test_capture_person_with_multiple_detection_runs_enables_picker(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    person_id = create_person(session_db, "cap1", "Alice")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=person_id,
    )
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr2", seq_id="seq2", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=person_id,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    dr_combo = w._people_table.cellWidget(0, 1)
    assert dr_combo.count() == 2
    assert dr_combo.isEnabled() is True


def test_capture_person_with_no_observations_in_trial_is_skipped(qapp, session_db) -> None:
    """A defined capture person with no detection-run observations in this
    particular trial shouldn't produce an unusable row."""
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    create_person(session_db, "cap1", "Alice")  # no detection run for her at all

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    assert w._people_table.rowCount() == 0


# ---------------------------------------------------------------------------
# preselect_sequence()
#
# Regression coverage for the real bug found 2026-08-24: opening "Run
# Tracker" from a specific person's panel used to unconditionally drop
# every other row from the people table, a behavior left over from before
# capture_persons mode's checkbox roster existed. In that mode it silently
# collapsed every run down to a single person -- with "Add person..."
# hidden in that mode, there was no way to bring the rest of the roster
# back, defeating cross-person tracking.
# ---------------------------------------------------------------------------


def test_preselect_sequence_keeps_capture_persons_roster(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    alice_id = create_person(session_db, "cap1", "Alice")
    bob_id = create_person(session_db, "cap1", "Bob")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=alice_id,
    )
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr2", seq_id="seq2", capture_id="cap1",
        trial_id="trial1", person_name="Bob", capture_person_id=bob_id,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)
    assert w._people_table.rowCount() == 2  # both rows present before preselecting

    w.preselect_sequence("seq1")  # opened from Alice's PersonPanel

    # Both people must still be listed -- cross-person tracking needs Bob's
    # row to still be there and toggleable, not silently discarded.
    assert w._people_table.rowCount() == 2
    names = {w._people_table.cellWidget(r, 0).text() for r in range(2)}
    assert names == {"Alice", "Bob"}

    alice_row = next(
        r for r in range(2) if w._people_table.cellWidget(r, 0).text() == "Alice"
    )
    bob_row = 1 - alice_row
    alice_chk = w._people_table.cellWidget(alice_row, 0)
    bob_chk = w._people_table.cellWidget(bob_row, 0)

    # Alice's row is locked onto the sequence this dialog was opened for.
    assert alice_chk.isChecked() is True
    assert alice_chk.isEnabled() is False
    assert w._people_table.cellWidget(alice_row, 1).isEnabled() is False

    # Bob's row is untouched -- still checked by default and fully
    # toggleable, so he can be added to (or dropped from) this run.
    assert bob_chk.isChecked() is True
    assert bob_chk.isEnabled() is True

    assert w._add_person_btn.isHidden() is True


def test_preselect_sequence_collapses_legacy_free_text_mode(qapp, session_db) -> None:
    """Legacy free-text mode has no fixed roster to preserve -- collapsing
    to the single matched row (as before) is still correct there, since
    "Add person..." stays visible to bring others back in that mode."""
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=None,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    w.preselect_sequence("seq1")

    assert w._people_table.rowCount() == 1
    widget = w._people_table.cellWidget(0, 0)
    assert isinstance(widget, QComboBox)
    assert widget.isEnabled() is False
    assert w._add_person_btn.isHidden() is False


def test_unchecked_row_excluded_from_skeleton_ids_and_run(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget

    _make_trial(session_db)
    _make_skeleton(session_db, "skel-a", "Skeleton A")
    person_id = create_person(session_db, "cap1", "Alice", default_skeleton_id="skel-a")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id="trial1", person_name="Alice", capture_person_id=person_id,
    )

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    _select_trial(w)

    assert w._current_skeleton_ids() == ["skel-a"]
    assert w._run_btn.isEnabled() is True

    chk = w._people_table.cellWidget(0, 0)
    chk.setChecked(False)

    assert w._current_skeleton_ids() == []
    assert w._run_btn.isEnabled() is False


def _skeletons(conn):
    _make_skeleton(conn, "skel-f", "Default female")
    _make_skeleton(conn, "skel-m", "Default male")


def _make_tracking_run(conn, run_id, seq_id, skeleton_id, ran_at, subject_id=None):
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        "INSERT INTO tracking_runs (id, observation_sequence_id, tracker_config_id, skeleton_id,"
        " extrinsic_calibration_id, sync_config_id, ran_at, posetrak_version, active_camera_ids,"
        " marker_names) VALUES (?, ?, 'cfg', ?, 'ext', 'sync1', ?, 'v', '[]', '[]')",
        (run_id, seq_id, skeleton_id, ran_at))
    conn.execute(
        "INSERT INTO tracking_run_persons (run_id, person_id, skeleton_id, subject_id)"
        " VALUES (?, 0, ?, ?)", (run_id, skeleton_id, subject_id))
    conn.commit()


def _alice(conn, default=None, *, trial_id="trial1"):
    _make_trial(conn)
    _skeletons(conn)
    person_id = create_person(conn, "cap1", "Alice", default_skeleton_id=default)
    _make_detection_run_with_sequence(
        conn, detection_run_id="dr1", seq_id="seq1", capture_id="cap1",
        trial_id=trial_id, person_name="Alice", capture_person_id=person_id,
    )
    return person_id


def _widget(conn):
    from app.pose.run_tracker import RunTrackerWidget

    w = RunTrackerWidget()
    w.set_session(conn, str(conn.execute("PRAGMA database_list").fetchone()[2]))
    return w


def test_person_without_runs_or_default_has_to_choose_a_skeleton(qapp, session_db) -> None:
    _alice(session_db)
    w = _widget(session_db)
    combo = w._people_table.cellWidget(0, 2)

    assert combo.currentText() == "(choose)" and combo.currentData() is None
    assert not w._run_btn.isEnabled()
    assert not w._skeleton_reason_label.isHidden()
    assert w._skeleton_reason_label.text() == "Choose a skeleton for Alice to run the tracker."
    assert w._skeleton_source_label.isHidden()

    combo.setCurrentIndex(combo.findData("skel-m"))

    assert w._run_btn.isEnabled() and w._skeleton_reason_label.isHidden()
    assert w._skeleton_source_label.text() == "Alice: skeleton chosen here"

    # An unchecked person needs no skeleton and gives no reason.
    combo.setCurrentIndex(0)
    w._people_table.cellWidget(0, 0).setChecked(False)
    assert w._skeleton_reason_label.isHidden()


def test_person_default_skeleton_is_preselected_and_named(qapp, session_db) -> None:
    _alice(session_db, "skel-m")
    w = _widget(session_db)

    assert w._people_table.cellWidget(0, 2).currentData() == "skel-m"
    assert w._skeleton_source_label.text() == "Alice: the person's default skeleton"
    assert w._run_btn.isEnabled()


def test_the_default_wins_over_the_last_run_and_the_difference_is_said(qapp, session_db) -> None:
    person_id = _alice(session_db, "skel-f")
    _make_tracking_run(session_db, "new", "seq1", "skel-m", "2026-02-02T12:00:00Z", person_id)
    w = _widget(session_db)

    assert w._people_table.cellWidget(0, 2).currentData() == "skel-f"
    note = w._skeleton_source_label.text()
    assert note.startswith("Alice: the person's default skeleton; the last tracking run, 2026-02-02 ")
    assert "\n" not in note


@pytest.mark.parametrize("subject_recorded", [True, False])
def test_newest_tracking_run_is_used_without_a_default(qapp, session_db, subject_recorded) -> None:
    person_id = _alice(session_db)
    subject = person_id if subject_recorded else None
    _make_tracking_run(session_db, "new", "seq1", "skel-m", "2026-02-02T12:00:00Z", subject)
    _make_tracking_run(session_db, "old", "seq1", "skel-f", "2026-01-02T12:00:00Z", subject)
    w = _widget(session_db)

    assert w._people_table.cellWidget(0, 2).currentData() == "skel-m"
    assert w._skeleton_source_label.text().startswith(
        "Alice: skeleton of the last tracking run, 2026-02-02 ")


def test_another_persons_run_is_not_used(qapp, session_db) -> None:
    _alice(session_db)
    bob = create_person(session_db, "cap1", "Bob")
    _make_detection_run_with_sequence(
        session_db, detection_run_id="dr2", seq_id="seq2", capture_id="cap1",
        trial_id="trial1", person_name="Bob", capture_person_id=bob,
    )
    _make_tracking_run(session_db, "r", "seq2", "skel-m", "2026-02-02T12:00:00Z", bob)
    w = _widget(session_db)

    assert w._people_table.cellWidget(0, 2).currentData() is None
    assert w._people_table.cellWidget(1, 2).currentData() == "skel-m"
    assert not w._run_btn.isEnabled()


def test_sequence_without_a_trial_uses_the_newest_run(qapp, session_db) -> None:
    person_id = _alice(session_db, trial_id=None)
    _make_tracking_run(session_db, "r", "seq1", "skel-m", "2026-02-02T12:00:00Z", person_id)
    w = _widget(session_db)
    w.preselect_sequence("seq1")

    assert w._people_table.cellWidget(0, 2).currentData() == "skel-m"
    assert "last tracking run" in w._skeleton_source_label.text()


def test_free_text_person_change_changes_the_preselection(qapp, session_db) -> None:
    _make_trial(session_db)
    _skeletons(session_db)
    for n, name in enumerate(("Alice", "Bob")):
        _make_detection_run_with_sequence(
            session_db, detection_run_id=f"dr{n}", seq_id=f"seq{n}", capture_id="cap1",
            trial_id="trial1", person_name=name, capture_person_id=None,
        )
    _make_tracking_run(session_db, "r", "seq1", "skel-m", "2026-02-02T12:00:00Z")
    w = _widget(session_db)
    skeleton = w._people_table.cellWidget(0, 2)
    assert skeleton.currentData() is None and not w._run_btn.isEnabled()

    w._people_table.cellWidget(0, 0).setCurrentIndex(1)  # Bob

    assert skeleton.currentData() == "skel-m" and w._run_btn.isEnabled()
    assert w._skeleton_source_label.text().startswith("Bob: skeleton of the last tracking run")


# ---------------------------------------------------------------------------
# Velocity-mode cameras
# ---------------------------------------------------------------------------


def _two_people_with_different_cameras(conn):
    """Capture cameras A-D: Alice is observed by B and C, Bob by A and C, nobody by D."""
    _make_trial(conn)
    _skeletons(conn)
    conn.execute("PRAGMA foreign_keys = OFF")
    for label in "ABCD":
        conn.execute(
            "INSERT INTO camera_instances (id, camera_model_id, label) VALUES (?, 'model', ?)",
            (f"cam-{label}", label))
        conn.execute(
            "INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path,"
            " first_video_frame, last_video_frame, actual_fps)"
            " VALUES (?, 'cap1', ?, 'x.mp4', 0, 100, 30.0)", (f"video-{label}", f"cam-{label}"))
    for number, (name, cameras) in enumerate((("Alice", "BC"), ("Bob", "AC")), start=1):
        person_id = create_person(conn, "cap1", name, default_skeleton_id="skel-m")
        _make_detection_run_with_sequence(
            conn, detection_run_id=f"dr{number}", seq_id=f"seq{number}", capture_id="cap1",
            trial_id="trial1", person_name=name, capture_person_id=person_id)
        for label in cameras:
            conn.execute(
                "INSERT INTO pose_observations (sequence_id, camera_instance_id, video_frame,"
                " timestamp_s, person_id, kp_blob) VALUES (?, ?, 0, 0.0, 0, x'00')",
                (f"seq{number}", f"cam-{label}"))
    conn.commit()


def _edit_velocity_cameras(widget, *clicks: str) -> list[str]:
    """Press "Edit…", click the named cameras in the dialog and accept it.
    Returns the cameras the dialog offered."""
    offered: list[str] = []

    def _use_dialog() -> None:
        dialog = QApplication.activeModalWidget()
        boxes = {box.text(): box for box in dialog.findChildren(QCheckBox)}
        offered.extend(boxes)
        for name in clicks:
            boxes[name].click()
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()

    [button] = [b for b in widget._config_widget.findChildren(QPushButton) if b.text() == "Edit…"]
    QTimer.singleShot(0, _use_dialog)
    button.click()
    return offered


def _velocity(widget) -> tuple[list[int], str]:
    config = widget._config_widget
    return config._collect_config_overrides()["velocity_mode_camera_ids"], config._vel_cam_label.text()


def test_velocity_cameras_are_numbered_over_the_included_sequences(qapp, session_db) -> None:
    _two_people_with_different_cameras(session_db)
    w = _widget(session_db)
    _select_trial(w)
    bob = w._people_table.cellWidget(1, 0)
    assert bob.text() == "Bob"

    assert _edit_velocity_cameras(w, "C") == ["A", "B", "C"]
    assert _velocity(w) == ([2], "C")

    bob.click()  # Alice alone: her cameras, numbered from 0
    assert _velocity(w) == ([1], "C")
    assert _edit_velocity_cameras(w) == ["B", "C"]

    bob.click()
    assert _velocity(w) == ([2], "C")


def test_velocity_camera_returns_with_the_sequence_that_has_it(qapp, session_db) -> None:
    _two_people_with_different_cameras(session_db)
    w = _widget(session_db)
    _select_trial(w)
    bob = w._people_table.cellWidget(1, 0)
    _edit_velocity_cameras(w, "A", "C")

    bob.click()
    assert _velocity(w) == ([1], "C")
    bob.click()
    assert _velocity(w) == ([0, 2], "A, C")


def test_stored_velocity_index_names_the_camera_of_the_runs_numbering(qapp, session_db) -> None:
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    _two_people_with_different_cameras(session_db)
    seed_baseline_tracker_config(session_db)
    config_id = edit_config(session_db, BASELINE_CONFIG_ID, velocity_mode_camera_ids=[1])
    session_db.execute(
        "UPDATE trials SET default_tracker_config_id = ? WHERE id = 'trial1'", (config_id,))
    session_db.commit()
    w = _widget(session_db)
    _select_trial(w)

    assert _velocity(w) == ([1], "B")
