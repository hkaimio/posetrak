# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Run tracker with marker dots: the dialog builds the run that ``track run`` builds from the same
choices, a subject without dot slots runs as without the Markers group, and decisions that reach into
a score range are named. On the synthetic scene of the truth and score tests: tracklets 1 and 2 in the
learn range A (0-2 s), 3 and 4 in the score range B (4-6 s), all decided."""

import gc
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

pytest.importorskip("cv2")

import app.pose.run_tracker as ui  # noqa: E402
import posetrak.cli.track as cli  # noqa: E402
from posetrak.cli.main import main  # noqa: E402
from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config, set_default_tracker_config  # noqa: E402
from posetrak.tracker import subjects  # noqa: E402
from posetrak.tracker.runner import DotInputs, TrackerResult  # noqa: E402
from tests.app.test_run_tracker_default_config import _config_content  # noqa: E402
from tests.db.deletion_session import row  # noqa: E402
from tests.markers.test_truth_scores import RunClock, imported, session  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _collect_old_widgets():
    gc.collect()


@pytest.fixture
def scene(session, monkeypatch, tmp_path):
    """The scene with a person sequence of the trial that holds the dots of its detection run."""
    conn, base, path = session
    monkeypatch.setattr(subjects, "RunClock", RunClock)
    row(conn, "sync_configs", id="sync1", shot_id="capture", created_by="test")
    conn.execute("UPDATE captures SET extrinsic_calibration_id = 'cal1'")
    conn.execute("UPDATE trials SET time_start_s = 0, time_end_s = 10")
    row(conn, "detection_runs", id="posedr", shot_id="capture", sync_config_id="sync1", trial_id="trial",
        time_start_s=0, time_end_s=10, detector_model="yolo", pose_model="rtmpose", created_at="2026-01-02",
        status="complete")
    row(conn, "pose_observation_sequences", id="seq", shot_id="capture", sync_config_id="sync1",
        time_start_s=0, time_end_s=10, detection_run_id="posedr")
    row(conn, "sequence_persons", sequence_id="seq", person_id=0, person_name="Ann", capture_person_id="person",
        subject_id="person")
    row(conn, "pose_observations", sequence_id="seq", camera_instance_id="a", source="dots", detection_run_id="dots")
    seed_baseline_tracker_config(conn)
    set_default_tracker_config(conn, edit_config(conn, "factory-defaults", explain="dots"), trial_id="trial")
    conn.commit()
    binary = tmp_path / "posetrak-tracker"
    binary.touch()
    return conn, base, str(path), binary


def dialog_run(qapp, conn, path, binary, out, monkeypatch, *, start=None, end=None, prepare=None):
    """The kwargs Run tracker gives the tracker thread, and the widget."""
    used = {}

    def thread(**kwargs):
        used.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(ui, "_TrackerThread", thread)
    dialog = ui.RunTrackerDialog(conn, path, "seq")
    widget = dialog._widget
    widget.dialog = dialog                       # kept alive with the widget
    widget._binary_edit.setText(str(binary))
    widget._out_dir_edit.setText(str(out))
    for edit, value in ((widget._start_edit, start), (widget._end_edit, end)):
        if value is not None:
            edit.setText(str(value))
    if prepare:
        prepare(widget)
    widget._start_tracking()
    widget._thread = None
    return used, widget


def command_run(conn, path, binary, out, monkeypatch, *args):
    used = {}

    def run_tracker(*a, **kwargs):
        used.update(kwargs, sequence_id=a[1], skeleton_id=a[2], config_id=a[3])
        return TrackerResult(0, "run")

    monkeypatch.setattr(cli, "run_tracker", run_tracker)
    result = CliRunner().invoke(main, ["--session", path, "track", "run", "--sequence", "seq", "--binary", str(binary),
                                       "--output-dir", str(out), *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return used, result.output


RUN = ("sequence_id", "skeleton_id", "start_time", "end_time", "seg_run_id", "seg_mask_label", "seg_revision", "dot")


def test_the_dialog_builds_the_run_of_the_command_for_a_subject_with_dots(qapp, scene, monkeypatch, tmp_path):
    conn, base, path, binary = scene
    set_id = imported(conn, base)
    conn.execute("UPDATE capture_persons SET default_skeleton_id = (SELECT skeleton_id FROM marker_placement_sets"
                 " WHERE id = ?)", (set_id,))
    conn.commit()
    ui_run, widget = dialog_run(qapp, conn, path, binary, tmp_path / "ui", monkeypatch, start=0, end=3)
    box = widget._markers_box
    assert not box.isHidden() and widget._row_placement_set(0) == set_id
    assert "no dot slots" not in widget._skeleton_source_label.text()
    assert box.choice() == subjects.DotChoice("dots", "trial")            # decisions on by default

    cli_run, _ = command_run(conn, path, binary, tmp_path / "cli", monkeypatch, "--placement-set", set_id[:8],
                             "--dot-detection-run", "dots", "--dot-edits-trial", "trial",
                             "--start-time", "0", "--end-time", "3")
    assert {k: ui_run[k] for k in RUN} == {k: cli_run[k] for k in RUN}
    assert ui_run["dot"].placement_set_id == set_id and ui_run["dot"].rules
    assert _config_content(conn, ui_run["config_id"]) == _config_content(conn, cli_run["config_id"])


def test_a_subject_without_dot_slots_runs_without_markers(qapp, scene, monkeypatch, tmp_path):
    conn, base, path, binary = scene
    conn.execute("UPDATE capture_persons SET default_skeleton_id = ?", (base,))
    conn.commit()
    ui_run, widget = dialog_run(qapp, conn, path, binary, tmp_path / "ui", monkeypatch)
    assert widget._markers_box.isHidden() and widget._row_placement_set(0) is None
    assert widget._skeleton_source_label.text().endswith(
        "; it has no dot slots, so the tracker will not use the dots of this sequence")
    assert (ui_run["dot"], ui_run["seg_run_id"], ui_run["seg_mask_label"]) == (DotInputs(), None, None)
    cli_run, _ = command_run(conn, path, binary, tmp_path / "cli", monkeypatch, "--skeleton", base[:12])
    assert {k: ui_run[k] for k in RUN} == {k: cli_run[k] for k in RUN}
    assert _config_content(conn, ui_run["config_id"]) == _config_content(conn, cli_run["config_id"])


def test_decisions_reaching_into_a_score_range_are_named(qapp, scene, monkeypatch, tmp_path):
    conn, base, path, binary = scene
    set_id = imported(conn, base)
    conn.execute("UPDATE capture_persons SET default_skeleton_id = (SELECT skeleton_id FROM marker_placement_sets"
                 " WHERE id = ?)", (set_id,))
    conn.commit()
    _, widget = dialog_run(qapp, conn, path, binary, tmp_path / "ui", monkeypatch)
    warning = widget._markers_box._warning
    assert not warning.isHidden() and "score range 'B'" in warning.text() and "not be independent" in warning.text()
    widget._end_edit.setText("3")                 # the run no longer reaches B
    widget._show_independence()
    assert warning.isHidden()
    widget._end_edit.clear()
    widget._markers_box._decisions.setChecked(False)
    assert warning.isHidden()
    _, output = command_run(conn, path, binary, tmp_path / "cli", monkeypatch, "--placement-set", set_id,
                            "--dot-detection-run", "dots", "--dot-edits-trial", "trial")
    assert "reach into score range 'B'" in output


def test_the_strict_mask_box_changes_the_configuration_as_the_command_options_would(qapp):
    from app.pose.run_markers import MarkersBox

    box = MarkersBox()
    box._strict.setEnabled(True)
    box._strict.setChecked(True)
    assert box.strict(was_on=True) == (None, False)                              # no option
    assert box.strict(was_on=False) == (subjects.StrictMask(), False)            # --strict-mask
    box._window.setText("30")
    assert box.strict(was_on=True) == (subjects.StrictMask(window=30), False)    # --strict-mask --mask-window 30
    box._strict.setChecked(False)
    assert box.strict(was_on=True) == (None, True)                               # --no-strict-mask
    assert box.strict(was_on=False) == (None, False)


def test_the_boxes_name_runs_and_sets_with_their_ids_in_the_tooltips(qapp, scene, monkeypatch, tmp_path):
    from PySide6.QtCore import Qt

    from tests.markers.test_truth_scores import proposals

    conn, base, path, binary = scene
    set_id = imported(conn, base)
    stored = proposals(conn, set_id)
    conn.execute("UPDATE detection_runs SET name = 'Dots 4', time_start_s = 1862, time_end_s = 1932 WHERE id = 'dots'")
    conn.execute("UPDATE detection_runs SET name = 'Pose 1' WHERE id = 'posedr'")
    conn.execute("UPDATE capture_persons SET default_skeleton_id = (SELECT skeleton_id FROM marker_placement_sets"
                 " WHERE id = ?)", (set_id,))
    conn.commit()
    _, widget = dialog_run(qapp, conn, path, binary, tmp_path / "ui", monkeypatch)
    box = widget._markers_box
    assert box._dot_run.currentText().startswith("Dots 4 \u00b7 1862\u20131932 s \u00b7 ")
    assert "dots" in box._dot_run.itemData(0, Qt.ItemDataRole.ToolTipRole)
    texts = [box._proposals.itemText(i) for i in range(box._proposals.count())]
    assert texts[-1].startswith("Proposals ") and stored[:8] not in texts[-1]
    assert box._proposals.itemData(len(texts) - 1, Qt.ItemDataRole.ToolTipRole) == stored
    runs = widget._people_table.cellWidget(0, 1)
    assert runs.currentText() == "Pose 1  0.0–10.0 s"
    assert "posedr" in runs.itemData(0, Qt.ItemDataRole.ToolTipRole)
    placements = widget._people_table.cellWidget(0, 3)
    assert placements.currentData() == set_id and set_id not in placements.currentText()
