# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for phase 3 of the config-improvements design doc: the tracker-
config-editor extraction (TrackerConfigWidget) and the trial/capture
"Default tracker config" row (build_default_config_row/DefaultConfigDialog).

Pure widget-construction and DB-state assertions -- no display needed
(qapp fixture forces the offscreen Qt platform, see conftest.py). The
interactive walkthrough CLAUDE.md requires for genuinely new UI is still
separate, out of scope for source-only work.
"""

from __future__ import annotations

import gc
import json
import sqlite3
from pathlib import Path

import pytest

from posetrak.db.db import create_session
from posetrak.db.manage_config import (
    BASELINE_CONFIG_ID,
    create_config_from_toml,
    set_default_tracker_config,
)


@pytest.fixture(autouse=True)
def _collect_old_widgets():
    """Destroy earlier tests' widgets between tests: in a long test process, a garbage
    collection that destroys them while another widget is being built can crash Qt."""
    gc.collect()


def _make_capture_and_trial(conn: sqlite3.Connection) -> tuple[str, str]:
    conn.execute(
        "INSERT INTO mocap_sessions (id, recorded_at) VALUES ('sess1', '2026-01-01')"
    )
    conn.execute(
        "INSERT INTO captures (id, session_id, capture_number) VALUES ('cap1', 'sess1', 1)"
    )
    conn.execute(
        "INSERT INTO trials (id, capture_id, name) VALUES ('trial1', 'cap1', 'take 1')"
    )
    conn.commit()
    return "cap1", "trial1"


@pytest.fixture()
def session_db(tmp_path: Path):
    conn = create_session(tmp_path / "session.db")
    yield conn
    conn.close()


def _write_toml(tmp_path: Path, process_noise_std: float = 0.1) -> Path:
    p = tmp_path / "cfg.toml"
    p.write_text(f"[tracking]\nprocess_noise_std = {process_noise_std}\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# TrackerConfigWidget (extracted from RunTrackerWidget)
# ---------------------------------------------------------------------------


def test_tracker_config_widget_constructs_standalone(qapp) -> None:
    from app.pose.run_tracker import TrackerConfigWidget

    w = TrackerConfigWidget()
    assert w._config_tabs.count() == 8
    assert w.loaded_config_id is None


def test_tracker_config_widget_collect_apply_round_trip(qapp, session_db) -> None:
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    # session DBs aren't seeded with the baseline config at creation (unlike
    # registries) -- see the design doc's self-containment note.
    seed_baseline_tracker_config(session_db)

    w = TrackerConfigWidget()
    w.set_connection(session_db)
    w._proc_noise_std.setValue(0.42)
    w._use_relative.setChecked(True)
    w._relative_min_conf.setValue(0.6)

    new_id = edit_config(
        session_db, BASELINE_CONFIG_ID, is_named=True, name="rt-test",
        **w.collect_overrides(),
    )
    row = session_db.execute(
        "SELECT * FROM tracker_configs WHERE id = ?", (new_id,)
    ).fetchone()
    assert row["process_noise_std"] == pytest.approx(0.42)
    assert row["use_relative_observations"] == 1

    w2 = TrackerConfigWidget()
    w2.load_config_row(new_id, "rt-test", row)
    assert w2._proc_noise_std.value() == pytest.approx(0.42)
    assert w2._use_relative.isChecked() is True
    assert w2.loaded_config_id == new_id
    assert w2.loaded_config_name == "rt-test"


def test_collect_overrides_velocity_cameras_explicitly_cleared(qapp, session_db) -> None:
    """Unchecking every velocity-mode camera must produce an explicit empty
    list override, not None -- edit_config() treats None as 'keep the source
    row's value', so a bare None here would silently keep inheriting whatever
    velocity_mode_camera_ids the *previous* config already had instead of
    clearing it. Confirmed live, 2026-08-23: Harri unchecked a camera's
    velocity-mode checkbox, re-ran tracking twice, and both runs still showed
    it enabled."""
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)

    # A parent config with velocity mode already on for camera index 2.
    parent_id = edit_config(
        session_db, BASELINE_CONFIG_ID, is_named=True, name="parent-with-velocity",
        velocity_mode_camera_ids=[2],
    )
    parent_row = session_db.execute(
        "SELECT * FROM tracker_configs WHERE id = ?", (parent_id,)
    ).fetchone()

    w = TrackerConfigWidget()
    w.set_connection(session_db)
    w.load_config_row(parent_id, "parent-with-velocity", parent_row)
    assert w._velocity_cam_indices == {2}

    # Simulate the user opening "Velocity mode cameras" and unchecking the
    # only selected one.
    w._velocity_cam_indices = set()

    new_id = edit_config(session_db, parent_id, **w.collect_overrides())
    row = session_db.execute(
        "SELECT velocity_mode_camera_ids FROM tracker_configs WHERE id = ?", (new_id,)
    ).fetchone()
    assert json.loads(row["velocity_mode_camera_ids"]) == []


def test_collect_overrides_nis_feedback_explicitly_disabled(qapp, session_db) -> None:
    """Same None-means-inherit trap as velocity cameras, for the other
    checkbox-gated list field with no separate always-explicit enable
    column."""
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)

    w = TrackerConfigWidget()
    w.set_connection(session_db)
    w._nis_feedback_enabled.setChecked(True)
    parent_id = edit_config(
        session_db, BASELINE_CONFIG_ID, is_named=True, name="parent-with-nis",
        **w.collect_overrides(),
    )
    parent_row = session_db.execute(
        "SELECT * FROM tracker_configs WHERE id = ?", (parent_id,)
    ).fetchone()
    assert json.loads(parent_row["nis_feedback_scopes"])  # non-empty

    w2 = TrackerConfigWidget()
    w2.set_connection(session_db)
    w2.load_config_row(parent_id, "parent-with-nis", parent_row)
    assert w2._nis_feedback_enabled.isChecked() is True
    w2._nis_feedback_enabled.setChecked(False)

    new_id = edit_config(session_db, parent_id, **w2.collect_overrides())
    row = session_db.execute(
        "SELECT nis_feedback_scopes FROM tracker_configs WHERE id = ?", (new_id,)
    ).fetchone()
    assert json.loads(row["nis_feedback_scopes"]) == []


# ---------------------------------------------------------------------------
# DefaultConfigDialog
# ---------------------------------------------------------------------------


def test_default_config_dialog_requires_exactly_one_scope(qapp, session_db) -> None:
    from app.pose.run_tracker import DefaultConfigDialog

    with pytest.raises(ValueError, match="exactly one"):
        DefaultConfigDialog(session_db)
    with pytest.raises(ValueError, match="exactly one"):
        DefaultConfigDialog(session_db, trial_id="t1", capture_id="c1")


def test_default_config_dialog_loads_resolved_baseline(qapp, session_db) -> None:
    from app.pose.run_tracker import DefaultConfigDialog

    _capture_id, trial_id = _make_capture_and_trial(session_db)
    dlg = DefaultConfigDialog(session_db, trial_id=trial_id)
    assert dlg._config_widget.loaded_config_id == BASELINE_CONFIG_ID


def test_default_config_dialog_set_as_default_repoints_only_its_own_scope(
    qapp, session_db, tmp_path: Path
) -> None:
    from app.pose.run_tracker import DefaultConfigDialog

    capture_id, trial_id = _make_capture_and_trial(session_db)
    dlg = DefaultConfigDialog(session_db, trial_id=trial_id)
    dlg._config_widget._proc_noise_std.setValue(0.77)
    dlg._set_as_default()

    trial_row = session_db.execute(
        "SELECT default_tracker_config_id FROM trials WHERE id = ?", (trial_id,)
    ).fetchone()
    capture_row = session_db.execute(
        "SELECT default_tracker_config_id FROM captures WHERE id = ?", (capture_id,)
    ).fetchone()
    assert trial_row["default_tracker_config_id"] is not None
    assert capture_row["default_tracker_config_id"] is None

    new_cfg = session_db.execute(
        "SELECT process_noise_std, is_named FROM tracker_configs WHERE id = ?",
        (trial_row["default_tracker_config_id"],),
    ).fetchone()
    assert new_cfg["process_noise_std"] == pytest.approx(0.77)
    assert new_cfg["is_named"] == 0  # "Set as default" is not a named save

    # Re-opening resolves to the newly-set config, not the baseline again.
    dlg2 = DefaultConfigDialog(session_db, trial_id=trial_id)
    assert dlg2._config_widget.loaded_config_id == trial_row["default_tracker_config_id"]
    assert dlg2._config_widget._proc_noise_std.value() == pytest.approx(0.77)


# ---------------------------------------------------------------------------
# build_default_config_row
# ---------------------------------------------------------------------------


def test_build_default_config_row_shows_own_default(qapp, session_db, tmp_path: Path) -> None:
    from app.pose.run_tracker import build_default_config_row
    from PySide6.QtWidgets import QLabel

    capture_id, _trial_id = _make_capture_and_trial(session_db)
    toml_path = _write_toml(tmp_path)
    cfg_id = create_config_from_toml(session_db, "my-capture-config", toml_path)
    set_default_tracker_config(session_db, cfg_id, capture_id=capture_id)

    row_widget = build_default_config_row(session_db, capture_id=capture_id)
    status_label = row_widget.findChildren(QLabel)[1]
    assert status_label.text() == "my-capture-config"


def test_build_default_config_row_shows_inherited_from_capture(
    qapp, session_db, tmp_path: Path
) -> None:
    from app.pose.run_tracker import build_default_config_row
    from PySide6.QtWidgets import QLabel

    capture_id, trial_id = _make_capture_and_trial(session_db)
    toml_path = _write_toml(tmp_path)
    cfg_id = create_config_from_toml(session_db, "my-capture-config", toml_path)
    set_default_tracker_config(session_db, cfg_id, capture_id=capture_id)

    row_widget = build_default_config_row(session_db, trial_id=trial_id)
    status_label = row_widget.findChildren(QLabel)[1]
    assert status_label.text() == "my-capture-config (inherited)"


def test_build_default_config_row_falls_back_to_baseline(qapp, session_db) -> None:
    from app.pose.run_tracker import build_default_config_row
    from PySide6.QtWidgets import QLabel

    _capture_id, trial_id = _make_capture_and_trial(session_db)
    row_widget = build_default_config_row(session_db, trial_id=trial_id)
    status_label = row_widget.findChildren(QLabel)[1]
    assert status_label.text() == "(factory defaults) (inherited)"


# ---------------------------------------------------------------------------
# Live-review fixes, 2026-07-24: status-label dirty tracking, stage-override
# load/save round trip, DefaultConfigDialog stage discovery, RunTrackerWidget
# auto-loading a trial's default.
# ---------------------------------------------------------------------------

_SKELETON_WITH_HANDS = """
name: test
groups:
  - name: main
    joints: [hips]
    markers: []
  - name: HandL
    joints: [hand.L]
    markers: []
    freeflyer_joint: forearm.L
    ref_marker: MRK-wrist.L
"""


def test_status_label_shows_bare_name_when_unmodified(
    qapp, session_db, tmp_path: Path
) -> None:
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import create_config_from_toml, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)
    cfg_id = create_config_from_toml(session_db, "my-cfg", _write_toml(tmp_path))
    row = session_db.execute("SELECT * FROM tracker_configs WHERE id = ?", (cfg_id,)).fetchone()

    w = TrackerConfigWidget()
    w.set_connection(session_db)
    w.load_config_row(cfg_id, "my-cfg", row)
    assert w._config_status_label.text() == "my-cfg"

    w._proc_noise_std.setValue(w._proc_noise_std.value() + 1.0)
    assert w._config_status_label.text() == "my-cfg (modified)"


def test_status_label_unnamed_snapshot_when_loaded_without_a_name(qapp, session_db) -> None:
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)
    new_id = edit_config(session_db, BASELINE_CONFIG_ID, is_named=False, process_noise_std=0.3)
    row = session_db.execute("SELECT * FROM tracker_configs WHERE id = ?", (new_id,)).fetchone()

    w = TrackerConfigWidget()
    w.load_config_row(new_id, None, row)
    assert w._config_status_label.text() == "(unnamed snapshot)"


def test_load_config_row_restores_stage_overrides(qapp, session_db) -> None:
    """A config with existing tracker_config_stages rows must show up as
    enabled, with its per-stage override values, when loaded back --
    otherwise editing (e.g.) a trial's already-hierarchical default starts
    from a blank table and silently drops the stage selection on save.
    """
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)
    session_db.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) "
        "VALUES ('skel1', 'test', ?, '2026-01-01')",
        (_SKELETON_WITH_HANDS,),
    )
    session_db.commit()

    cfg_id = edit_config(session_db, BASELINE_CONFIG_ID, is_named=True, name="hier-cfg")
    session_db.execute(
        "INSERT INTO tracker_config_stages (tracker_config_id, group_name, process_noise_std) "
        "VALUES (?, 'HandL', 0.25)",
        (cfg_id,),
    )
    session_db.commit()
    row = session_db.execute("SELECT * FROM tracker_configs WHERE id = ?", (cfg_id,)).fetchone()

    w = TrackerConfigWidget()
    w.set_connection(session_db)
    w.set_skeleton_ids(["skel1"])
    w.load_config_row(cfg_id, "hier-cfg", row)

    assert w._hierarchical_enabled.isChecked() is True
    assert w._stage_table.rowCount() == 1
    assert w._stage_table.item(0, 1).text() == "HandL"
    chk = w._stage_table.cellWidget(0, 0).findChild(type(w._hierarchical_enabled))
    assert chk.isChecked() is True
    proc_noise_edit = w._stage_table.cellWidget(0, 2)
    assert proc_noise_edit.text() == "0.25"

    # Loaded-and-untouched: label shows the bare name, not "(modified)",
    # and re-syncing (as _start_tracking()/_set_as_default() would) must
    # not have silently dropped the stage row.
    assert w._config_status_label.text() == "hier-cfg"
    w.sync_stage_overrides(cfg_id)
    stage_rows = session_db.execute(
        "SELECT group_name, process_noise_std FROM tracker_config_stages "
        "WHERE tracker_config_id = ?",
        (cfg_id,),
    ).fetchall()
    assert len(stage_rows) == 1
    assert stage_rows[0]["group_name"] == "HandL"
    assert stage_rows[0]["process_noise_std"] == pytest.approx(0.25)


def test_default_config_dialog_discovers_stages_from_all_session_skeletons(
    qapp, session_db
) -> None:
    """DefaultConfigDialog isn't tied to one person's skeleton choice, so it
    must offer every session skeleton's eligible stage groups -- otherwise
    the Hierarchical solver tab has nothing to discover and a trial/capture
    default can never have stages configured from this dialog at all.
    """
    from app.pose.run_tracker import DefaultConfigDialog

    _capture_id, trial_id = _make_capture_and_trial(session_db)
    session_db.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) "
        "VALUES ('skel1', 'test', ?, '2026-01-01')",
        (_SKELETON_WITH_HANDS,),
    )
    session_db.commit()

    dlg = DefaultConfigDialog(session_db, trial_id=trial_id)
    assert dlg._config_widget._skeleton_ids == ["skel1"]
    dlg._config_widget._hierarchical_enabled.setChecked(True)
    dlg._config_widget._refresh_stage_table()
    assert dlg._config_widget._stage_table.rowCount() == 1
    assert dlg._config_widget._stage_table.item(0, 1).text() == "HandL"


# ---------------------------------------------------------------------------
# RunTrackerWidget auto-loading a trial's default config
# ---------------------------------------------------------------------------


def test_run_tracker_widget_loads_trial_default_on_trial_change(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config, \
        set_default_tracker_config

    seed_baseline_tracker_config(session_db)
    _capture_id, trial_id = _make_capture_and_trial(session_db)
    tuned_id = edit_config(
        session_db, BASELINE_CONFIG_ID, is_named=True, name="tuned", process_noise_std=0.55,
    )
    set_default_tracker_config(session_db, tuned_id, trial_id=trial_id)

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    w._load_trial_default_config(trial_id)

    assert w._config_widget.loaded_config_id == tuned_id
    assert w._config_widget.loaded_config_name == "tuned"
    assert w._config_widget._proc_noise_std.value() == pytest.approx(0.55)


def test_run_tracker_widget_set_trial_default_checkbox_repoints_trial(qapp, session_db) -> None:
    """_maybe_set_trial_default() -- called by _start_tracking() right after
    a run's config snapshot is created -- should repoint the trial's
    default_tracker_config_id only when the checkbox is checked."""
    from app.pose.run_tracker import RunTrackerWidget
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seed_baseline_tracker_config(session_db)
    _capture_id, trial_id = _make_capture_and_trial(session_db)
    config_id = edit_config(session_db, BASELINE_CONFIG_ID, is_named=False)

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    # _refresh_trials()'s own query requires a detection run + sequence to
    # list a trial (irrelevant here) -- add it directly instead so
    # _current_trial_id() resolves to trial_id.
    w._trial_combo.addItem("trial1", {"trial_id": trial_id})
    w._trial_combo.setCurrentIndex(w._trial_combo.count() - 1)

    # Unchecked: no-op.
    w._set_trial_default_chk.setChecked(False)
    w._maybe_set_trial_default(config_id)
    trial_row = session_db.execute(
        "SELECT default_tracker_config_id FROM trials WHERE id = ?", (trial_id,)
    ).fetchone()
    assert trial_row["default_tracker_config_id"] is None

    # Checked: repoints.
    w._set_trial_default_chk.setChecked(True)
    w._maybe_set_trial_default(config_id)
    trial_row = session_db.execute(
        "SELECT default_tracker_config_id FROM trials WHERE id = ?", (trial_id,)
    ).fetchone()
    assert trial_row["default_tracker_config_id"] == config_id


def test_person_row_skeleton_change_updates_config_widget_skeleton_ids(
    qapp, session_db
) -> None:
    """A person row's Skeleton combo previously had no change signal wired
    at all -- picking a different (e.g. hierarchical) skeleton never
    reached the config widget's set_skeleton_ids(), so "Refresh stages"
    kept discovering groups for whatever skeleton happened to be first in
    the combo at row-creation time, not the one actually selected.
    """
    from app.pose.run_tracker import RunTrackerWidget

    session_db.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) "
        "VALUES ('skel-plain', 'plain', 'name: plain\ngroups: []', '2026-01-01')"
    )
    session_db.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) "
        "VALUES ('skel-hier', 'hier', ?, '2026-01-01')",
        (_SKELETON_WITH_HANDS,),
    )
    session_db.commit()

    w = RunTrackerWidget()
    w.set_session(session_db, str(session_db.execute("PRAGMA database_list").fetchone()[2]))
    # Bypass the detection-run/sequence scaffolding _person_names_for_trial()
    # would otherwise require -- irrelevant to the combo-wiring bug itself.
    w._person_names_for_trial = lambda trial_id: ["alice"]
    row = w._insert_person_row("trial-x", used_names=set(), removable=False)
    assert row is not None

    combo = w._people_table.cellWidget(row, 2)
    # "hier" sorts before "plain" (_refresh_skeletons() orders by name), so
    # the combo already defaults to skel-hier -- switch to skel-plain first
    # so the later switch back to skel-hier is a real index change that
    # actually needs the currentIndexChanged wiring to propagate, not one
    # that would trivially "pass" from the row-creation default alone.
    plain_index = combo.findData("skel-plain")
    assert plain_index >= 0
    combo.setCurrentIndex(plain_index)
    assert w._config_widget._skeleton_ids == ["skel-plain"]

    hier_index = combo.findData("skel-hier")
    assert hier_index >= 0
    combo.setCurrentIndex(hier_index)
    assert w._config_widget._skeleton_ids == ["skel-hier"]


# ---------------------------------------------------------------------------
# One default for the UI and the CLI
# ---------------------------------------------------------------------------


def _add_skeleton(conn: sqlite3.Connection, skeleton_id: str, yaml_content: str) -> None:
    conn.execute(
        "INSERT INTO skeletons (id, name, yaml_content, created_at) VALUES (?, ?, ?, '2026-01-01')",
        (skeleton_id, skeleton_id, yaml_content),
    )


def _make_person_sequence(conn: sqlite3.Connection, *, trial_id: str | None = "trial1") -> str:
    """A capture with one person's sequence, in a trial or (trial_id None) in none."""
    _make_capture_and_trial(conn)
    conn.execute("PRAGMA foreign_keys = OFF")
    _add_skeleton(conn, "flat", "groups: []")
    _add_skeleton(conn, "hands", _SKELETON_WITH_HANDS)
    conn.execute("UPDATE trials SET time_start_s = 0, time_end_s = 1")
    conn.execute("UPDATE captures SET extrinsic_calibration_id = 'cal1'")
    conn.execute("INSERT INTO sync_configs (id, shot_id, created_by) VALUES ('sync1', 'cap1', 'test')")
    conn.execute(
        "INSERT INTO capture_persons (id, capture_id, name, default_skeleton_id, created_at)"
        " VALUES ('person1', 'cap1', 'Alice', 'flat', '2026-01-01')")
    conn.execute(
        "INSERT INTO detection_runs (id, shot_id, sync_config_id, trial_id, time_start_s, time_end_s,"
        " detector_model, pose_model, created_at, status)"
        " VALUES ('dr1', 'cap1', 'sync1', ?, 0, 1, 'yolo', 'rtmpose', '2026-01-01', 'complete')",
        (trial_id,))
    conn.execute(
        "INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s,"
        " time_end_s, detection_run_id) VALUES ('seq1', 'cap1', 'sync1', 0, 1, 'dr1')")
    conn.execute(
        "INSERT INTO sequence_persons (sequence_id, person_id, person_name, capture_person_id)"
        " VALUES ('seq1', 0, 'Alice', 'person1')")
    conn.commit()
    return "seq1"


def _db_path(conn: sqlite3.Connection) -> str:
    return str(conn.execute("PRAGMA database_list").fetchone()[2])


def _config_content(conn: sqlite3.Connection, config_id: str) -> tuple[dict, list[dict]]:
    """Everything of a config the tracker reads: its row without identity, and its stages."""
    row = dict(conn.execute("SELECT * FROM tracker_configs WHERE id = ?", (config_id,)).fetchone())
    for column in ("id", "name", "created_at"):
        del row[column]
    stages = [dict(r) for r in conn.execute(
        "SELECT * FROM tracker_config_stages WHERE tracker_config_id = ? ORDER BY group_name",
        (config_id,))]
    for stage in stages:
        del stage["tracker_config_id"]
    return row, stages


def _select_skeleton(widget, skeleton_id: str) -> None:
    combo = widget._people_table.cellWidget(0, 2)
    combo.setCurrentIndex(combo.findData(skeleton_id))


def test_widget_initial_values_are_the_factory_values(qapp) -> None:
    from app.pose.run_tracker import TrackerConfigWidget
    from posetrak.db.manage_config import BASELINE_CONFIG_VALUES

    values = TrackerConfigWidget().collect_overrides()
    # The joint lists are fixed by the widget, not fields of it.
    shown = [c for c in BASELINE_CONFIG_VALUES if c in values and not c.endswith("_names")]
    assert len(shown) > 15
    for column in shown:
        assert values[column] == BASELINE_CONFIG_VALUES[column], column


def test_sequence_default_follows_trial_then_capture_then_factory(session_db) -> None:
    from posetrak.db.manage_config import (
        HIERARCHICAL_CONFIG_ID, edit_config, resolve_sequence_default_tracker_config,
    )

    seq = _make_person_sequence(session_db)

    def resolve(skeleton: str) -> str:
        return resolve_sequence_default_tracker_config(session_db, seq, [skeleton])

    assert resolve("flat") == BASELINE_CONFIG_ID
    assert resolve("hands") == HIERARCHICAL_CONFIG_ID
    capture_cfg = edit_config(session_db, BASELINE_CONFIG_ID)
    set_default_tracker_config(session_db, capture_cfg, capture_id="cap1")
    assert resolve("hands") == capture_cfg
    trial_cfg = edit_config(session_db, BASELINE_CONFIG_ID)
    set_default_tracker_config(session_db, trial_cfg, trial_id="trial1")
    assert resolve("hands") == trial_cfg


def test_sequence_without_a_trial_uses_the_capture_default(session_db) -> None:
    from posetrak.db.manage_config import (
        edit_config, resolve_sequence_default_tracker_config, seed_baseline_tracker_config,
    )

    seq = _make_person_sequence(session_db, trial_id=None)
    seed_baseline_tracker_config(session_db)
    capture_cfg = edit_config(session_db, BASELINE_CONFIG_ID)
    set_default_tracker_config(session_db, capture_cfg, capture_id="cap1")
    assert resolve_sequence_default_tracker_config(session_db, seq, ["flat"]) == capture_cfg


@pytest.mark.parametrize("skeleton, trial_default", [("flat", False), ("hands", False), ("hands", True)])
def test_cli_run_without_config_equals_the_dialogs_run(
    qapp, session_db, tmp_path: Path, monkeypatch, skeleton, trial_default
) -> None:
    from unittest.mock import MagicMock

    from click.testing import CliRunner

    import app.pose.run_tracker as ui
    import posetrak.cli.track as cli
    from posetrak.cli.main import main
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config
    from posetrak.tracker.runner import TrackerResult

    seq = _make_person_sequence(session_db)
    if trial_default:
        # Values the tabs cannot show exactly: more decimals, other joints, NULL.
        seed_baseline_tracker_config(session_db)
        cfg = edit_config(session_db, BASELINE_CONFIG_ID, measurement_noise_std=28.1783333,
                          pose_reg_joint_names=["neck1", "neck2"], nis_feedback_scopes=[])
        session_db.execute("UPDATE tracker_configs SET outlier_threshold = NULL WHERE id = ?", (cfg,))
        session_db.execute(
            "INSERT INTO tracker_config_stages (tracker_config_id, group_name, init_joint_std)"
            " VALUES (?, 'HandL', 0.123456789)", (cfg,))
        session_db.commit()
        set_default_tracker_config(session_db, cfg, trial_id="trial1")

    binary = tmp_path / "posetrak-tracker"
    binary.touch()
    path = _db_path(session_db)
    used: dict[str, str] = {}

    def thread(**kwargs):
        used["ui"] = kwargs["config_id"]
        return MagicMock()

    monkeypatch.setattr(ui, "_TrackerThread", thread)
    dialog = ui.RunTrackerDialog(session_db, path, seq)
    widget = dialog._widget
    _select_skeleton(widget, skeleton)
    widget._binary_edit.setText(str(binary))
    widget._out_dir_edit.setText(str(tmp_path / "ui"))
    widget._start_tracking()
    widget._thread = None  # nothing to cancel on close

    def run_tracker(*args, **kwargs):
        used["cli"] = args[3]
        return TrackerResult(0, "run")

    monkeypatch.setattr(cli, "run_tracker", run_tracker)
    result = CliRunner().invoke(
        main, ["--session", path, "track", "run", "--sequence", seq, "--skeleton", skeleton,
               "--binary", str(binary), "--output-dir", str(tmp_path / "cli")], catch_exceptions=False)
    assert result.exit_code == 0, result.output

    assert _config_content(session_db, used["ui"]) == _config_content(session_db, used["cli"])
    assert bool(_config_content(session_db, used["cli"])[1]) == (skeleton == "hands")


def test_skeleton_change_loads_the_other_default_and_keeps_edits(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget
    from posetrak.db.manage_config import HIERARCHICAL_CONFIG_ID

    _make_person_sequence(session_db)
    w = RunTrackerWidget()
    w.set_session(session_db, _db_path(session_db))
    config = w._config_widget
    assert config.loaded_config_id == BASELINE_CONFIG_ID

    _select_skeleton(w, "hands")
    assert config.loaded_config_id == HIERARCHICAL_CONFIG_ID
    assert config._default_note.text() == ""
    assert config._hierarchical_enabled.isChecked()

    config._proc_noise_std.setValue(0.77)
    config._stage_table.cellWidget(0, 2).setText("0.25")
    _select_skeleton(w, "flat")
    assert config.loaded_config_id == BASELINE_CONFIG_ID
    assert config._proc_noise_std.value() == pytest.approx(0.77)
    assert "process_noise_std" in config._default_note.text()
    assert config.collect_overrides()["process_noise_std"] == pytest.approx(0.77)

    _select_skeleton(w, "hands")
    assert config._proc_noise_std.value() == pytest.approx(0.77)
    assert config._stage_table.cellWidget(0, 2).text() == "0.25"
    assert set(config.collect_overrides()) == {"process_noise_std"}


def test_skeleton_change_keeps_a_configuration_the_user_loaded(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget
    from posetrak.db.manage_config import edit_config

    _make_person_sequence(session_db)
    w = RunTrackerWidget()
    w.set_session(session_db, _db_path(session_db))
    chosen = edit_config(session_db, BASELINE_CONFIG_ID, is_named=True, name="chosen")
    row = session_db.execute("SELECT * FROM tracker_configs WHERE id = ?", (chosen,)).fetchone()
    w._config_widget.load_config_row(chosen, "chosen", row)

    _select_skeleton(w, "hands")
    assert w._config_widget.loaded_config_id == chosen
    assert "kept the configuration you chose" in w._config_widget._default_note.text()


def test_switching_hierarchical_off_tracks_the_whole_skeleton(qapp, session_db) -> None:
    from app.pose.run_tracker import RunTrackerWidget

    _make_person_sequence(session_db)
    w = RunTrackerWidget()
    w.set_session(session_db, _db_path(session_db))
    _select_skeleton(w, "hands")
    w._config_widget._hierarchical_enabled.setChecked(False)
    assert w._config_widget.collect_overrides() == {"active_joint_groups": []}

    # The choice outlives a default that has no stages to switch off.
    _select_skeleton(w, "flat")
    assert w._config_widget.collect_overrides() == {}
    _select_skeleton(w, "hands")
    assert w._config_widget.collect_overrides() == {"active_joint_groups": []}


@pytest.mark.parametrize("trial_default", [False, True])
def test_object_dialog_loads_the_resolved_default(qapp, session_db, trial_default) -> None:
    from app.pose.run_tracker import ObjectRunTrackerDialog
    from posetrak.db.manage_config import edit_config, seed_baseline_tracker_config

    seq = _make_person_sequence(session_db)
    expected = BASELINE_CONFIG_ID
    if trial_default:
        seed_baseline_tracker_config(session_db)
        expected = edit_config(session_db, BASELINE_CONFIG_ID, measurement_noise_std=12.0)
        set_default_tracker_config(session_db, expected, trial_id="trial1")

    dlg = ObjectRunTrackerDialog(session_db, _db_path(session_db), seq)

    assert dlg._config_widget.loaded_config_id == expected
    assert dlg._config_widget._calib_noise.value() == (12.0 if trial_default else 25.0)
    assert dlg._config_widget.collect_overrides() == {}
