# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for `posetrak config refresh-baseline`."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.manage_config import BASELINE_CONFIG_ID, seed_baseline_tracker_config


def _seed_and_null_out_baseline(db_path: Path) -> None:
    """Put a session/registry into the state a pre-fix install would be in:
    a baseline row present (as if copied down at session-creation time),
    but with stale/NULL tuning values -- create_session() itself doesn't
    seed one, unlike create_registry(), so tests must put one there first."""
    conn = sqlite3.connect(db_path)
    seed_baseline_tracker_config(conn)
    conn.execute(
        "UPDATE tracker_configs SET process_noise_std = NULL, tracker_fps = NULL "
        "WHERE id = ?",
        (BASELINE_CONFIG_ID,),
    )
    conn.commit()
    conn.close()


def _baseline_values(db_path: Path) -> tuple:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT process_noise_std, tracker_fps FROM tracker_configs WHERE id = ?",
        (BASELINE_CONFIG_ID,),
    ).fetchone()
    conn.close()
    return row


class TestConfigRefreshBaseline:
    def test_refreshes_session_baseline(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        _seed_and_null_out_baseline(session_db_path)
        assert _baseline_values(session_db_path) == (None, None)

        result = cli_runner.invoke(main, [
            "--session", str(session_db_path),
            "config", "refresh-baseline",
        ])
        assert result.exit_code == 0, result.output
        assert "baseline config refreshed" in result.output
        assert _baseline_values(session_db_path) == pytest.approx((0.3, 120.0))
        # session_db_path is a bare create_session() -- no skeletons seeded.
        assert "2 default skeleton(s) added" in result.output

    def test_refreshes_registry_baseline(
        self, cli_runner: CliRunner, registry_db_path: Path
    ) -> None:
        _seed_and_null_out_baseline(registry_db_path)

        result = cli_runner.invoke(main, [
            "--registry", str(registry_db_path),
            "config", "refresh-baseline", "--global",
        ])
        assert result.exit_code == 0, result.output
        assert "baseline config refreshed" in result.output
        assert _baseline_values(registry_db_path) == pytest.approx((0.3, 120.0))

    def test_reports_missing_row_without_error(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        conn = sqlite3.connect(session_db_path)
        conn.execute("DELETE FROM tracker_configs WHERE id = ?", (BASELINE_CONFIG_ID,))
        conn.commit()
        conn.close()

        result = cli_runner.invoke(main, [
            "--session", str(session_db_path),
            "config", "refresh-baseline",
        ])
        assert result.exit_code == 0, result.output
        assert "no baseline config row found" in result.output

    def test_requires_session_or_global(self, cli_runner: CliRunner) -> None:
        result = cli_runner.invoke(main, ["config", "refresh-baseline"])
        assert result.exit_code != 0
        assert "--session" in result.output


class TestConfigRefreshBaselineSkeletons:
    def test_adds_missing_default_skeletons(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        conn = sqlite3.connect(session_db_path)
        assert conn.execute("SELECT COUNT(*) FROM skeletons").fetchone()[0] == 0
        conn.close()

        result = cli_runner.invoke(main, [
            "--session", str(session_db_path),
            "config", "refresh-baseline",
        ])
        assert result.exit_code == 0, result.output
        assert "2 default skeleton(s) added" in result.output

        conn = sqlite3.connect(session_db_path)
        assert conn.execute("SELECT COUNT(*) FROM skeletons").fetchone()[0] == 2
        conn.close()

    def test_reports_up_to_date_when_already_seeded(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        from posetrak.db.manage_skeleton import seed_default_skeletons

        conn = sqlite3.connect(session_db_path)
        seed_default_skeletons(conn)
        conn.close()

        result = cli_runner.invoke(main, [
            "--session", str(session_db_path),
            "config", "refresh-baseline",
        ])
        assert result.exit_code == 0, result.output
        assert "skeletons already up to date" in result.output

    def test_does_not_touch_an_older_default_skeleton_already_present(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        """Skeletons are content-addressed (SHA-256 id): an older bundled
        default (a different hash, from before the YAML was last changed)
        must be left alone rather than replaced or deleted, since a
        capture_persons row could already point at its exact ID."""
        conn = sqlite3.connect(session_db_path)
        old_id = "a" * 64
        conn.execute(
            "INSERT INTO skeletons (id, name, source, yaml_content, created_at) "
            "VALUES (?, 'Default male', 'bundled-default', 'stale: true', '2020-01-01')",
            (old_id,),
        )
        conn.commit()
        conn.close()

        result = cli_runner.invoke(main, [
            "--session", str(session_db_path),
            "config", "refresh-baseline",
        ])
        assert result.exit_code == 0, result.output
        assert "2 default skeleton(s) added" in result.output

        conn = sqlite3.connect(session_db_path)
        # The old row is still there, untouched, alongside the 2 new ones.
        assert conn.execute(
            "SELECT yaml_content FROM skeletons WHERE id = ?", (old_id,)
        ).fetchone()[0] == "stale: true"
        assert conn.execute("SELECT COUNT(*) FROM skeletons").fetchone()[0] == 3
        conn.close()


def test_edit_sets_and_show_prints_smoother_limits(cli_runner: CliRunner, session_db_path: Path) -> None:
    conn = sqlite3.connect(session_db_path)
    seed_baseline_tracker_config(conn)
    conn.close()
    session = ["--session", str(session_db_path)]

    def show(config_id: str) -> str:
        result = cli_runner.invoke(main, [*session, "config", "show", config_id])
        assert result.exit_code == 0, result.output
        return next(line for line in result.output.splitlines() if "smoother_limits" in line).split()[-1]

    assert show(BASELINE_CONFIG_ID) == "project"
    result = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID,
                                      "--smoother-limits", "off", "--name", "no-limits"])
    assert result.exit_code == 0, result.output
    assert show("no-limits") == "off"
    bad = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID,
                                   "--smoother-limits", "soft"])
    assert bad.exit_code != 0


def test_edit_sets_and_show_prints_explain(cli_runner: CliRunner, session_db_path: Path) -> None:
    conn = sqlite3.connect(session_db_path)
    seed_baseline_tracker_config(conn)
    conn.close()
    session = ["--session", str(session_db_path)]

    def show(config_id: str) -> str:
        result = cli_runner.invoke(main, [*session, "config", "show", config_id])
        assert result.exit_code == 0, result.output
        return next(line for line in result.output.splitlines() if line.startswith("explain")).split()[-1]

    assert show(BASELINE_CONFIG_ID) == "none"
    result = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID,
                                      "--explain", "all", "--name", "explained"])
    assert result.exit_code == 0, result.output
    assert show("explained") == "dots"   # all is stored as the topics it stands for
    bad = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID, "--explain", "hands"])
    assert bad.exit_code != 0
    assert "known topics: all, dots" in bad.output


def test_edit_sets_and_show_prints_the_hand_wrist_minimum(cli_runner: CliRunner, session_db_path: Path) -> None:
    conn = sqlite3.connect(session_db_path)
    seed_baseline_tracker_config(conn)
    conn.close()
    session = ["--session", str(session_db_path)]

    def show(config_id: str) -> str:
        result = cli_runner.invoke(main, [*session, "config", "show", config_id])
        assert result.exit_code == 0, result.output
        return next(line for line in result.output.splitlines() if "hand_wrist_min_confidence" in line).split()[-1]

    assert show(BASELINE_CONFIG_ID) == "off"
    result = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID,
                                      "--hand-wrist-min-confidence", "3.5", "--name", "wrist-35"])
    assert result.exit_code == 0, result.output
    assert show(result.output.split()[-1]) == "3.5"
    assert show("wrist-35") == "3.5"
    again = cli_runner.invoke(main, [*session, "config", "edit", "--id", BASELINE_CONFIG_ID, "--name", "wrist-35"])
    assert again.exit_code != 0 and "exists already" in again.output


def test_show_prints_where_a_keypoint_noise_table_was_fitted(cli_runner: CliRunner, session_db_path: Path) -> None:
    from posetrak.db.manage_config import edit_config

    conn = sqlite3.connect(session_db_path)
    conn.row_factory = sqlite3.Row
    seed_baseline_tracker_config(conn)
    table = {"classes": {"soma77": {"confidence_edges": [], "sigma_scale_px": [4.0], "sigma_const_px": [2.0]}},
             "keypoints": {"soma77:Chest": {"class": "soma77", "factor": 1.2}},
             "fitted_from": {"reference_run": "0123456789abcdef", "trial": {"id": "t", "name": "calib"},
                             "time_range_s": [10.0, 70.5]}}
    fitted = edit_config(conn, BASELINE_CONFIG_ID, keypoint_noise_model=table)
    conn.close()
    session = ["--session", str(session_db_path)]

    def show(config_id: str) -> str:
        result = cli_runner.invoke(main, [*session, "config", "show", config_id])
        assert result.exit_code == 0, result.output
        return next(line for line in result.output.splitlines() if line.startswith("keypoint_noise_model"))

    assert "off" in show(BASELINE_CONFIG_ID)
    assert show(fitted).endswith("1 classes, 1 keypoints, fitted on run 01234567 (calib 10-70.5 s)")
