# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for session, capture, extrinsics, and sync CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import (
    create_camera_instance,
    create_camera_model,
    create_camera_mode,
    create_mocap_session,
    create_registry,
    create_session,
    open_session,
)


@pytest.fixture()
def session_db_path_new(tmp_path: Path) -> Path:
    """Return a path for a session DB that does not yet exist."""
    return tmp_path / "session_new.db"


@pytest.fixture()
def registry_with_cameras(tmp_path: Path):
    """Registry with one camera model, mode, and instance."""
    db_path = tmp_path / "registry_cameras.db"
    conn = create_registry(db_path)
    model_id = create_camera_model(conn, manufacturer="TestCo", model_name="Cam X")
    mode_id = create_camera_mode(conn, model_id, width_px=1920, height_px=1080, nominal_fps=60.0)
    instance_id = create_camera_instance(conn, model_id, label="cam1")
    conn.close()
    return db_path, model_id, mode_id, instance_id


class TestSessionEdit:
    @pytest.fixture()
    def session(self, cli_runner: CliRunner, session_db_path_new: Path):
        """(runner of ``session`` commands, session id) with a location and notes stored."""
        def run(*args):
            return cli_runner.invoke(
                main, ["--session", str(session_db_path_new), "--json", "session", *args])

        created = run("create", "--location", "gym", "--notes", "first")
        return run, created.output.split()[-1]

    def test_changes_only_what_is_given(self, session) -> None:
        run, session_id = session

        result = run("edit", session_id[:8], "--location", "hall")

        assert result.exit_code == 0, result.output
        shown = json.loads(run("show", session_id).output)
        assert (shown["location"], shown["notes"]) == ("hall", "first")

    def test_empty_text_clears(self, session) -> None:
        run, session_id = session

        assert run("edit", session_id, "--notes", "").exit_code == 0
        assert json.loads(run("show", session_id).output)["notes"] == ""

    @pytest.mark.parametrize("known, args", [(True, ()), (False, ("--location", "x"))])
    def test_refuses_nothing_to_change_and_unknown_ids(self, session, known, args) -> None:
        run, session_id = session

        result = run("edit", session_id if known else "ffffffff-none", *args)

        assert result.exit_code != 0
        assert json.loads(run("show", session_id).output)["location"] == "gym"


class TestSessionCreate:
    def test_creates_session_in_new_db(
        self,
        cli_runner: CliRunner,
        session_db_path_new: Path,
    ) -> None:
        result = cli_runner.invoke(
            main,
            [
                "--session", str(session_db_path_new),
                "session", "create",
                "--date", "2024-01-15",
                "--location", "test gym",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "session_id:" in result.output
        assert session_db_path_new.exists()

    def test_creates_session_in_new_db_seeds_bundled_defaults(
        self,
        cli_runner: CliRunner,
        session_db_path_new: Path,
    ) -> None:
        """create_session() alone doesn't seed anything (also used for
        exports/round-trips that need a genuinely empty session) -- the
        CLI command, which represents a person actually starting a new
        session, seeds bundled defaults itself so the skeleton picker and
        baseline tracker config aren't empty (2026-08-23 e2e-testing
        follow-up)."""
        import sqlite3

        result = cli_runner.invoke(
            main,
            ["--session", str(session_db_path_new), "session", "create"],
        )
        assert result.exit_code == 0, result.output

        conn = sqlite3.connect(session_db_path_new)
        assert conn.execute("SELECT COUNT(*) FROM skeletons").fetchone()[0] == 2
        assert conn.execute(
            "SELECT COUNT(*) FROM tracker_configs WHERE id = 'factory-defaults'"
        ).fetchone()[0] == 1
        conn.close()

    def test_creates_session_in_existing_db(
        self,
        cli_runner: CliRunner,
        session_db_path: Path,
    ) -> None:
        result = cli_runner.invoke(
            main,
            [
                "--session", str(session_db_path),
                "session", "create",
                "--location", "warehouse",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "session_id:" in result.output

    def test_requires_session_path(self, cli_runner: CliRunner) -> None:
        result = cli_runner.invoke(main, ["session", "create"])
        assert result.exit_code != 0


class TestSessionList:
    def test_empty(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        result = cli_runner.invoke(
            main, ["--session", str(session_db_path), "session", "list"]
        )
        assert result.exit_code == 0
        assert "(no sessions)" in result.output

    def test_lists_sessions(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        # Create a session directly via library.
        conn = open_session(session_db_path)
        create_mocap_session(conn, location="studio A")
        conn.close()

        result = cli_runner.invoke(
            main, ["--session", str(session_db_path), "session", "list"]
        )
        assert result.exit_code == 0
        assert "studio A" in result.output

    def test_json_mode(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        conn = open_session(session_db_path)
        create_mocap_session(conn, location="studio B")
        conn.close()

        result = cli_runner.invoke(
            main,
            ["--session", str(session_db_path), "--json", "session", "list"],
        )
        assert result.exit_code == 0
        obj = json.loads(result.output.strip())
        assert "id" in obj
        assert "location" in obj


class TestCaptureList:
    def test_empty(
        self, cli_runner: CliRunner, session_db_path: Path
    ) -> None:
        result = cli_runner.invoke(
            main, ["--session", str(session_db_path), "capture", "list"]
        )
        assert result.exit_code == 0
        assert "(no captures)" in result.output

    def test_requires_session_path(self, cli_runner: CliRunner) -> None:
        result = cli_runner.invoke(main, ["capture", "list"])
        assert result.exit_code != 0
