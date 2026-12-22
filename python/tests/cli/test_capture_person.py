# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ``capture person`` CLI commands."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from click.testing import CliRunner

from posetrak.cli.main import main


def test_add_a_person_to_an_existing_capture(seeded_session_db_path: Path, capture_id: str) -> None:
    def add(*args: str):
        return CliRunner().invoke(main, ["--session", str(seeded_session_db_path), "capture", "person", "add", *args])

    with closing(sqlite3.connect(seeded_session_db_path)) as conn, conn:
        conn.execute("INSERT INTO skeletons (id, name, yaml_content, created_at) VALUES ('skel-1', 'Tall', '', '')")
    result = add("--capture", capture_id[:8], "--name", " Ann ", "--skeleton", "Tall", "--notes", "left-handed")
    assert result.exit_code == 0, result.output
    with closing(sqlite3.connect(seeded_session_db_path)) as conn:
        [row] = conn.execute("SELECT id, capture_id, name, default_skeleton_id, notes FROM capture_persons "
                             "WHERE name = 'Ann'").fetchall()
        labels = conn.execute("SELECT COUNT(*) FROM capture_subjects WHERE id = ?", (row[0],)).fetchone()
    assert row[1:] == (capture_id, "Ann", "skel-1", "left-handed") and row[0] in result.output
    assert labels == (1,)
    again = add("--capture", capture_id, "--name", "Ann")
    assert again.exit_code == 1 and "already has a person or object named 'Ann'" in again.output
    assert add("--capture", capture_id, "--name", " ").exit_code == 2
    assert add("--capture", capture_id, "--name", "Bo", "--skeleton", "nope").exit_code == 1
