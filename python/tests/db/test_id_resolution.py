# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Precedence of resolve_id_prefix(): exact id, exact name, id prefix."""
import sqlite3

import pytest

from posetrak.db.db import create_session, resolve_id_prefix


@pytest.fixture
def conn():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE tracker_configs (id TEXT PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO tracker_configs VALUES (?, ?)", [
        ("factory-defaults", "(factory defaults)"),
        ("factory-defaults-hierarchical", "(factory defaults, hierarchical)"),
        ("aaaa-1", "flat"), ("aaaa-2", "twice"), ("bbbb-1", "twice"), ("cccc-1", "aaaa"),
    ])
    return conn


@pytest.mark.parametrize("given,found", [
    ("factory-defaults", "factory-defaults"),
    ("factory-defaults-hierarchical", "factory-defaults-hierarchical"),
    ("factory-defaults-h", "factory-defaults-hierarchical"),
    ("(factory defaults)", "factory-defaults"),
    ("flat", "aaaa-1"),
    ("aaaa", "cccc-1"),  # an exact name wins over an id prefix
    ("bbbb", "bbbb-1"),
])
def test_exact_matches_win_over_the_prefix(conn, given, found):
    assert resolve_id_prefix(conn, "tracker_configs", given) == found


@pytest.mark.parametrize("given,message", [
    ("factory", "Ambiguous prefix"),
    ("twice", "Ambiguous prefix"),
    ("nothing", "No tracker_configs record"),
])
def test_ambiguous_and_unknown_are_still_refused(conn, given, message):
    with pytest.raises(ValueError, match=message):
        resolve_id_prefix(conn, "tracker_configs", given)


def test_a_table_without_names(conn):
    conn.execute("CREATE TABLE trials (id TEXT PRIMARY KEY)")
    conn.execute("INSERT INTO trials VALUES ('abc')")
    assert resolve_id_prefix(conn, "trials", "a") == "abc"


@pytest.fixture
def captures():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE captures (id TEXT PRIMARY KEY, session_id TEXT, capture_number INTEGER)")
    conn.executemany("INSERT INTO captures VALUES (?, ?, ?)", [
        ("40aa11bb-0000", "s1", 7), ("f44c78f7-0000", "s1", 40), ("12345678-0000", "s1", 41),
        ("aaaa0000-0000", "s1", 5), ("bbbb0000-0000", "s2", 5),
    ])
    return conn


@pytest.mark.parametrize("given,found", [
    ("40", "f44c78f7-0000"),  # not the capture whose id begins with 40
    ("040", "f44c78f7-0000"),
    ("7", "40aa11bb-0000"),
    ("40a", "40aa11bb-0000"),
    ("12345678", "12345678-0000"),  # as long as the prefixes the commands print
    ("f44c", "f44c78f7-0000"),
])
def test_a_pure_number_is_the_capture_number(captures, given, found):
    assert resolve_id_prefix(captures, "captures", given) == found


@pytest.mark.parametrize("given,message", [
    ("1234567", "No capture has number 1234567"),  # though an id begins with it
    ("5", "2 captures have number 5; give the id: aaaa0000-0000, bbbb0000-0000"),
])
def test_a_number_never_falls_back_to_an_id_prefix(captures, given, message):
    with pytest.raises(ValueError, match=message):
        resolve_id_prefix(captures, "captures", given)


@pytest.mark.parametrize("command", ["sync", "pose"])
def test_list_commands_filter_by_capture_number(command, tmp_path):
    from click.testing import CliRunner

    from posetrak.cli.main import main

    path = tmp_path / "session.db"
    conn = create_session(path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executemany("INSERT INTO captures (id, session_id, capture_number) VALUES (?, 's', ?)",
                     [("40aa", 7), ("f44c", 40)])
    conn.executemany("INSERT INTO sync_configs (id, shot_id) VALUES (?, ?)", [("one", "40aa"), ("two", "f44c")])
    conn.executemany("INSERT INTO pose_observation_sequences (id, shot_id, sync_config_id, time_start_s, time_end_s, "
                     "pose_model) VALUES (?, ?, ?, 0, 1, 'm')", [("one", "40aa", "one"), ("two", "f44c", "two")])
    conn.commit()
    conn.close()
    out = CliRunner().invoke(main, ["-s", str(path), command, "list", "--capture", "40"])
    assert out.exit_code == 0, out.output
    assert "two" in out.output and "one" not in out.output
