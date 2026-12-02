# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Precedence of resolve_id_prefix(): exact id, exact name, id prefix."""
import sqlite3

import pytest

from posetrak.db.db import resolve_id_prefix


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
