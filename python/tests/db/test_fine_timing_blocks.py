# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The table of the fine timing blocks."""

from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session


def test_an_older_session_gets_the_table_a_new_one_has(tmp_path):
    def columns(conn):
        return [tuple(r) for r in conn.execute("PRAGMA table_info(fine_timing_blocks)")]

    conn = create_session(tmp_path / "session.db")
    new = columns(conn)
    conn.execute("DROP TABLE fine_timing_blocks")
    conn.execute("PRAGMA user_version = 112")
    conn.commit()
    conn.close()
    conn = open_session(tmp_path / "session.db")
    assert columns(conn) == new != []
    assert conn.execute("PRAGMA user_version").fetchone()[0] == SESSION_SCHEMA_VERSION
    conn.close()
