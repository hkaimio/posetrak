# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""A database is copied beside itself before it is upgraded."""
import sqlite3

import pytest

from posetrak.db import db


def _older_registry(path):
    """A registry one version behind, whose last row so far is only in the write-ahead log."""
    conn = db.create_registry(path)
    conn.execute(f"PRAGMA user_version = {db.REGISTRY_SCHEMA_VERSION - 1}")
    conn.execute("INSERT INTO settings (key, value) VALUES ('marker', 'kept')")
    conn.commit()
    return conn


def _older_session(path):
    conn = db.create_session(path)
    conn.executescript(
        "DROP TABLE capture_video_indexes; DROP TABLE video_index_frames;"
        "DROP TABLE video_stream_indexes; DROP TABLE video_source_locations;"
        "DROP TABLE video_source_assets;"
    )
    conn.execute("PRAGMA user_version = 82")
    conn.commit()
    return conn


def _version_and_marker(path):
    conn = sqlite3.connect(path)
    try:
        return (conn.execute("PRAGMA user_version").fetchone()[0],
                conn.execute("SELECT value FROM settings WHERE key = 'marker'").fetchall())
    finally:
        conn.close()


@pytest.mark.parametrize("make, opener, old, new", [
    (_older_registry, db.open_registry, db.REGISTRY_SCHEMA_VERSION - 1, db.REGISTRY_SCHEMA_VERSION),
    (_older_session, db.open_session, 82, db.SESSION_SCHEMA_VERSION),
])
def test_copy_is_made_once_before_the_upgrade(tmp_path, caplog, make, opener, old, new):
    path = tmp_path / "data.db"
    writer = make(path)  # stays open, so nothing is checkpointed into the file
    seen = []

    opened = opener(path, on_backup=seen.append)
    assert opened.execute("PRAGMA user_version").fetchone()[0] == new
    opened.close()
    writer.close()

    backup = tmp_path / f"data.v{old}-backup.db"
    assert seen == [backup]
    assert str(backup) in caplog.text
    conn = sqlite3.connect(backup)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == old
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    conn.close()

    caplog.clear()
    opener(path, on_backup=seen.append).close()
    assert seen == [backup] and caplog.text == ""
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data.db", backup.name]


def test_copy_holds_rows_still_in_the_write_ahead_log(tmp_path):
    path = tmp_path / "registry.db"
    writer = _older_registry(path)
    db.open_registry(path).close()
    writer.close()
    old = db.REGISTRY_SCHEMA_VERSION - 1
    assert _version_and_marker(tmp_path / f"registry.v{old}-backup.db") == (old, [("kept",)])


def test_existing_copies_are_not_overwritten(tmp_path):
    path = tmp_path / "registry.db"
    _older_registry(path).close()
    old = db.REGISTRY_SCHEMA_VERSION - 1
    (tmp_path / f"registry.v{old}-backup.db").write_bytes(b"first")
    (tmp_path / f"registry.v{old}-backup-2.db").write_bytes(b"second")
    seen = []

    db.open_registry(path, on_backup=seen.append).close()

    assert seen == [tmp_path / f"registry.v{old}-backup-3.db"]
    assert (tmp_path / f"registry.v{old}-backup.db").read_bytes() == b"first"
    assert (tmp_path / f"registry.v{old}-backup-2.db").read_bytes() == b"second"


@pytest.mark.parametrize("failing", ["tempfile.mkstemp", "os.replace"])
def test_a_failed_copy_stops_the_upgrade(tmp_path, monkeypatch, failing):
    path = tmp_path / "registry.db"
    _older_registry(path).close()

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(f"posetrak.db.db.{failing}", full)
    seen = []
    with pytest.raises(ValueError, match="was not upgraded.*No space left"):
        db.open_registry(path, on_backup=seen.append)

    assert seen == []
    assert _version_and_marker(path)[0] == db.REGISTRY_SCHEMA_VERSION - 1
    assert [p.name for p in tmp_path.iterdir()] == ["registry.db"]


def test_a_newer_database_is_refused_without_a_copy(tmp_path):
    path = tmp_path / "registry.db"
    conn = db.create_registry(path)
    conn.execute(f"PRAGMA user_version = {db.REGISTRY_SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()

    with pytest.raises(ValueError, match="schema version mismatch"):
        db.open_registry(path)

    assert list(tmp_path.glob("*backup*")) == []
