# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Session export and import of video indexes, and their reuse on moved files."""

import os
import shutil
import sqlite3

from click.testing import CliRunner
import pytest

from posetrak.analysis import video_index as service
from posetrak.analysis.decoder_configuration import DecoderConfiguration
from posetrak.analysis.native_source import NativeSource
from posetrak.cli.main import main
from posetrak.db import video_indexes as storage
from posetrak.db.db import create_session
from posetrak.db.transfer_plan import TransferError
from posetrak.db.trial_export import AnchorSpec, ExportScope, export_trials, import_trials

from ..analysis.test_video_index import forbid_decoding, write_video
from .transfer_fixture import make_fixture


def cli(session, *args):
    result = CliRunner().invoke(main, ["--session", str(session), *map(str, args)])
    return result.exit_code, result.output


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def rows(path):
    """Every index row of a session."""
    conn = connect(path)
    try:
        return {t: sorted(tuple(r) for r in conn.execute(f"SELECT * FROM {t}"))
                for t in storage.TABLES}
    finally:
        conn.close()


def run(path, sql, values=()):
    conn = sqlite3.connect(path)
    conn.execute(sql, values)
    conn.commit()
    conn.close()


def add_video(conn, video_id, path):
    """A legacy (not policy timed) capture video with its owners."""
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT OR IGNORE INTO mocap_sessions (id,recorded_at) VALUES ('s','now')")
    conn.execute("INSERT OR IGNORE INTO captures (id,session_id,capture_number) VALUES ('c','s',1)")
    conn.execute(
        "INSERT INTO capture_videos (id,shot_id,camera_instance_id,file_path,"
        "first_video_frame,last_video_frame,actual_fps) VALUES (?,'c','camera',?,0,39,30)",
        (video_id, str(path)))
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    """A source computer: a session with one indexed video."""
    root = tmp_path_factory.mktemp("source")
    (root / "media").mkdir()
    video = write_video(root / "media" / "cam.mp4")
    conn = create_session(root / "session.db")
    add_video(conn, "video0", video)
    built = service.build_index(video)
    storage.store_index(conn, "video0", built.index, built.file)
    conn.close()
    return root


@pytest.fixture
def source(indexed, tmp_path):
    """A private copy of the source session; its video stays where it was indexed."""
    path = tmp_path / "source.db"
    shutil.copyfile(indexed / "session.db", path)
    return path


@pytest.mark.parametrize("scope", list(ExportScope))
def test_every_scope_carries_the_index(source, tmp_path, scope):
    destination = create_session(tmp_path / "out.db")
    src = connect(source)
    dry = export_trials(src, None, AnchorSpec(capture_ids=["c"]), scope=scope, dry_run=True)
    result = export_trials(src, destination, AnchorSpec(capture_ids=["c"]), scope=scope)
    destination.close()
    src.close()
    assert result.success
    counts = {t.table: t.rows_copied for t in result.tables if t.table in storage.TABLES}
    assert counts == {t.table: t.rows_copied for t in dry.tables if t.table in storage.TABLES}
    assert counts["video_index_frames"] == 40
    exported, original = rows(tmp_path / "out.db"), rows(source)
    # The asset id is the destination's own; everything else is the source's.
    for table in ("video_index_frames", "video_source_assets"):
        assert [r[1:] for r in exported[table]] == [r[1:] for r in original[table]]
    assert exported["capture_video_indexes"][0][:2] == original["capture_video_indexes"][0][:2]


def test_export_move_import_and_reuse(indexed, source, tmp_path, monkeypatch):
    bundle = tmp_path / "bundle.db"
    assert cli(source, "export", bundle, "--capture", "c")[0] == 0
    moved = tmp_path / "desktop"
    shutil.copytree(indexed / "media", moved)  # keeps size and time, not the identity
    session = tmp_path / "desktop.db"
    create_session(session).close()
    code, output = cli(session, "import", bundle)
    assert code == 0, output
    first = rows(session)
    assert cli(session, "import", bundle)[0] == 0 and rows(session) == first

    assert cli(session, "video", "relocate", "--from", indexed / "media", "--to", moved)[0] == 0
    conn = connect(session)
    assert service.verified_index(conn, "video0").status == service.IndexStatus.STALE
    forbid_decoding(monkeypatch)
    code, output = cli(session, "video", "index", "c", "--reuse")
    assert code == 0 and "stored index accepted" in output, output
    found = service.verified_index(conn, "video0", evidence=True)
    assert found.status == service.IndexStatus.VERIFIED
    scanned = NativeSource(moved / "cam.mp4", "video0",
                           decoder_config=DecoderConfiguration.for_machine(),
                           index_provider=service.SessionIndexProvider(conn)).scan()
    assert scanned.ledger.id == found.stored.index.ledger_id
    conn.close()

    accepted = rows(session)
    code, output = cli(session, "video", "index", "c", "--reuse")
    assert code == 0 and "already verified" in output and rows(session) == accepted
    # The accepted location survives a later import of the same bundle.
    code, output = cli(session, "import", bundle)
    assert code == 0 and rows(session) == accepted, output


def _other_content(session, video):
    data = bytearray(video.read_bytes())
    data[-1] ^= 1
    video.write_bytes(data)


@pytest.mark.parametrize("damage, reason", [
    (_other_content, "content differs"),
    (lambda session, video: video.unlink(), "missing_file"),
    (lambda session, video: run(session, "UPDATE video_index_frames SET pts=pts+1 WHERE ordinal=39"),
     "digest"),
    (lambda session, video: run(session, "UPDATE video_stream_indexes SET format_version=2"),
     "digest"),
    (lambda session, video: run(session, "UPDATE capture_videos SET sha256=?", ("0" * 64,)),
     "recorded SHA-256"),
    (lambda session, video: run(session, "DELETE FROM capture_video_indexes"), "No index"),
])
def test_reuse_refuses_and_writes_nothing(indexed, source, tmp_path, damage, reason):
    video = tmp_path / "moved.mp4"
    shutil.copy(indexed / "media" / "cam.mp4", video)
    run(source, "UPDATE capture_videos SET file_path=?", (str(video),))
    damage(source, video)
    before = rows(source)
    code, output = cli(source, "video", "index", "video0", "--reuse")
    assert code == 1 and "video0" in output and "refused" in output and reason in output, output
    assert "without --reuse" in output and rows(source) == before


def test_reuse_refuses_another_decoder_and_a_change_while_hashing(
        indexed, source, tmp_path, monkeypatch):
    video = tmp_path / "moved.mp4"
    shutil.copyfile(indexed / "media" / "cam.mp4", video)
    run(source, "UPDATE capture_videos SET file_path=?", (str(video),))
    conn = connect(source)
    before = rows(source)
    hashed = service.source_hash

    def touching(path, cancelled=lambda: False):
        digest = hashed(path, cancelled)
        os.utime(path, ns=(1, 1))
        return digest

    for name, value, reason in (("PRODUCER", "other", service.Refusal.UNUSABLE_INDEX),
                                ("source_hash", touching, service.Refusal.SOURCE_CHANGED)):
        with monkeypatch.context() as patch:
            patch.setattr(service, name, value)
            with pytest.raises(service.VideoIndexRefused) as caught:
                service.reuse_index(conn, "video0")
        assert caught.value.reason == reason and rows(source) == before
    assert cli(source, "video", "index", "video0", "--reuse", "--check")[0] == 2
    conn.close()


def test_destination_with_its_own_index(source, tmp_path):
    """The same content indexed separately is one asset; a different index is kept."""
    destination = tmp_path / "destination.db"
    shutil.copyfile(source, destination)
    for table in reversed(storage.TABLES):
        run(destination, f"DELETE FROM {table}")
    conn = connect(destination)
    stored = storage.load_index(connect(source), "video0")
    storage.store_index(conn, "video0", stored.index, stored.location)
    own = rows(destination)
    src = connect(source)
    assert import_trials(src, conn).success and rows(destination) == own
    run(source, "DELETE FROM capture_video_indexes")
    other = storage.StreamIndex(**{
        **{name: getattr(stored.index, name) for name in stored.index.__slots__},
        "codec": "another"})
    writer = connect(source)
    storage.store_index(writer, "video0", other, stored.location)
    writer.close()
    notes = []
    assert import_trials(src, conn, on_progress=notes.append).success
    assert rows(destination) == own
    assert any("different index, which is kept" in note for note in notes)
    src.close()
    conn.close()


@pytest.mark.parametrize("state", ["no_tables", "no_rows"])
def test_source_without_an_index(source, tmp_path, state):
    for table in storage.TABLES:
        run(source, f"DROP TABLE {table}" if state == "no_tables" else f"DELETE FROM {table}")
    destination = create_session(tmp_path / "destination.db")
    src = connect(source)
    result = import_trials(src, destination)
    assert result.success and not {t.table for t in result.tables} & set(storage.TABLES)
    assert destination.execute("SELECT count(*) FROM capture_videos").fetchone()[0] == 1
    src.close()
    destination.close()


@pytest.mark.parametrize("fault", ["source", "destination", "interrupted"])
def test_no_index_is_half_copied(source, tmp_path, fault):
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    if fault == "source":
        run(source, "UPDATE video_index_frames SET pts=pts+1 WHERE ordinal=39")
    elif fault == "interrupted":
        run(destination, "CREATE TRIGGER stop BEFORE INSERT ON capture_video_indexes "
                         "BEGIN SELECT RAISE(ABORT,'stopped'); END")
    else:
        # The destination holds the same index id with a damaged frame.
        shutil.copyfile(source, destination)
        run(destination, "DELETE FROM capture_video_indexes")
        run(destination, "UPDATE video_index_frames SET pts=pts+1 WHERE ordinal=39")
    before = rows(destination)
    src, dst = connect(source), connect(destination)
    everything = tuple(dst.iterdump())
    expected = {"source": "damaged", "interrupted": "stopped", "destination": "cannot be used"}
    with pytest.raises(TransferError, match=expected[fault]):
        import_trials(src, dst)
    assert tuple(dst.iterdump()) == everything
    src.close()
    dst.close()
    assert rows(destination) == before


def indexed_policy_source(tmp_path):
    """A policy timed source session with an index on its first video."""
    fixture = make_fixture(tmp_path / "policy.db")
    video = write_video(tmp_path / "cam.mp4")
    conn = connect(fixture.path)
    video_id, recorded = conn.execute(
        "SELECT id,sha256 FROM capture_videos ORDER BY id LIMIT 1").fetchone()
    built = service.build_index(video)
    # The fixture's videos name no files; bind the index without changing their rows.
    path = conn.execute("SELECT file_path FROM capture_videos WHERE id=?", (video_id,)).fetchone()[0]
    index = built.index
    if recorded is not None:
        index = storage.StreamIndex(**{
            **{name: getattr(index, name) for name in index.__slots__}, "sha256": recorded})
    storage.store_index(conn, video_id, index,
                        storage.FileState(path, None, built.file.byte_size, built.file.mtime_ns))
    conn.close()
    return fixture.path


def test_policy_transfer_carries_the_index_atomically(tmp_path):
    source = indexed_policy_source(tmp_path)
    destination = tmp_path / "destination.db"
    create_session(destination).close()
    anchor = AnchorSpec(trial_ids=["trial"])
    src, dst = connect(source), connect(destination)
    run(destination, "CREATE TRIGGER stop BEFORE INSERT ON capture_video_indexes "
                     "BEGIN SELECT RAISE(ABORT,'stopped'); END")
    before = tuple(dst.iterdump())
    with pytest.raises(TransferError, match="stopped"):
        import_trials(src, dst, anchor=anchor)
    assert tuple(dst.iterdump()) == before
    run(destination, "DROP TRIGGER stop")
    first = import_trials(src, dst, anchor=anchor)
    counts = {t.table: t.rows_copied for t in first.tables if t.table in storage.TABLES}
    assert counts["capture_video_indexes"] == 1 and counts["video_index_frames"] == 40
    copied = rows(destination)
    assert import_trials(src, dst, anchor=anchor).success and rows(destination) == copied
    # A policy import never overwrites a video row, so it refuses a relocated one.
    original = dst.execute("SELECT id,file_path FROM capture_videos ORDER BY id").fetchone()
    run(destination, "UPDATE capture_videos SET file_path='moved' WHERE id=?", (original[0],))
    before = tuple(dst.iterdump())
    with pytest.raises(TransferError, match="capture_videos"):
        import_trials(src, dst, anchor=anchor)
    assert tuple(dst.iterdump()) == before

    for scope in ExportScope:
        out = create_session(tmp_path / f"{scope.value}.db")
        export_trials(src, out, anchor, scope=scope)
        assert out.execute("SELECT count(*) FROM capture_video_indexes").fetchone()[0] == 1
        out.close()

    skipped = create_session(tmp_path / "skipped.db")
    import_trials(src, skipped, anchor=anchor, skip_tables={"video_index_frames"})
    assert skipped.execute("SELECT count(*) FROM video_source_assets").fetchone()[0] == 0
    skipped.close()

    run(source, "UPDATE video_index_frames SET pts=pts+1 WHERE ordinal=39")
    other = create_session(tmp_path / "other.db")
    before = tuple(other.iterdump())
    with pytest.raises(TransferError, match="damaged"):
        import_trials(src, other, anchor=anchor)
    assert tuple(other.iterdump()) == before
    other.close()
    src.close()
    dst.close()
