# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""video.py — Commands for managing capture video file paths."""

from __future__ import annotations

import contextlib
import sqlite3
import time
from pathlib import Path

import click

from posetrak.cli._output import fail, print_table
from posetrak.db.db import open_session, resolve_id_prefix


# ---------------------------------------------------------------------------
# Group
# ---------------------------------------------------------------------------


@click.group("video")
def video_group() -> None:
    """Manage capture video file paths."""


def _open_session_required(ctx: click.Context) -> sqlite3.Connection:
    path = ctx.obj.get("session")
    if not path:
        fail("--session / POSETRAK_SESSION_DB is required.")
    try:
        return open_session(Path(path))
    except Exception as exc:
        fail(str(exc))


# ---------------------------------------------------------------------------
# video list
# ---------------------------------------------------------------------------


@video_group.command("list")
@click.option("--capture", "capture_id", default=None, metavar="ID",
              help="Filter to one capture (number, id or unique id prefix).")
@click.pass_context
def cmd_list(ctx: click.Context, capture_id: str | None) -> None:
    """List video files across all captures (or one capture).

    The 'exists' column checks whether the file is reachable from the current
    machine — useful for spotting stale paths after moving a database.

    Example:

        posetrak -s session.db video list
        posetrak -s session.db video list --capture 13af67f5
    """
    conn = _open_session_required(ctx)
    json_mode: bool = ctx.obj.get("json_mode", False)

    if capture_id is not None:
        try:
            capture_id = resolve_id_prefix(conn, "captures", capture_id)
        except ValueError as exc:
            conn.close()
            fail(str(exc))

    try:
        q = """
            SELECT
                cv.id,
                c.label      AS capture_label,
                ci.label     AS camera_label,
                cv.file_path,
                cv.actual_fps
            FROM capture_videos cv
            JOIN captures        c  ON c.id  = cv.shot_id
            JOIN camera_instances ci ON ci.id = cv.camera_instance_id
        """
        params: list = []
        if capture_id:
            q += " WHERE cv.shot_id = ?"
            params.append(capture_id)
        q += " ORDER BY c.capture_number, ci.label"
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        fail(str(exc))
    finally:
        conn.close()

    if not rows:
        click.echo("(no videos)")
        return

    records = []
    for r in rows:
        fp = r["file_path"]
        records.append({
            "id":            r["id"],
            "capture":       r["capture_label"] or "",
            "camera":        r["camera_label"] or "",
            "file_path":     fp,
            "fps":           str(r["actual_fps"]),
            "exists":        "yes" if Path(fp).exists() else "NO",
        })

    print_table(
        records,
        columns=["id", "capture", "camera", "file_path", "fps", "exists"],
        json_mode=json_mode,
    )


# ---------------------------------------------------------------------------
# video locate
# ---------------------------------------------------------------------------


@video_group.command("locate")
@click.argument("video_id", metavar="ID")
@click.argument("new_path",  metavar="NEW_PATH")
@click.pass_context
def cmd_locate(ctx: click.Context, video_id: str, new_path: str) -> None:
    """Set the file path for a single capture video.

    Useful when a video file has been renamed or moved individually.
    For bulk path prefix changes use 'video relocate'.

    Example:

        posetrak -s session.db video locate a3f1bc00 D:\\mocap\\cam1.mp4
    """
    conn = _open_session_required(ctx)

    try:
        resolved = resolve_id_prefix(conn, "capture_videos", video_id)
    except ValueError as exc:
        conn.close()
        fail(str(exc))

    row = conn.execute(
        "SELECT file_path FROM capture_videos WHERE id = ?", (resolved,)
    ).fetchone()
    if row is None:
        conn.close()
        fail(f"Video not found: {video_id}")

    old_path = row[0]
    if old_path == new_path:
        conn.close()
        click.echo("Path unchanged.")
        return

    conn.execute(
        "UPDATE capture_videos SET file_path = ? WHERE id = ?",
        (new_path, resolved),
    )
    conn.commit()
    conn.close()

    click.echo(f"Updated {resolved[:8]}…")
    click.echo(f"  was: {old_path}")
    click.echo(f"  now: {new_path}")


# ---------------------------------------------------------------------------
# video relocate
# ---------------------------------------------------------------------------


def _relocate_by_hash(conn: sqlite3.Connection, database: Path, dry_run: bool) -> None:
    """Find missing videos beside the session, reading files in full; closes *conn*."""
    from posetrak.db.moved_session import find_moved, store_moved
    from posetrak.db.video_hashes import verified_sha256

    def same(path: Path, sha256: str) -> bool:
        click.echo(f"checking {path}", err=True)
        return verified_sha256(path, sha256) == sha256

    with contextlib.closing(conn):
        try:
            moved = find_moved(conn, database, same)
            if not dry_run:
                store_moved(conn, moved)
        except (OSError, ValueError, sqlite3.Error) as exc:
            fail(str(exc))
    for video, path in moved.videos.items():
        click.echo(f"  {video[:8]}…  -> {path}")
    click.echo(f"{'Would update' if dry_run else 'Updated'} {len(moved.videos)} video path(s); {moved.missing} not found.")


@video_group.command("relocate")
@click.option("--by-hash", is_flag=True, default=False,
              help="Look for missing videos in the session's directory, reading whole files where needed.")
@click.option("--from", "old_prefix", default=None, metavar="OLD_PREFIX",
              help="Path prefix to replace (e.g. /mnt/d/mocap).")
@click.option("--to",   "new_prefix", default=None, metavar="NEW_PREFIX",
              help="Replacement prefix (e.g. D:\\mocap).")
@click.option("--capture", "capture_id", default=None, metavar="ID",
              help="Limit to one capture (number, id or unique id prefix).")
@click.option("--dry-run", is_flag=True, default=False,
              help="Show what would change without writing.")
@click.pass_context
def cmd_relocate(
    ctx: click.Context,
    by_hash: bool,
    old_prefix: str | None,
    new_prefix: str | None,
    capture_id: str | None,
    dry_run: bool,
) -> None:
    """Bulk-replace a path prefix in all capture video records.

    The most common use case is updating stale paths after remounting a drive at
    a new location. The videos of a session directory that was moved or copied as
    a whole are found when the session is opened, without this command.

    With --by-hash, instead of --from and --to, missing videos are looked for in
    the directory of the session database, at the end of their path. A file whose
    SHA-256 is the video's is taken. This reads the whole file, so it can take long.

    The replacement is an exact string prefix match on file_path, so both
    forward and backward slash variants should be specified explicitly if
    needed.

    Examples:

        # Moved from WSL to Windows
        posetrak -s session.db video relocate \\
            --from /mnt/d/mocap --to D:\\mocap --dry-run

        # Change mount point
        posetrak -s session.db video relocate \\
            --from /old/mount --to /new/mount

        # Videos beside the session that opening it could not confirm
        posetrak -s session.db video relocate --by-hash
    """
    if by_hash == bool(old_prefix or new_prefix) or bool(old_prefix) != bool(new_prefix):
        raise click.UsageError("Give either --from and --to, or --by-hash.")
    if by_hash and capture_id:
        raise click.UsageError("--by-hash looks for the videos of every capture; leave out --capture.")
    conn = _open_session_required(ctx)
    if by_hash:
        _relocate_by_hash(conn, Path(ctx.obj["session"]), dry_run)
        return
    json_mode: bool = ctx.obj.get("json_mode", False)

    if capture_id is not None:
        try:
            capture_id = resolve_id_prefix(conn, "captures", capture_id)
        except ValueError as exc:
            conn.close()
            fail(str(exc))

    try:
        q = "SELECT cv.id, cv.file_path FROM capture_videos cv"
        params: list = []
        if capture_id:
            q += " WHERE cv.shot_id = ?"
            params.append(capture_id)
        rows = conn.execute(q, params).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        fail(str(exc))

    # Normalise: strip trailing separators so the original path's separator
    # is always preserved in the suffix, regardless of whether the user
    # included a trailing slash on --from or --to.
    old_norm = old_prefix.rstrip("/\\")
    new_norm = new_prefix.rstrip("/\\")

    def _matches(fp: str) -> bool:
        return (
            fp == old_norm
            or fp.startswith(old_norm + "/")
            or fp.startswith(old_norm + "\\")
        )

    to_update = [(r["id"], r["file_path"]) for r in rows if _matches(r["file_path"])]

    if not to_update:
        conn.close()
        click.echo(f"No video paths start with {old_prefix!r}.")
        return

    records = []
    for vid_id, old_fp in to_update:
        suffix = old_fp[len(old_norm):]   # retains leading sep from original path
        new_fp = new_norm + suffix
        records.append({"id": vid_id, "old_path": old_fp, "new_path": new_fp})

    if dry_run:
        print_table(
            [{"id": r["id"], "old_path": r["old_path"], "new_path": r["new_path"]} for r in records],
            columns=["id", "old_path", "new_path"],
            json_mode=json_mode,
        )
        click.echo(f"\n{len(records)} path(s) would be updated.", err=True)
        conn.close()
        return

    for r in records:
        conn.execute(
            "UPDATE capture_videos SET file_path = ? WHERE id = ?",
            (r["new_path"], r["id"]),
        )
    conn.commit()
    conn.close()

    click.echo(f"Updated {len(records)} video path(s).")
    for r in records:
        click.echo(f"  {r['id'][:8]}…  {r['old_path']}")
        click.echo(f"           -> {r['new_path']}")


# ---------------------------------------------------------------------------
# video index — verified frame index (not yet read by other commands)
# ---------------------------------------------------------------------------


def _progress_printer(label: str):
    """Progress on stderr: each new phase, then at most one line in two seconds."""
    shown = [None, 0.0]

    def report(phase: str, done: int, total: int) -> None:
        if phase == shown[0] and time.monotonic() - shown[1] < 2:
            return
        shown[:] = phase, time.monotonic()
        count = f" {done}/{total or '?'}" if done else ""
        click.echo(f"{label}  {phase}{count}", err=True)

    return report


def _build_video_index(conn: sqlite3.Connection, video_id: str) -> bool:
    from posetrak.analysis.video_index import build_index
    from posetrak.db import video_indexes as storage

    label = video_id[:8]
    path, recorded = storage.capture_video_file(conn, video_id)
    try:
        built = build_index(path, expected_sha256=recorded, progress=_progress_printer(label))
        storage.store_index(conn, video_id, built.index, built.file)
    except InterruptedError:
        raise
    except (ValueError, OSError) as exc:
        click.echo(f"{label}  refused: {exc}")
        return False
    click.echo(
        f"{label}  indexed {len(built.index.frames)} frames; hashing {built.hash_seconds:.1f} s, "
        f"decoding {built.decode_seconds:.1f} s; edit list {built.index.edit_list}; "
        f"packet/decoder key frame differences {built.keyframe_disagreements}")
    return True


def _check_video_index(conn: sqlite3.Connection, video_id: str) -> bool:
    from posetrak.analysis.video_index import check_parity, verified_index

    label = video_id[:8]
    click.echo(f"{label}  hashing", err=True)
    lookup = verified_index(conn, video_id, evidence=True, full=True)
    if lookup.stored is None:
        click.echo(f"{label}  {lookup.status} {lookup.reason}".rstrip())
        return False
    parity = check_parity(conn, lookup.stored, progress=_progress_printer(label))
    click.echo(
        f"{label}  {'match' if parity.matches else 'MISMATCH'}: stored {parity.stored_frames}, "
        f"decoded {parity.decoded_frames} frames; differences: pts {parity.pts_mismatches}, "
        f"time base {parity.time_base_mismatches}, key frame {parity.keyframe_mismatches}, "
        f"size {parity.size_mismatches}; first differing ordinal {parity.first_mismatch}; "
        f"{parity.seconds:.1f} s")
    for ledger in parity.ledgers:
        click.echo(
            f"{label}  time map ledger {ledger.ledger_id[:8]}: {ledger.frames} frames, "
            f"{ledger.mismatches} differences, same identity {'yes' if ledger.same_id else 'no'}")
    if not parity.ledgers:
        click.echo(f"{label}  no time map ledger of this file is stored")
    return parity.matches


def _reuse_video_index(conn: sqlite3.Connection, video_id: str) -> bool:
    from posetrak.analysis.video_index import reuse_index

    label = video_id[:8]
    click.echo(f"{label}  verifying the file unless the index is verified already", err=True)
    try:
        reused = reuse_index(conn, video_id)
    except InterruptedError:
        raise
    except (ValueError, OSError) as exc:
        click.echo(f"{label}  refused: {exc}. 'video index' without --reuse builds the index "
                   "anew by decoding the file (not for a file that differs from a SHA-256 "
                   "recorded for the video)")
        return False
    click.echo(f"{label}  " + ("stored index accepted for this file" if reused
                               else "index already verified; unchanged"))
    return True


@video_group.command("index")
@click.argument("target", metavar="VIDEO_OR_CAPTURE_ID")
@click.option("--check", is_flag=True, default=False,
              help="Hash the whole file and compare the stored index with a new decode; "
                   "the session is not changed.")
@click.option("--reuse", is_flag=True, default=False,
              help="Accept the stored index for a moved or copied file: verify its hash and, "
                   "if its content is the indexed one, record its present place. Never decodes.")
@click.pass_context
def cmd_index(ctx: click.Context, target: str, check: bool, reuse: bool) -> None:
    """Build the verified frame index of a video, or of every video of a capture.

    Each file is decoded completely between two checks of its SHA-256; nothing is
    stored for a file that is refused. A check reads the file only if this
    computer has not hashed it in its present state; --check, or
    POSETRAK_FULL_HASH=1 for any command, always reads it. Ctrl-C cancels; videos
    already finished keep their index. Exits with status 1 if a file is refused,
    has no usable index or differs from it.

    After importing a session on another computer, first point the videos at
    their files ('video relocate' or 'video locate'), then use --reuse. An index
    is accepted only from the same decoder version and index format.

    Examples:

    \b
        posetrak --session session.db video index 13af67f5
        posetrak --session session.db video index 13af67f5 --check
        posetrak --session session.db video index 13af67f5 --reuse
    """
    from posetrak.db.video_indexes import target_video_ids

    if check and reuse:
        raise click.UsageError("--check and --reuse cannot be used together")
    conn = _open_session_required(ctx)
    action = (_check_video_index if check
              else _reuse_video_index if reuse else _build_video_index)
    try:
        results = []
        for video_id in target_video_ids(conn, target):
            click.echo(f"{video_id[:8]}  {_video_path(conn, video_id)}")
            results.append(action(conn, video_id))
    except (KeyboardInterrupt, InterruptedError):
        click.echo("Cancelled; nothing stored for the video in progress", err=True)
        ctx.exit(130)
    except (ValueError, OSError, sqlite3.Error) as exc:
        fail(str(exc))
    finally:
        conn.close()
    if not all(results):
        ctx.exit(1)


def _video_path(conn: sqlite3.Connection, video_id: str) -> str:
    from posetrak.db.video_indexes import capture_video_file

    return capture_video_file(conn, video_id)[0]


# ---------------------------------------------------------------------------
# video proxy — scrub proxy cache (sidecar database beside the session)
# ---------------------------------------------------------------------------


@video_group.group("proxy")
def proxy_group() -> None:
    """Manage the scrub proxy: small images of every Nth video frame that the
    viewer shows while dragging the time slider. Stored in <session>.cache.db,
    which is safe to delete."""


def _open_proxy(ctx: click.Context):
    from posetrak.detection.proxy_cache import ProxyCache, sidecar_path

    path = ctx.obj.get("session")
    if not path:
        fail("--session / POSETRAK_SESSION_DB is required.")
    return ProxyCache(sidecar_path(path))


@proxy_group.command("info")
@click.pass_context
def cmd_proxy_info(ctx: click.Context) -> None:
    """Show how many proxy frames are stored per video, and their size."""
    cache = _open_proxy(ctx)
    rows = cache.stats()
    cache.close()
    if not rows:
        click.echo("(empty)")
    for svid, frames, size in rows:
        click.echo(f"{svid[:8]}  {frames} frames  {size / 1e6:.1f} MB")


@proxy_group.command("clear")
@click.pass_context
def cmd_proxy_clear(ctx: click.Context) -> None:
    """Delete every proxy frame (the videos and session are not touched)."""
    cache = _open_proxy(ctx)
    cache.clear()
    cache.close()
    click.echo("cleared")
