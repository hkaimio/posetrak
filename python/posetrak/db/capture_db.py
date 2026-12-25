# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``capture.db``: everything about one capture, as a session database in its capture folder.

:func:`write_capture_db` copies one capture out of a working session: its videos, trials, persons, props,
calibrations, timings, detections, masks, edits and tracking runs. Left out are other captures, picture
caches and unfinished work. Nobody works in the copy; it moves the capture to another computer.

:func:`import_capture_db` takes such a copy into a session, also again after edits on both computers. For
every row that a person can change or delete it compares three contents: the row here, the row in the
folder and the row as the two computers last had it in common (table ``capture_import_rows``):

====================  ====================  ==========================================
Here, since then      In the folder         Result
====================  ====================  ==========================================
unchanged             changed               the folder's version is taken
changed               unchanged             the version here stays
changed               changed differently   the version here stays, and it is listed
deleted               still there           stays deleted
still there           deleted               stays, and is listed
never there           new                   added
====================  ====================  ==========================================

Results (timings, detections, tracking runs) never change after they are made, so they are only added; of
their own rows only the name and notes are compared. The common content is the newer of two records: what
this session received from the folder's session, and, in the folder, what that session received from this
one. The second is what lets a capture move back to the computer it was recorded on.

``docs/capture-folder-format.md`` describes the file for users of the folder.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import uuid
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field, replace
from functools import cache
from graphlib import TopologicalSorter
from pathlib import Path

from posetrak.db.calibrations import note_other_origins
from posetrak.db.camera_timings import folder_names
from posetrak.db.capture_json import TIMING_DIR, read as read_capture_json
from posetrak.db.db import SESSION_SCHEMA_VERSION, create_session, open_session
from posetrak.db.deletion import RULES, _Unlink
from posetrak.db.manage_subject import implied_numbers, shown_otherwise
from posetrak.db.manual_sync import renew
from posetrak.db.transfer_plan import (
    REGISTRY_TABLES, RootSelection, _current_foreign_keys, build_plan,
)
from posetrak.db.transfer_writer import copy_tables
from posetrak.db.trial_export import open_source_readonly
from posetrak.db.video_hashes import verified_sha256
from posetrak.db.video_indexes import TABLES as INDEX_TABLES, copy_indexes, read_bound_indexes
from posetrak.db.wand_analysis import (
    _supersedes, adopt_wand_analysis, load_wand_analysis, selected_wand_config_id,
)
from posetrak.sync.wand_qualification import selects_itself

FILE_NAME = "capture.db"

#: Rows a person can change or delete, compared one by one: table -> the columns compared, None for all.
ITEMS: dict[str, tuple[str, ...] | None] = {
    "captures": None, "capture_videos": None, "capture_events": None, "capture_bookmarks": None,
    "manual_syncs": None,
    "capture_segmentation_hints": None, "trials": None, "trial_sync_config_pointers": None,
    "capture_persons": None, "capture_objects": None, "session_cameras": None,
    "scene_marker_bodies": None, "sync_anchors": None, "sync_anchor_observations": None,
    "sequence_persons": None, "pose_observation_edits": None, "detection_track_assignments": None,
    "seg_quality_run_subjects": None, "dot_assignment_edits": None, "dot_review_ranges": None,
    "dot_flag_dismissals": None, "dot_truth_sets": None, "dot_truth_segments": None, "dot_scores": None,
    "dot_proposal_passes": None, "marker_placement_sets": None, "marker_placements": None,
    "subject_calibrations": None,
    # Results: the row itself never changes, only what a person calls it.
    "extrinsic_calibrations": ("name",), "sync_configs": ("name", "notes"), "detection_runs": ("name",),
    "pose_observation_sequences": ("name", "notes"), "tracking_runs": ("name", "notes"),
    "seg_quality_runs": ("name", "notes"),
}
#: Rows that are only added, a group at a time: table -> (columns naming the group, table of the item the
#: group belongs to by its first column). A group that the session has any row of is not touched.
RESULTS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "sync_frame_ledgers": (("id",), None), "sync_index_translations": (("id",), None),
    "extrinsic_entries": (("extrinsic_calibration_id",), "extrinsic_calibrations"),
    "extrinsic_refinements": (("extrinsic_calibration_id",), "extrinsic_calibrations"),
    "wand_extrinsic_candidates": (("extrinsic_calibration_id",), "extrinsic_calibrations"),
    "camera_timings": (("video_id", "id"), "capture_videos"),
    "fine_timing_blocks": (("camera_timing_id", "block"), "camera_timings"),
    "sync_points": (("sync_config_id",), "sync_configs"),
    "sync_map_policies": (("sync_config_id",), "sync_configs"),
    "sync_map_videos": (("sync_config_id",), "sync_configs"),
    "sync_clock_models": (("sync_config_id",), "sync_configs"),
    "sync_time_intervals": (("sync_config_id",), "sync_configs"),
    "sync_wand_analyses": (("sync_config_id",), "sync_configs"),
    "sync_recording_policies": (("sync_config_id",), "sync_configs"),
    "trial_sync_config_history": (("trial_id", "id"), "trials"),
    "camera_recordings": (("id",), None), "recording_chapters": (("recording_id",), None),
    "recording_boundary_verifications": (("id",), None),
    "recording_boundary_evidence": (("verification_id",), None),
    "pose_observations": (("sequence_id", "source"), "pose_observation_sequences"),
    "pose_sequence_keypoints": (("sequence_id", "obs_source"), "pose_observation_sequences"),
    "sync_observation_spaces": (("sequence_id",), "pose_observation_sequences"),
    "sync_recording_spaces": (("sequence_id",), "pose_observation_sequences"),
    **{table: (("detection_run_id",), "detection_runs") for table in (
        "detection_keypoints", "person_detections", "person_tracks", "detection_video_spaces",
        "detection_recording_spaces")},
    "dot_assignment_proposals": (("detection_run_id", "id"), "detection_runs"),
    **{table: (("run_id",), "tracking_runs") for table in (
        "tracking_run_persons", "tracking_run_stages", "tracking_results", "tracking_obs_results",
        "tracking_assignment_trace", "tracking_dot_outcomes", "tracking_kp_picks", "tracking_dot_rules")},
    "keypoint_obs_quality": (("seg_run_id",), "seg_quality_runs"),
    "marker_fit_inputs": (("set_id",), "marker_placement_sets"),
    "marker_unplaced_clusters": (("set_id",), "marker_placement_sets"),
    "dot_score_counts": (("score_id",), "dot_scores"),
    "subject_keypoint_models": (("calibration_id",), "subject_calibrations"),
}
#: Descriptions of cameras, skeletons, props and configurations; copies of registry rows, never changed here.
SHARED = REGISTRY_TABLES | {"camera_mode_readouts"}
#: Handled by a step of their own.
SPECIAL = frozenset({"mocap_sessions", "capture_subjects", "seg_mask_revisions", "seg_masks",
                     "capture_sync_selections", "capture_import_rows", "capture_folder_writes",
                     *INDEX_TABLES})
#: Not part of a capture folder.
LEFT_OUT = frozenset({"settings", "control_endpoints", "run_progress", "frame_cache_entries"})

#: Values that belong to one computer or say when a row was written: not compared.
_LOCAL = frozenset({"session_id", "capture_number", "file_path", "verify_status", "verify_notes", "updated_at",
                    "collected_at", "source_path"})
#: ``capture_videos.verify_notes`` of a file that an import found damaged.
DAMAGED = "the file's content is not the recorded video's (SHA-256 differs)"
_WORDS = {
    "captures": "capture", "capture_videos": "video", "capture_events": "camera event",
    "capture_bookmarks": "bookmark", "manual_syncs": "manual sync", "capture_persons": "person", "capture_objects": "prop",
    "capture_segmentation_hints": "split point", "extrinsic_calibrations": "camera calibration",
    "sync_configs": "timing", "detection_runs": "detection run", "tracking_runs": "tracking run",
    "pose_observation_sequences": "observation sequence", "pose_observation_edits": "keypoint edit",
    "seg_quality_runs": "segmentation", "seg_mask_revisions": "segmentation masks",
    "dot_assignment_edits": "dot decision", "dot_review_ranges": "dot review range",
    "detection_track_assignments": "track assignment", "marker_placement_sets": "marker placement set",
    "subject_calibrations": "subject calibration", "trial_sync_config_pointers": "trial timing",
    "capture_sync_selections": "selected timing",
}


class CaptureDbUnusable(ValueError):
    """A capture folder's ``capture.db`` cannot be read here; the message is a sentence for the user."""


@dataclass(frozen=True)
class Difference:
    """Something of the folder that the session does not have as the folder has it."""

    table: str
    key: str  # primary key, several columns joined with ":"; import_capture_db takes it as use_folder
    text: str
    can_use_folder: bool = False  # the folder's version can be chosen instead


@dataclass
class Merge:
    """What an import of a ``capture.db`` did."""

    capture_id: str
    new: bool  # the session did not have the capture
    added: dict[str, int] = field(default_factory=dict)  # table -> rows added
    updated: dict[str, int] = field(default_factory=dict)  # table -> rows given the folder's version
    differences: list[Difference] = field(default_factory=list)
    missing_videos: list[str] = field(default_factory=list)  # one line per video without a usable file
    selected_timing: str | None = None  # sync_configs.id selected by this import
    #: What the folder's capture.db knows, so that an older entry of its capture.json is not taken again:
    #: capture_videos.id, capture_bookmarks.id -> updated_at, candidate ids of the timings.
    known_videos: set[str] = field(default_factory=set)
    known_files: set[Path] = field(default_factory=set)  # where the folder has those videos
    known_bookmarks: dict[str, str] = field(default_factory=dict)
    known_timings: set[str] = field(default_factory=set)

    def newer_in(self, doc: dict) -> dict:
        """The part of the folder's ``capture.json`` that was written after its ``capture.db``.

        Args:
            doc: The document.

        Returns:
            A copy with only the bookmarks and timings ``capture.db`` does not have, or has older,
            and without the choice of a plan.
        """
        return doc | {
            "capture": {k: v for k, v in doc["capture"].items() if k != "plan_id"},
            "bookmarks": [b for b in doc.get("bookmarks") or []
                          if (b.get("updated_at") or "") > self.known_bookmarks.get(b["id"], "")],
            "timing": [t for t in doc.get("timing") or []
                       if Path(str(t.get("bundle", ""))).name not in self.known_timings],
        }


# --- writing -----------------------------------------------------------------------------------------------


def folder_above(path: Path) -> Path | None:
    """The nearest folder above a file that holds a ``manifest.json``, ``capture.json`` or ``capture.db``; or None."""
    return next((folder for folder in Path(path).parents if any(
        (folder / name).is_file() for name in ("manifest.json", "capture.json", FILE_NAME))), None)


def capture_folder_of(session: sqlite3.Connection, capture_id: str) -> Path | None:
    """The capture folder a capture's videos are in.

    Args:
        session: The session database.
        capture_id: ``captures.id``.

    Returns:
        The nearest folder above a video that holds a ``manifest.json``, ``capture.json`` or
        ``capture.db``; None if no video is in one.
    """
    for path, in session.execute("SELECT file_path FROM capture_videos WHERE shot_id = ? ORDER BY id",
                                 (capture_id,)):
        if folder := folder_above(Path(path)):
            return folder
    return None


def capture_db_id(folder: Path) -> str | None:
    """What tells a folder's ``capture.db`` from an earlier or later one.

    Args:
        folder: The capture folder.

    Returns:
        ``file_id`` of the file's ``capture_folder_writes`` row; size and modification time of a file
        without one, also of one that cannot be read; None if the folder has no ``capture.db``.
    """
    path = Path(folder) / FILE_NAME
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    with contextlib.suppress(sqlite3.Error), contextlib.closing(open_source_readonly(path)) as conn:
        for name, in conn.execute("SELECT file_id FROM capture_folder_writes"):
            return name
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def write_capture_db(session: sqlite3.Connection, capture_id: str, folder: Path, *, file_id: str | None = None) -> Path:
    """Write ``capture.db`` of one capture into its folder, replacing an older one in one step.

    The session is only read, in one snapshot. Running jobs and segmentation revisions that are
    open for editing are left out until they are finished.

    Args:
        session: The session holding the capture; without an open transaction.
        capture_id: ``captures.id``.
        folder: The capture folder. Paths of files inside it are stored relative to it.
        file_id: The new file's :func:`capture_db_id`; None makes one.

    Returns:
        The file written.

    Raises:
        ValueError: If the session has no such capture, or its rows cannot be copied.
        OSError: If the file cannot be written, or a program has the old one open.
    """
    folder = Path(folder).resolve()
    if session.execute("SELECT 1 FROM captures WHERE id = ?", (capture_id,)).fetchone() is None:
        raise ValueError(f"no capture {capture_id} in the session")
    target = folder / FILE_NAME
    folder.mkdir(parents=True, exist_ok=True)
    for left in folder.glob(f"{FILE_NAME}*.partial*"):  # by a program that was killed
        with contextlib.suppress(OSError):  # another program is writing it
            left.unlink()
    partial = folder / f"{FILE_NAME}.{uuid.uuid4().hex[:8]}.partial"
    try:
        with contextlib.closing(create_session(partial)) as copy:
            # A failed write is thrown away whole, so no journal: it would double the disk space and the time.
            # It also makes the result one file that can be copied at any moment, without a log beside it.
            copy.execute("PRAGMA journal_mode = OFF")
            session.execute("BEGIN")
            try:
                plan = build_plan(session, (RootSelection("captures", (capture_id,)),), "full",
                                  table_copy=True, only_capture=capture_id)
                # The undistortion maps are large, and calculated from the rest of a lens calibration.
                plan = replace(plan, tables=tuple(
                    replace(t, stored=tuple(c for c in t.stored if c not in ("undistort_mapx", "undistort_mapy")))
                    for t in plan.tables))
                report = copy_tables(copy, session, plan)
                if report.errors:
                    raise ValueError("; ".join(f"{table}: {reason}" for table, reason in report.errors))
                note_other_origins(session, copy, capture_id)
            finally:
                session.rollback()
            for table, column in (("capture_videos", "file_path"), ("video_source_locations", "path")):
                for key, path in copy.execute(f"SELECT id, {column} FROM {table}").fetchall():
                    copy.execute(f"UPDATE {table} SET {column} = ? WHERE id = ?", (_relative(path, folder), key))
            copy.executemany("UPDATE camera_timings SET bundle = ? WHERE id = ?",
                             [(f"{TIMING_DIR}/{name}", key) for key, name in folder_names(copy, capture_id).items()])
            copy.execute("INSERT INTO capture_folder_writes (capture_id, file_id) VALUES (?, ?)",
                         (capture_id, file_id or str(uuid.uuid4())))
            copy.commit()
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def _relative(path: str, folder: Path) -> str:
    """*path* relative to the folder; a file outside it keeps its path."""
    try:
        return Path(path).resolve().relative_to(folder).as_posix()
    except ValueError:
        return path


# --- reading -----------------------------------------------------------------------------------------------


@contextlib.contextmanager
def open_capture_db(folder: Path) -> Iterator[sqlite3.Connection]:
    """Open a folder's ``capture.db`` for reading; one of an older version is upgraded in a temporary copy.

    Args:
        folder: The capture folder.

    Yields:
        A connection to a database of this version's schema.

    Raises:
        CaptureDbUnusable: If it was written by a newer version, or is damaged.
    """
    path = Path(folder) / FILE_NAME
    with contextlib.ExitStack() as stack:
        try:
            conn = stack.enter_context(contextlib.closing(open_source_readonly(path)))
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SESSION_SCHEMA_VERSION:
                raise CaptureDbUnusable(
                    f"{path} was written by a newer Posetrak (version {version} of the session database, this "
                    f"one reads {SESSION_SCHEMA_VERSION}). Update Posetrak to get the trials and calibrations.")
            if version < SESSION_SCHEMA_VERSION:
                scratch = Path(stack.enter_context(tempfile.TemporaryDirectory())) / FILE_NAME
                with contextlib.closing(sqlite3.connect(scratch)) as copy:
                    conn.backup(copy)
                conn = stack.enter_context(contextlib.closing(open_session(scratch)))
            if conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] != 1:
                raise CaptureDbUnusable(f"{path} does not hold exactly one capture.")
        except (sqlite3.Error, ValueError) as exc:
            if isinstance(exc, CaptureDbUnusable):
                raise
            raise CaptureDbUnusable(f"{path} cannot be read: {exc}") from exc
        yield conn


def _word(table: str) -> str:
    return _WORDS.get(table, table.removesuffix("s").replace("_", " "))


def _name(table: str, row: dict) -> str:
    """How a row is called in a message: "trial 'Ikkyo 2'"."""
    called = next((row[c] for c in ("name", "label", "person_name", "note") if row.get(c)), None)
    return _word(table) + (f" '{called}'" if called else f" {_key(table, row)}")


@cache
def _primary_keys() -> dict[str, tuple[str, ...]]:
    from posetrak.db.db import _REGISTRY_SCHEMA_SQL, _SESSION_SCHEMA_SQL

    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        for schema in (_REGISTRY_SCHEMA_SQL, _SESSION_SCHEMA_SQL):
            conn.executescript(schema.read_text(encoding="utf-8"))
        return {table: tuple(r[1] for r in sorted(conn.execute(f"PRAGMA table_info({table})"), key=lambda r: r[5])
                             if r[5])
                for table, in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


def _key(table: str, row: dict) -> str:
    # The session of a session_cameras row is another one on each computer.
    return ":".join(str(row[c]) for c in _primary_keys()[table] if c != "session_id")


@cache
def table_order() -> tuple[str, ...]:
    """Every table of a session, referred tables before the ones that refer to them."""
    graph = {table: {parent for _, parent, _ in refs if parent != table}
             for table, refs in _current_foreign_keys().items()}
    graph["camera_modes"].discard("intrinsics_calibrations")  # a mode and its default lens refer to each other
    graph["capture_subjects"] |= {"capture_persons", "capture_objects"}  # whose triggers write it
    graph["seg_mask_revisions"] |= {"seg_quality_run_subjects"}  # which looks at the masks that are here already
    for table, (_, parent) in RESULTS.items():
        graph[table] |= {parent} if parent else set()
    return tuple(TopologicalSorter(graph).static_order())


def _content(table: str, row: dict) -> dict:
    """The part of a row that is compared: without local values and keys, and without empty columns, so
    that a column added by a later version does not make old rows differ."""
    columns = ITEMS.get(table) or [c for c in row if c not in _LOCAL]
    return {c: row[c] for c in columns if row[c] is not None}


def content_sha256(table: str, row: dict) -> str:
    """The hash ``capture_import_rows`` keeps of a row.

    Args:
        table: The table; :data:`ITEMS` may name the columns that count.
        row: The row, column -> value.

    Returns:
        SHA-256 of the compared columns, hexadecimal.
    """
    text = json.dumps(_content(table, row), sort_keys=True, default=lambda blob: {"hex": bytes(blob).hex()})
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def note_folder(session: sqlite3.Connection, capture_id: str, folder: Path) -> bool:
    """Remember the folder of a capture that may have no video in it yet; the caller commits.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        folder: The capture folder.

    Returns:
        False, and nothing is recorded, when the capture's videos are in another folder.
    """
    folder, at = Path(folder).resolve(), capture_folder_of(session, capture_id)
    if at is not None and at.resolve() != folder:
        return False
    session.execute("INSERT INTO capture_folder_writes (capture_id, folder) VALUES (?, ?) "
                    "ON CONFLICT DO UPDATE SET folder = excluded.folder", (capture_id, folder.as_posix()))
    return True


# --- taking in ---------------------------------------------------------------------------------------------


def import_capture_db(
    session: sqlite3.Connection, folder: Path, session_id: str, *, number: int | None = None,
    use_folder: Collection[str] = (), progress: Callable[[str], None] = lambda text: None,
) -> Merge:
    """Take a folder's ``capture.db`` into a session; see the module's table for what happens to edits.

    One item that differs or cannot be added never stops the others: it is listed. The caller owns the
    transaction: commit to keep the result, roll back for a preview.

    Args:
        session: The destination session, opened with :func:`~posetrak.db.db.open_session`.
        folder: The capture folder.
        session_id: ``mocap_sessions.id`` a new capture is added to.
        number: Capture number for a new capture; None keeps the folder's.
        use_folder: Keys (or beginnings of keys, at least 8 characters) of listed differences for
            which the folder's version is taken; ``"all"`` for every one this import finds.
        progress: Called with a line of text before a video file is checked.

    Returns:
        What was added and changed, and the differences.

    Raises:
        CaptureDbUnusable: If the file cannot be read here.
        ValueError: If a new capture's number is taken, the capture is in another mocap session, or
            nothing in the folder differs under a key of *use_folder*.
    """
    folder = Path(folder).resolve()
    with open_capture_db(folder) as source:
        # Reading the new videos can take minutes: before the transaction, which keeps other writers out.
        intact, missing_hashes = {}, {}
        for video, stored, sha in source.execute("SELECT id, file_path, sha256 FROM capture_videos").fetchall():
            known = session.execute("SELECT file_path, sha256 FROM capture_videos WHERE id = ?", (video,)).fetchone()
            if known and bool(sha) != bool(known[1]):
                # Added on both computers, and one has not hashed its file yet: do it now, to compare the two.
                path = folder / stored if known[1] else Path(known[0])
                progress(f"checking {path}")
                with contextlib.suppress(OSError, ValueError):  # then the video is listed as different
                    missing_hashes[video] = verified_sha256(path, sha or known[1])
            if sha and not known and (folder / stored).is_file():
                progress(f"checking {folder / stored}")
                intact[video] = verified_sha256(folder / stored, sha) == sha
        if not session.in_transaction:
            session.execute("BEGIN IMMEDIATE")
        return _Import(session, source, folder, session_id, number, tuple(use_folder), progress, intact,
                       missing_hashes).run()


class _Import:
    """One import; the attributes are its working state."""

    def __init__(self, session, source, folder, session_id, number, use_folder, progress, intact, missing_hashes):
        self.session, self.source, self.folder = session, source, folder
        self.intact = intact  # capture_videos.id -> whether the file has the recorded content
        self.missing_hashes = missing_hashes  # capture_videos.id -> SHA-256 that one of the two sides lacks
        self.use_folder, self.progress = use_folder, progress
        self.session_id = session_id
        capture = self._rows(source, "captures")[0]
        self.doc = None  # capture.json of the same capture
        with contextlib.suppress(ValueError):  # unreadable: the caller tells that
            doc = read_capture_json(folder)
            self.doc = doc if doc and doc["capture"]["id"] == capture["id"] else None
        self.number = capture["capture_number"] if number is None else number
        here = self._here("captures", capture)
        if here is not None and here["session_id"] != session_id:
            raise ValueError(f"Capture {capture['id']} of {folder} is in another mocap session "
                             f"({here['session_id']}) of this database.")
        if here is None and session.execute(
                "SELECT 1 FROM captures WHERE session_id = ? AND capture_number = ?",
                (session_id, self.number)).fetchone():
            raise ValueError(f"The session has a capture number {self.number} already; pass --number.")
        self.merge = Merge(capture["id"], here is None)
        self.other_session = capture["session_id"]
        self.common = {}  # (table, key) -> (import number, content hash) both computers last had
        self.received = []  # rows of capture_import_rows this import writes
        self.new = set()  # (table, key) of the items added
        self.implied = set()  # keys of the rows of seg_quality_run_subjects that no database has: see implied_numbers
        self.used_keys = set()  # those of use_folder that named something
        self.new_timings = []
        self.videos_changed = False
        records = [(session, self.other_session)]
        # What the folder's session received from here says nothing to a session that never had the capture.
        records += [(source, session_id)] if here is not None else []
        latest = 0
        for conn, sender in records:
            for table, key, sha, n in conn.execute(
                    "SELECT table_name, row_key, content_sha256, import_number FROM capture_import_rows "
                    "WHERE capture_id = ? AND source_session_id = ?", (self.merge.capture_id, sender)):
                self.common[table, key] = max(self.common.get((table, key), (0, "")), (n, sha))
                latest = max(latest, n)
        self.import_number = latest + 1

    def run(self) -> Merge:
        self.session.executemany("UPDATE capture_videos SET sha256 = ? WHERE id = ? AND sha256 IS NULL",
                                 [(sha, video) for video, sha in self.missing_hashes.items()])
        self._shared()
        steps = {"capture_subjects": self._subjects, "seg_mask_revisions": self._masks}
        for table in table_order():
            if table in ITEMS:
                self._items(table)
            elif table in RESULTS:
                self._results(table)
            elif table in steps:
                steps[table]()
        self._files()
        self.session.execute(
            "UPDATE camera_timings SET bundle = ? || '/' || bundle WHERE bundle LIKE ? || '/%'",
            (self.folder.as_posix(), TIMING_DIR))
        self._indexes()
        self._timings()
        self._selection()
        if selected := selected_wand_config_id(self.session, self.merge.capture_id):
            renew(self.session, self.merge.capture_id, selected)
        if unknown := set(self.use_folder) - self.used_keys - {"all"}:
            raise ValueError(f"Nothing in the folder differs under {', '.join(sorted(unknown))}.")
        self.session.executemany(
            "INSERT OR REPLACE INTO capture_import_rows (capture_id, source_session_id, table_name, row_key, "
            "content_sha256, import_number) VALUES (?, ?, ?, ?, ?, ?)",
            [(self.merge.capture_id, self.other_session, table, key, sha, self.import_number)
             for table, key, sha in self.received])
        self._folder_known()
        return self.merge

    def _folder_known(self):
        """Note that the session has the folder's work now, so that its capture.db may be replaced."""
        capture = self.merge.capture_id
        if note_folder(self.session, capture, self.folder):
            self.session.execute("UPDATE capture_folder_writes SET file_id = ?, writing_id = NULL WHERE capture_id = ?",
                                 (capture_db_id(self.folder), capture))

    # -- helpers

    @staticmethod
    def _rows(conn, table, where="1", values=()):
        cursor = conn.execute(f"SELECT * FROM {table} WHERE {where}", values)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor]

    def _here(self, table, row):
        """The session's row with the primary key of *row*, or None."""
        keys = _primary_keys()[table]
        found = self._rows(self.session, table, " AND ".join(f"{c} = ?" for c in keys),
                           [self._adapted(table, row)[c] for c in keys])
        return found[0] if found else None

    def _adapted(self, table, row):
        """A row of the folder as this session stores it."""
        row = dict(row)
        if "session_id" in row:
            row["session_id"] = self.session_id
        if table == "captures":
            row["capture_number"] = self.number
        if table == "capture_videos":
            row["file_path"] = self._path(row["file_path"])
        return row

    def _path(self, stored):
        path = Path(stored)
        return stored if path.is_absolute() else (self.folder / path).resolve().as_posix()

    def _list(self, table, key, text, can_use_folder=False):
        self.merge.differences.append(Difference(table, key, text[0].upper() + text[1:], can_use_folder))

    def _count(self, counts, table, rows=1):
        if rows:
            counts[table] = counts.get(table, 0) + rows

    def _named(self, key):
        """Whether the caller asked for the folder's version of this row."""
        names = {k for k in self.use_folder if k == key or (len(k) >= 8 and key.startswith(k))}
        self.used_keys |= names
        return bool(names)

    @contextlib.contextmanager
    def _step(self):
        """Undo what the block wrote if it fails."""
        self.session.execute("SAVEPOINT capture_import_step")
        try:
            yield
        except BaseException:
            self.session.execute("ROLLBACK TO capture_import_step")
            raise
        finally:
            self.session.execute("RELEASE capture_import_step")

    def _insert(self, table, row):
        with self._step():
            self.session.execute(
                f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

    def _unlinked(self, table, row):
        """The row without its references to things deleted here, where a deletion would have dropped them."""
        row = dict(row)
        for fields, parent, targets in _current_foreign_keys()[table]:
            rule = next((r for r in RULES.get(parent, ()) if isinstance(r, _Unlink)
                         and (r.table, (r.column,)) == (table, fields)), None)
            if rule is None or row[rule.column] is None or parent == table:
                continue
            if not self.session.execute(f"SELECT 1 FROM {parent} WHERE {targets[0] or 'id'} = ?",
                                        (row[rule.column],)).fetchone():
                row.update(dict.fromkeys((rule.column, *rule.also)))
        return row

    def _write(self, table, row, columns=None):
        """Insert a row, or update *columns* of it."""
        row = self._unlinked(table, row)
        if columns is None:
            self._insert(table, row)
            return
        keys = _primary_keys()[table]
        with self._step():
            self.session.execute(
                f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in columns)} "
                f"WHERE {' AND '.join(f'{c} = ?' for c in keys)}",
                [row[c] for c in columns] + [row[c] for c in keys])

    # -- steps

    def _shared(self):
        """Add the camera, skeleton, prop and configuration rows the session lacks; a row here is kept."""
        self.session.execute("PRAGMA defer_foreign_keys = ON")  # a mode and its default lens refer to each other
        for table in table_order():
            for row in self._rows(self.source, table) if table in SHARED else ():
                here, key, sha = self._here(table, row), _key(table, row), content_sha256(table, row)
                if here is None:
                    try:
                        self._add_named(table, row)
                    except sqlite3.IntegrityError as exc:
                        self._list(table, key, f"{_name(table, row)} was not added: {exc}")
                        continue
                    self._count(self.merge.added, table)
                elif self.common.get((table, key), (0, None))[1] != sha:
                    differ = [c for c in row if c not in _LOCAL and row[c] != here[c] and None not in (row[c], here[c])]
                    if differ:
                        self._list(table, key, f"{_name(table, here)}: {', '.join(differ)} differs; the version here "
                                   "stays")
                self.received.append((table, key, sha))
        self.session.execute("PRAGMA defer_foreign_keys = OFF")

    def _add_named(self, table, row):
        """Insert a row; one whose name is taken here by another row gets a number after its name."""
        for n in range(2, 100):
            try:
                self._write(table, row)
                return row
            except sqlite3.IntegrityError as exc:
                if not str(exc).startswith("UNIQUE") or not re.search(r"\bname\b", str(exc)):
                    raise
                row = dict(row, name=f"{row['name'].removesuffix(f' ({n - 1})')} ({n})")
        raise sqlite3.IntegrityError(f"no free name for {row['name']}")

    def _items(self, table):
        rows = [row | self._later(table, row) for row in self._rows(self.source, table)]
        if table == "seg_quality_run_subjects":
            implied = [dict(row) for row in implied_numbers(self.source, self.session)]
            self.implied = {_key(table, row) for row in implied}
            rows += implied
        in_folder = set()
        waiting = rows
        while waiting:
            again = []
            for row in waiting:
                key = _key(table, row)
                in_folder.add(key)
                try:
                    self._item(table, key, row)
                except sqlite3.IntegrityError as exc:
                    again.append((row, exc))
            if len(again) == len(waiting):
                self._list_refused(table, again)
                break
            waiting = [row for row, _ in again]  # a row may refer to a later one of its own table
        gone = {key for name, key in self.common if name == table} - in_folder
        for row in self._rows(self.session, table) if gone else ():
            if (key := _key(table, row)) in gone:
                self._list(table, key, f"{_name(table, row)} was deleted in the folder; it stays here")

    def _later(self, table, row):
        """What the folder's capture.json says of a row; it is written with each capture.db, and also after it."""
        if table == "captures":
            later = {c: self.doc["capture"].get(c) for c in ("label", "notes")} if self.doc else {}
            return {c: v or None for c, v in later.items() if v is not None and v != (row[c] or "")}
        if table != "capture_events" or not self.doc:
            return {}
        event = next((e for e in self.doc.get("events") or []
                      if e["camera_instance_id"] == row["camera_instance_id"]), {})
        return {c: v for c, v in event.items() if v is not None and c in row}

    def _list_refused(self, table, refused):
        """List rows the session cannot hold, one line per reason."""
        reasons = {}
        for row, exc in refused:
            reason = "refers to something that was deleted here" if "FOREIGN" in str(exc) else str(exc)
            reasons.setdefault(reason, []).append(row)
        for reason, rows in reasons.items():
            what = _name(table, rows[0]) if len(rows) == 1 else f"{len(rows)} rows ({_word(table)})"
            self._list(table, _key(table, rows[0]), f"{what} of the folder not taken: {reason}")

    def _item(self, table, key, row):
        """Apply the module's table to one row of the folder."""
        here = self._here(table, row)
        if table == "capture_videos" and not row["sha256"]:
            row = dict(row, sha256=self.missing_hashes.get(key))
        theirs = content_sha256(table, row)
        common = self.common.get((table, key), (0, None))[1]
        if here is None:
            if key in self.implied and row["subject_id"] is None \
                    and ("seg_quality_runs", row["seg_quality_run_id"]) not in self.new:
                return  # the masks here may show somebody with a number that nobody has in the folder's
            if table == "seg_quality_run_subjects" and (common is None or self._named(key)) \
                    and (shown := self._shown_otherwise(key, row)):
                if self._named(key) or (theirs != common and "all" in self.use_folder):
                    self._write(table, row)
                    self._count(self.merge.updated, table)
                elif theirs != common:
                    self._list(table, key, shown, True)
            elif common is None:
                if table == "capture_videos" and self._same_file_here(key, row):
                    return
                added = self._add_named(table, self._adapted(table, row))
                if added.get("name") != row.get("name"):
                    self._list(table, key, f"another {_word(table)} here is called '{row['name']}'; the folder's was "
                               f"added as '{added['name']}'")
                self._count(self.merge.added, table)
                self.new.add((table, key))
                self.videos_changed |= table == "capture_videos"
        elif (ours := content_sha256(table, here)) != theirs:
            mine, folder = _content(table, here), _content(table, row)
            columns = sorted(c for c in mine.keys() | folder.keys() if mine.get(c) != folder.get(c))
            unlabelled = table == "session_cameras" and not (here["label"] and row["label"])  # not a different label
            if ours == common or self._named(key) or (unlabelled and row["label"]) or (theirs != common and "all" in self.use_folder):
                extra = ["updated_at"] if "updated_at" in row else []
                self._write(table, self._adapted(table, row), columns + extra)
                self._count(self.merge.updated, table)
                self.videos_changed |= table == "capture_videos"
            elif theirs != common and not unlabelled:
                values = [f"{c.replace('_', ' ')} differs" + (f" ('{mine.get(c, '')}' here, '{folder.get(c, '')}' in "
                          "the folder)" if not {type(mine.get(c)), type(folder.get(c))} & {bytes} else "")
                          for c in columns]
                self._list(table, key, f"{_name(table, here)}: {', '.join(values)}; the version here stays", True)
        # Also a version that was not taken is known from now on: it is not listed again, and the computer it
        # came from takes the version kept here when the capture moves back.
        self.received.append((table, key, theirs))
        if table == "capture_bookmarks":
            self.merge.known_bookmarks[row["id"]] = row["updated_at"]

    def _shown_otherwise(self, key, row):
        """What a number of a segmentation means here, if masks that are here already would change their person
        with the folder's *row*; None if none would."""
        run, = values = (row["seg_quality_run_id"],)
        if ("seg_quality_runs", run) in self.new or not self._rows(self.session, "seg_quality_runs", "id = ?", values):
            return None
        revisions = self._rows(self.session, "seg_mask_revisions", "seg_quality_run_id = ?", values)
        if key not in self.implied:  # a person's choice in the folder, made for the masks it has
            theirs = {content_sha256("seg_mask_revisions", r)
                      for r in self._rows(self.source, "seg_mask_revisions", "seg_quality_run_id = ?", values)}
            revisions = [r for r in revisions if content_sha256("seg_mask_revisions", r) not in theirs]
        return shown_otherwise(self.session, self.source, row, {r["revision"] for r in revisions}, "folder")

    def _same_file_here(self, key, row):
        """Whether the capture has the file under another id, as videos added without a hash may."""
        same = next((v for v in self._rows(
            self.session, "capture_videos", "shot_id = ? AND camera_instance_id = ? AND sha256 = ?",
            (self.merge.capture_id, row["camera_instance_id"], row["sha256"]))
            if not self._rows(self.source, "capture_videos", "id = ?", (v["id"],))), None)
        if same:
            self._list("capture_videos", key, f"video {row['file_path']} is here already, under the id {same['id']}; "
                       "what was made from the folder's copy of it is not taken")
        return bool(same)

    def _results(self, table):
        columns, parent = RESULTS[table]
        names = [r[1] for r in self.source.execute(f"PRAGMA table_info({table})")]
        where = " AND ".join(f"{c} = ?" for c in columns)
        unlinks = any(isinstance(rule, _Unlink) and rule.table == table for rules in RULES.values() for rule in rules)
        insert = f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})"
        for group in self.source.execute(f"SELECT DISTINCT {', '.join(columns)} FROM {table}").fetchall():
            group = tuple(group)
            if parent and not self.session.execute(
                    f"SELECT 1 FROM {parent} WHERE {_primary_keys()[parent][0]} = ?", group[:1]).fetchone():
                continue  # the item it belongs to was deleted here
            if self.session.execute(f"SELECT 1 FROM {table} WHERE {where} LIMIT 1", group).fetchone():
                continue
            rows = self.source.execute(f"SELECT {', '.join(names)} FROM {table} WHERE {where} ORDER BY rowid", group)
            values = ((tuple(self._unlinked(table, dict(zip(names, r))).values()) for r in rows) if unlinks
                      else map(tuple, rows))
            try:
                with self._step():
                    count = self.session.executemany(insert, values).rowcount
            except sqlite3.IntegrityError as exc:
                reason = "they refer to something that was deleted here" if "FOREIGN" in str(exc) else str(exc)
                self._list(table, ":".join(map(str, group)), f"{table.replace('_', ' ')} of "
                           f"{_word(parent or table)} {group[0]} not taken: {reason}")
                continue
            self._count(self.merge.added, table, count)
            if table == "sync_wand_analyses":
                self.new_timings.append(group[0])

    def _subjects(self):
        """Give the persons and props just added the mask label they have in the folder, and add the labels of
        subjects deleted there. The label of a subject is the pixel value of its masks."""
        added = {key for table, key in self.new if table in ("capture_persons", "capture_objects")}
        ids = {row["id"]: row for row in self._rows(self.source, "capture_subjects")}
        for key in added:  # the triggers numbered them in the order of insertion
            self.session.execute("DELETE FROM capture_subjects WHERE id = ?", (key,))
        for key, row in sorted(ids.items(), key=lambda item: item[1]["label"]):
            if self._here("capture_subjects", row) is not None or (key not in added and not row["deleted"]):
                continue
            taken = {r["label"] for r in self._rows(
                self.session, "capture_subjects", "capture_id = ?", (self.merge.capture_id,))}
            label = row["label"] if row["label"] not in taken else max(taken) + 1
            if label != row["label"]:
                self._list("capture_subjects", key, f"{row['kind']} '{row['name']}' has mask number {label} here "
                           f"instead of {row['label']}, which another subject has")
            table = "capture_persons" if row["kind"] == "person" else "capture_objects"
            here = self.session.execute(f"SELECT name FROM {table} WHERE id = ?", (key,)).fetchone()
            self._insert("capture_subjects", dict(row, label=label, name=here[0] if here else row["name"]))

    def _masks(self):
        """Add the closed mask revisions the session lacks. A revision holds only the frames changed since the
        one before it, so none is added on top of a revision that is another one here."""
        for run, in self.source.execute("SELECT id FROM seg_quality_runs").fetchall():
            if ("seg_quality_runs", run) in self.new:  # with the empty revision its trigger made
                self.session.execute("DELETE FROM seg_mask_revisions WHERE seg_quality_run_id = ?", (run,))
            elif not self.session.execute("SELECT 1 FROM seg_quality_runs WHERE id = ?", (run,)).fetchone():
                continue  # the segmentation was deleted here
            for row in self._rows(self.source, "seg_mask_revisions", "seg_quality_run_id = ? ORDER BY revision", (run,)):
                key, sha = _key("seg_mask_revisions", row), content_sha256("seg_mask_revisions", row)
                here = self._here("seg_mask_revisions", row)
                if here is None:
                    self._insert("seg_mask_revisions", row)
                    masks = self.source.execute(
                        "SELECT seg_quality_run_id, shot_video_id, frame_idx, revision, mask_blob FROM seg_masks "
                        "WHERE seg_quality_run_id = ? AND revision = ?", (run, row["revision"]))
                    self._count(self.merge.added, "seg_masks", self.session.executemany(
                        "INSERT INTO seg_masks (seg_quality_run_id, shot_video_id, frame_idx, revision, mask_blob) "
                        "VALUES (?, ?, ?, ?, ?)", map(tuple, masks)).rowcount)
                elif content_sha256("seg_mask_revisions", here) != sha:
                    if self.common.get(("seg_mask_revisions", key), (0, None))[1] != sha:
                        self._list("seg_mask_revisions", key, f"segmentation masks {run[:8]}: edited on both computers; "
                                   "the masks here stay")
                        self.received.append(("seg_mask_revisions", key, sha))
                    break
                self.received.append(("seg_mask_revisions", key, sha))

    def _files(self):
        """Point the videos to files that exist, and check the content of those that just arrived."""
        for row in self._rows(self.source, "capture_videos"):
            self.merge.known_videos.add(row["id"])
            self.merge.known_files.add(Path(self._path(row["file_path"])).resolve())
            here = self._here("capture_videos", row)
            if here is None:
                continue
            path = Path(self._path(row["file_path"]))
            moved = not Path(here["file_path"]).is_file() and path.is_file()
            if moved:
                self.session.execute("UPDATE capture_videos SET file_path = ? WHERE id = ?", (path.as_posix(), row["id"]))
            else:
                path = Path(here["file_path"])
            if not path.is_file():
                self.merge.missing_videos.append(f"{path} is not there")
                continue
            again = here["verify_status"] == "unreadable"
            if not (moved or again or ("capture_videos", row["id"]) in self.new) or not row["sha256"]:
                continue
            if row["id"] not in self.intact:
                self.progress(f"checking {path}")
                self.intact[row["id"]] = verified_sha256(path, row["sha256"]) == row["sha256"]
            if not self.intact[row["id"]]:
                status, notes = "unreadable", DAMAGED
                self.merge.missing_videos.append(f"{path} is damaged or incomplete: {notes}")
            else:
                status, notes = row["verify_status"], row["verify_notes"]
            self.session.execute("UPDATE capture_videos SET verify_status = ?, verify_notes = ? WHERE id = ?",
                                 (status, notes, row["id"]))

    def _indexes(self):
        """Add the frame lists of the videos, so that no video has to be decoded again for them."""
        videos = [r["id"] for r in self._rows(self.source, "capture_videos") if self._here("capture_videos", r)]
        try:
            with self._step():
                indexes = [replace(b, stored=replace(b.stored, location=replace(
                    b.stored.location, path=self._path(b.stored.location.path))))
                    for b in read_bound_indexes(self.source, videos)]
                for table, count in copy_indexes(self.session, indexes).items():
                    self._count(self.merge.added, table, count)
        except ValueError as exc:  # they can be built from the videos
            self._list("capture_video_indexes", "", f"frame lists of the videos not taken: {exc}")

    def _analyses(self, conn):
        """The capture's wand analyses: config id -> (manifest, qualification); a damaged one has empty ones."""
        def document(text):
            try:
                return dict(json.loads(text))
            except (ValueError, TypeError):
                return {}

        return {config: (document(manifest), document(qualification)) for config, manifest, qualification in
                conn.execute("SELECT a.sync_config_id, a.manifest_json, a.qualification_json FROM sync_wand_analyses a "
                             "JOIN sync_configs c ON c.id = a.sync_config_id WHERE c.shot_id = ? ORDER BY a.rowid",
                             (self.merge.capture_id,)).fetchall()}

    def _timings(self):
        """Bind the timings that arrived to the videos and lenses here, again when those changed."""
        self.merge.known_timings = {m.get("candidate_id") for m, _ in self._analyses(self.source).values()}
        configs = self.new_timings
        if self.videos_changed:
            configs = [c for c, (m, _) in self._analyses(self.session).items() if "carried" in m or c in configs]
        for config in configs:
            try:
                with self._step():
                    adopt_wand_analysis(self.session, config, self.folder)
            except (ValueError, KeyError, TypeError) as exc:
                self._list("sync_wand_analyses", config, f"timing {config[:12]} cannot be used here: {exc}")

    def _selection(self):
        """Choose the capture's timing: a person's choice comes along, else one that needs no decision is taken
        when there is none, or an older automatic selection that the folder's covers. A person's choice here is replaced only if it is still the one that came from there."""
        capture = self.merge.capture_id
        theirs = next(iter(self._rows(self.source, "capture_sync_selections")), None)
        here = next(iter(self._rows(self.session, "capture_sync_selections", "capture_id = ?", (capture,))), None)
        stored = {config: q for config, (_, q) in self._analyses(self.session).items()}
        common = self.common.get(("capture_sync_selections", capture), (0, None))[1]
        by_person = theirs is not None and theirs["selected_by"] == "manual"
        chosen, selected_by = None, "import"
        if theirs is not None:
            sha = hashlib.sha256(theirs["sync_config_id"].encode()).hexdigest()
            self.received.append(("capture_sync_selections", capture, sha))
            differs = here is not None and here["sync_config_id"] != theirs["sync_config_id"]
            if here is None and sha == common:
                return  # it was cleared here
            if by_person and (here is None or (differs and sha != common)):
                ours = here and hashlib.sha256(here["sync_config_id"].encode()).hexdigest()
                if here is None or here["selected_by"] != "manual" or ours == common or self._named(capture) \
                        or "all" in self.use_folder:
                    chosen, selected_by = theirs["sync_config_id"], "manual"
                else:
                    self._list("capture_sync_selections", capture, f"selected timing: another one was selected in the "
                               f"folder ({theirs['sync_config_id'][:12]}); the one here stays", True)
        first = theirs["sync_config_id"] if theirs else None
        ready = [c for c in stored if selects_itself(stored[c])]
        if chosen is None and here is None:
            chosen = first if first in ready else next(iter(ready), None)
        elif chosen is None and here["selected_by"] != "manual" and first in ready \
                and _supersedes(self.session, capture, first, here["sync_config_id"]):
            chosen = first
        if chosen in stored:
            try:
                load_wand_analysis(self.session, chosen)
            except ValueError:
                return  # listed by _timings
            self._count(self.merge.added if here is None else self.merge.updated, "capture_sync_selections")
            self.session.execute(
                "INSERT INTO capture_sync_selections (capture_id, sync_config_id, selected_by) VALUES (?, ?, ?) "
                "ON CONFLICT (capture_id) DO UPDATE SET sync_config_id = excluded.sync_config_id, "
                "selected_by = excluded.selected_by", (capture, chosen, selected_by))
            self.merge.selected_timing = chosen
