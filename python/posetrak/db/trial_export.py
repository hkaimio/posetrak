# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""trial_export.py — Export and import trial data between posetrak session databases.

All reads from the source DB use a read-only URI connection so corrupted or
foreign DBs are opened without triggering Python-side migrations.  Which rows
belong to a transfer is defined once, in ``transfer_plan``.  Captures without
policy timing are copied table by table: other schema versions are copied by the
columns both sides have, unreadable tables can be left out with ``skip_tables``,
and whatever the result lacks is listed.  Policy transfers use strict dependency
validation.  Either way each destination is written in one transaction.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from .video_indexes import index_row_counts


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class ExportScope(Enum):
    CAPTURE_ONLY   = "capture-only"
    TRIAL_ONLY     = "trial-only"
    DETECTION_ONLY = "detection-only"
    FULL           = "full"


@dataclass
class AnchorSpec:
    trial_ids:        list[str] = field(default_factory=list)
    capture_ids:      list[str] = field(default_factory=list)
    detection_ids:    list[str] = field(default_factory=list)
    tracking_run_ids: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any([
            self.trial_ids,
            self.capture_ids,
            self.detection_ids,
            self.tracking_run_ids,
        ])


@dataclass
class TableResult:
    table: str
    rows_copied: int
    error: str | None = None


@dataclass
class ExportResult:
    anchor: AnchorSpec
    tables: list[TableResult] = field(default_factory=list)
    # What the destination lacks or keeps its own version of, as sentences.
    notes: list[str] = field(default_factory=list)
    differences: list = field(default_factory=list)  # an import's capture_db.Difference list

    @property
    def success(self) -> bool:
        return all(t.error is None for t in self.tables)

    @property
    def total_rows(self) -> int:
        return sum(t.rows_copied for t in self.tables)


# ---------------------------------------------------------------------------
# Internal: plan (set of IDs to copy per table)
# ---------------------------------------------------------------------------


@dataclass
class _Plan:
    # Registry tables
    camera_model_ids:    set[str] = field(default_factory=set)
    camera_mode_ids:     set[str] = field(default_factory=set)
    camera_instance_ids: set[str] = field(default_factory=set)
    intrinsics_ids:      set[str] = field(default_factory=set)
    skeleton_ids:        set[str] = field(default_factory=set)
    config_ids:          set[str] = field(default_factory=set)
    # Session tables
    session_ids:         set[str] = field(default_factory=set)
    extrinsic_cal_ids:   set[str] = field(default_factory=set)
    capture_ids:         set[str] = field(default_factory=set)
    sync_config_ids:     set[str] = field(default_factory=set)
    sync_anchor_ids:     set[str] = field(default_factory=set)
    trial_ids:           set[str] = field(default_factory=set)
    detection_run_ids:   set[str] = field(default_factory=set)
    seg_quality_ids:     set[str] = field(default_factory=set)
    sequence_ids:        set[str] = field(default_factory=set)
    tracking_run_ids:    set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------
# Internal: low-level copy helpers
# ---------------------------------------------------------------------------


def _ph(n: int) -> str:
    return ", ".join(["?"] * n)


def _read(
    conn: sqlite3.Connection,
    table: str,
    sql: str,
    ids: set[str],
    skip: frozenset[str],
) -> list[sqlite3.Row]:
    """Rows of ``sql``, whose ``{ids}`` marks the placeholders.

    A table or column the source's schema lacks, or an unreadable table that is
    skipped, gives no rows.
    """
    try:
        return conn.execute(sql.format(ids=_ph(len(ids))), list(ids)).fetchall()
    except sqlite3.DatabaseError as exc:
        if table in skip or str(exc).startswith("no such"):
            return []
        from .transfer_plan import TransferError

        raise TransferError(
            f"Cannot read {table}: {exc}. Nothing was written. "
            f"--skip-tables {table} leaves it out.",
            code="unreadable", table=table,
        ) from exc


def _fetch_col(
    conn: sqlite3.Connection,
    table: str,
    col: str,
    where_col: str,
    where_ids: set[str],
    skip: frozenset[str],
) -> set[str]:
    """Return {row[col] for row in table WHERE where_col IN where_ids}."""
    if not where_ids:
        return set()
    sql = f"SELECT {col} FROM {table} WHERE {where_col} IN ({{ids}})"
    return {r[0] for r in _read(conn, table, sql, where_ids, skip) if r[0] is not None}


# ---------------------------------------------------------------------------
# Internal: dependency resolution
# ---------------------------------------------------------------------------


def _resolve_plan(
    src: sqlite3.Connection,
    anchor: AnchorSpec,
    scope: ExportScope,
    skip: frozenset[str],
) -> _Plan:
    p = _Plan()

    # Seed from anchor
    p.trial_ids         = set(anchor.trial_ids)
    p.capture_ids       = set(anchor.capture_ids)
    p.detection_run_ids = set(anchor.detection_ids)
    p.tracking_run_ids  = set(anchor.tracking_run_ids)

    # Empty anchor = export everything: also the calibrations that no capture or run refers to
    if anchor.is_empty():
        for table, ids in (("captures", p.capture_ids), ("trials", p.trial_ids),
                           ("detection_runs", p.detection_run_ids),
                           ("tracking_runs", p.tracking_run_ids),
                           ("mocap_sessions", p.session_ids),
                           ("extrinsic_calibrations", p.extrinsic_cal_ids)):
            ids |= {r[0] for r in _read(src, table, f"SELECT id FROM {table}", set(), skip)}

    # ── Phase 1: Walk DOWN from captures/trials based on scope ──────────────

    if scope != ExportScope.CAPTURE_ONLY:
        p.trial_ids |= _fetch_col(src, "trials", "id", "capture_id", p.capture_ids, skip)

    if scope in (ExportScope.DETECTION_ONLY, ExportScope.FULL):
        p.detection_run_ids |= _fetch_col(src, "detection_runs", "id", "shot_id",   p.capture_ids, skip)
        p.detection_run_ids |= _fetch_col(src, "detection_runs", "id", "trial_id",  p.trial_ids, skip)
        p.sequence_ids      |= _fetch_col(src, "pose_observation_sequences", "id", "detection_run_id", p.detection_run_ids, skip)
        p.sequence_ids      |= _fetch_col(src, "pose_observation_sequences", "id", "shot_id", p.capture_ids, skip)

    if scope == ExportScope.FULL:
        p.tracking_run_ids |= _fetch_col(src, "tracking_runs", "id", "observation_sequence_id", p.sequence_ids, skip)

    # ── Phase 2: Walk UP from all collected items ───────────────────────────

    # tracking_runs → sequences, configs, skeletons, extrinsics, sync
    if p.tracking_run_ids:
        for row in _read(src, "tracking_runs",
            "SELECT observation_sequence_id, tracker_config_id, skeleton_id, extrinsic_calibration_id, sync_config_id "
            "FROM tracking_runs WHERE id IN ({ids})",
            p.tracking_run_ids, skip,
        ):
            p.sequence_ids.add(row[0])
            if row[1]: p.config_ids.add(row[1])
            if row[2]: p.skeleton_ids.add(row[2])
            if row[3]: p.extrinsic_cal_ids.add(row[3])
            if row[4]: p.sync_config_ids.add(row[4])

    # sequences → captures, detection_runs, sync_configs
    if p.sequence_ids:
        for row in _read(src, "pose_observation_sequences",
            "SELECT shot_id, detection_run_id, sync_config_id "
            "FROM pose_observation_sequences WHERE id IN ({ids})",
            p.sequence_ids, skip,
        ):
            p.capture_ids.add(row[0])
            if row[1]:
                p.detection_run_ids.add(row[1])
            if row[2]: p.sync_config_ids.add(row[2])

    # detection_runs → captures, sync_configs, trials
    if p.detection_run_ids:
        for row in _read(src, "detection_runs",
            "SELECT shot_id, sync_config_id, trial_id "
            "FROM detection_runs WHERE id IN ({ids})",
            p.detection_run_ids, skip,
        ):
            p.capture_ids.add(row[0])
            if row[1]: p.sync_config_ids.add(row[1])
            if row[2] and scope != ExportScope.CAPTURE_ONLY:
                p.trial_ids.add(row[2])

    # trials → captures
    if p.trial_ids:
        p.capture_ids |= _fetch_col(src, "trials", "capture_id", "id", p.trial_ids, skip)

    # captures → sessions, extrinsics
    if p.capture_ids:
        for row in _read(src, "captures",
            "SELECT session_id, extrinsic_calibration_id "
            "FROM captures WHERE id IN ({ids})",
            p.capture_ids, skip,
        ):
            p.session_ids.add(row[0])
            if row[1]: p.extrinsic_cal_ids.add(row[1])

    # captures → sync_configs, sync_anchors
    p.sync_config_ids |= _fetch_col(src, "sync_configs", "id", "shot_id", p.capture_ids, skip)
    p.sync_anchor_ids |= _fetch_col(src, "sync_anchors", "id", "shot_id", p.capture_ids, skip)

    # captures → videos → cameras
    if p.capture_ids:
        for row in _read(src, "capture_videos",
            "SELECT camera_instance_id, camera_mode_id, intrinsics_calibration_id "
            "FROM capture_videos WHERE shot_id IN ({ids})",
            p.capture_ids, skip,
        ):
            p.camera_instance_ids.add(row[0])
            if row[1]: p.camera_mode_ids.add(row[1])
            if row[2]: p.intrinsics_ids.add(row[2])

    # cameras → models
    p.camera_model_ids |= _fetch_col(src, "camera_instances", "camera_model_id", "id", p.camera_instance_ids, skip)
    p.camera_model_ids |= _fetch_col(src, "camera_modes",     "camera_model_id", "id", p.camera_mode_ids, skip)

    # seg_quality_runs is capture-scoped (shot_id/trial_id of its own, see
    # docs/roadmap/features/segmentation-reuse/segmentation-reuse-design.md),
    # not tied to any one detection run -- fetched by shot_id once
    # p.capture_ids is fully settled (every walk-up/walk-down pass above
    # may still add captures), not tied to `scope`, since a segmentation
    # can exist -- and be worth exporting -- before any detection run does.
    p.seg_quality_ids |= _fetch_col(src, "seg_quality_runs", "id", "shot_id", p.capture_ids, skip)

    return p


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def open_source_readonly(path: Path) -> sqlite3.Connection:
    """Open *path* read-only via URI; no migration code is called."""
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def export_trials(
    src: sqlite3.Connection,
    dst: sqlite3.Connection | None,
    anchor: AnchorSpec,
    *,
    scope: ExportScope,
    include_cache: bool = False,
    skip_tables: set[str] = frozenset(),
    on_progress: Callable[[str], None] | None = None,
    dry_run: bool = False,
) -> ExportResult:
    """Copy rows matching *anchor* from *src* into *dst* at the given *scope*.

    When ``dry_run=True``, *dst* may be ``None``; rows are counted from the
    source but nothing is written.  Otherwise *dst* must already have the
    session schema applied (use ``create_session()`` or ``open_session()``).
    """
    plan = prepare_transfer(src, anchor, scope, skip_tables=skip_tables, include_cache=include_cache)
    if plan.table_copy:
        return _copy_table_plan(src, dst, plan, anchor, dry_run=dry_run, on_progress=on_progress)
    return _copy_policy_plan(dst, plan, anchor, dry_run=dry_run, on_progress=on_progress)


def import_trials(
    src: sqlite3.Connection,
    dst_session: sqlite3.Connection,
    dst_registry: sqlite3.Connection | None = None,
    anchor: AnchorSpec | None = None,
    *,
    skip_tables: set[str] = frozenset(),
    use_source: Collection[str] = (),
    dry_run: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> ExportResult:
    """Import what is new in *src* (a previously exported session DB) into *dst_session*.

    An item that is here already stays as it is; see :func:`~posetrak.db.transfer_writer.import_new`.

    If *dst_registry* is also provided, the camera/skeleton/config registry
    tables are mirrored there as well.

    *use_source* names listed differences for which the source's version is taken.
    When *dry_run* is ``True``, the import is made and undone, so that the result is
    that of the real one; without a *dst_session* the rows are only counted.
    """
    if anchor is None:
        anchor = AnchorSpec()

    plan = prepare_transfer(src, anchor, ExportScope.FULL, skip_tables=skip_tables)
    def write(rows, session=dst_session, **options):
        if plan.table_copy:
            return _copy_table_plan(src, session, rows, anchor, on_progress=on_progress, **options)
        return _copy_policy_plan(session, rows, anchor, on_progress=on_progress, **options)

    if dst_session is None:
        return write(plan, dry_run=dry_run, dst_registry=dst_registry)
    from .transfer_writer import import_new

    if dry_run and dst_registry is not None:  # refused here if the registry refuses it
        write(plan, None, dry_run=True, dst_registry=dst_registry)
    result, differences = import_new(
        dst_session, src, plan, use_source=use_source, dry_run=dry_run,
        write=lambda new: write(new, dst_registry=None if dry_run else dst_registry, mirror=plan))
    result.differences = differences
    return result


def _copy_table_plan(src, dst, plan, anchor, *, dry_run=False, dst_registry=None, mirror=None, on_progress=None):
    """Write the session, then the registry on its own connection from *mirror*, or else from the plan."""
    from .transfer_plan import TransferError
    from .transfer_writer import copy_tables

    if dst is None and not dry_run:
        raise TransferError("A destination connection is required", code="missing_destination")
    result = ExportResult(anchor, notes=list(plan.notes))

    def write(connection, registry):
        report = copy_tables(connection, src, mirror if registry and mirror else plan, registry=registry,
                             dry_run=dry_run, on_progress=on_progress)
        result.tables += [TableResult(c.table, c.rows) for c in report.counts]
        result.tables += [TableResult(table, 0, reason) for table, reason in report.errors]
        result.notes += [f"registry: {note}" if registry else note for note in report.notes]

    write(dst, False)
    if dst_registry is not None:
        if on_progress:
            on_progress("Registry sync:")
        try:
            write(dst_registry, True)
        except TransferError as error:
            raise TransferError(
                f"Nothing was written, as the registry mirror failed: {error}",
                code="registry_failed", table=error.table,
            ) from error
    return result


def _snapshot_rows(src, table, predicate="1", values=(), columns=None):
    """Copy-storage boundary, including anchors; never interprets their timing."""
    if not table.replace("_", "").isalnum():
        raise ValueError("Invalid storage table")
    if columns and any(not c.replace("_", "").isalnum() for c in columns):
        raise ValueError("Invalid storage column")
    projection = ",".join(f'"{c}"' for c in columns) if columns else "*"
    return tuple(tuple(r) for r in src.execute(f'SELECT {projection} FROM "{table}" WHERE {predicate}', values))


def prepare_transfer(src, anchor, scope, *, skip_tables=frozenset(), include_cache=False):
    """Return the owned plan of a transfer: a policy plan, or else a table copy."""
    policy = prepare_policy_transfer(src, anchor, scope, skip_tables=skip_tables,
                                     include_cache=include_cache)
    if policy is not None:
        return policy
    from .transfer_plan import build_plan

    selection = _resolve_plan(src, anchor, scope, frozenset(skip_tables))
    fields = [("captures", "capture_ids")]
    if anchor.is_empty():
        fields += [("mocap_sessions", "session_ids"), ("extrinsic_calibrations", "extrinsic_cal_ids")]
    if scope != ExportScope.CAPTURE_ONLY:
        fields.append(("trials", "trial_ids"))
    if scope in (ExportScope.DETECTION_ONLY, ExportScope.FULL):
        fields += [("detection_runs", "detection_run_ids"), ("seg_quality_runs", "seg_quality_ids"),
                   ("pose_observation_sequences", "sequence_ids")]
    if scope == ExportScope.FULL:
        fields.append(("tracking_runs", "tracking_run_ids"))
    return build_plan(src, _roots(selection, fields), scope.value, skip_tables=skip_tables,
                      include_cache=include_cache, table_copy=True)


def _roots(selection, fields):
    from .transfer_plan import RootSelection

    return tuple(RootSelection(table, tuple(sorted(getattr(selection, name))))
                 for table, name in fields)


def prepare_policy_transfer(src, anchor, scope, *, skip_tables=frozenset(), include_cache=False):
    """Return an owned policy plan, or None if no selected capture has policy timing."""
    from .sync_repository import PolicyConfig, SyncConfigRepository
    from .transfer_plan import TransferError, build_plan, _load_config

    selection = _resolve_plan(src, anchor, scope, frozenset(skip_tables))
    repository = SyncConfigRepository(src)
    try:
        policies = [_load_config(repository,key) for key in sorted(selection.sync_config_ids)]
    except (ValueError, sqlite3.DatabaseError) as error:
        raise TransferError(f"Invalid policy transfer dependency: {error}") from error
    if not any(isinstance(value, PolicyConfig) for value in policies):
        return None
    roots = _roots(selection, (
        ("camera_models", "camera_model_ids"), ("camera_modes", "camera_mode_ids"),
        ("camera_instances", "camera_instance_ids"), ("intrinsics_calibrations", "intrinsics_ids"),
        ("skeletons", "skeleton_ids"), ("tracker_configs", "config_ids"),
        ("mocap_sessions", "session_ids"), ("extrinsic_calibrations", "extrinsic_cal_ids"),
        ("captures", "capture_ids"), ("sync_configs", "sync_config_ids"),
        ("sync_anchors", "sync_anchor_ids"), ("trials", "trial_ids"),
        ("detection_runs", "detection_run_ids"), ("seg_quality_runs", "seg_quality_ids"),
        ("pose_observation_sequences", "sequence_ids"), ("tracking_runs", "tracking_run_ids"),
    ))
    return build_plan(src, roots, scope.value, skip_tables=skip_tables, include_cache=include_cache)


def _copy_policy_plan(dst, plan, anchor, *, dry_run=False, dst_registry=None, mirror=None, on_progress=None):
    """Session atomicity; an optional registry mirror (of *mirror*, or else the plan) commits on its own connection."""
    from .transfer_plan import REGISTRY_TABLES, TransferError, validate_destination
    from .registry_items import follow_plan
    from .transfer_writer import execute_plan

    if dst is None and not dry_run:
        raise TransferError("A destination connection is required", code="missing_destination")
    if dst is not None:
        validate_destination(dst, plan)
        if dst.execute("PRAGMA foreign_key_check").fetchone():
            raise TransferError("Destination has foreign-key violations", code="foreign_key_violation")
    if dst_registry is not None:
        from .db import REGISTRY_SCHEMA_VERSION
        if dst_registry.execute("PRAGMA user_version").fetchone()[0] != REGISTRY_SCHEMA_VERSION:
            raise TransferError("Unsupported registry schema version", code="schema_mismatch")
        if dst_registry is dst:
            raise TransferError("Registry mirror requires a separate connection", code="invalid_destination")
        if dst_registry.in_transaction:
            raise TransferError("Registry mirror requires an idle connection", code="invalid_transaction")
        session_path = dst.execute("PRAGMA database_list").fetchone()[2] if dst is not None else ""
        registry_path = dst_registry.execute("PRAGMA database_list").fetchone()[2]
        if session_path and session_path == registry_path:
            raise TransferError("Registry mirror must use a different database", code="invalid_destination")
        registry_plan = follow_plan(dst_registry, mirror or plan)
        validate_destination(dst_registry, registry_plan, registry=True)
        if dst_registry.execute("PRAGMA foreign_key_check").fetchone():
            raise TransferError("Registry has foreign-key violations", code="foreign_key_violation")
    counts = tuple((batch.table, len(batch.rows)) for batch in plan.tables)
    if plan.video_indexes:
        counts += tuple(index_row_counts(plan.video_indexes).items())
    if dry_run:
        if dst is not None:
            execute_plan(dst, plan, dry_run=True, on_progress=on_progress)
        elif on_progress:
            for table, rows in counts: on_progress(f"  {table}: {rows} rows (planned)")
        if dst_registry is not None:
            execute_plan(dst_registry, registry_plan, dry_run=True, registry=True)
        mirrored = tuple((b.table,len(b.rows)) for b in plan.tables if b.table in REGISTRY_TABLES) if dst_registry is not None else ()
        return ExportResult(anchor, [TableResult(table, rows) for table,rows in counts+mirrored],
                            list(plan.notes))
    if dst_registry is not None:
        execute_plan(dst_registry, registry_plan, registry=True)
    try:
        execute_plan(dst, plan, on_progress=on_progress)
    except TransferError as error:
        if dst_registry is not None:
            raise TransferError(
                f"Registry mirror committed independently; session transfer rolled back: {error}",
                code="registry_committed_session_failed", table=error.table, key=error.key,
            ) from error
        raise
    mirrored = tuple((b.table,len(b.rows)) for b in plan.tables if b.table in REGISTRY_TABLES) if dst_registry is not None else ()
    return ExportResult(anchor, [TableResult(table, rows) for table,rows in counts+mirrored],
                        list(plan.notes))
