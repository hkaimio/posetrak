# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Schema-driven transfer inventory, not a general SQL/comment parser.

SQLite supplies tables, columns and declared FKs. The line-oriented schema
comment scan recognizes qualified/bare SQL table references beside columns and
named header comments. New SQL formatting/reference conventions need a parser
test; this does not infer IDs hidden inside arbitrary JSON or application code.
A JSON column whose ids the transfer follows (JSON_PARENTS) counts as classified.
Exceptions are exact names with reasons, never wildcard table/column patterns.
"""

from pathlib import Path
import re

import pytest

from posetrak.db.deletion import RULES, _Delete
from posetrak.db.transfer_plan import CHILDREN, JSON_PARENTS, REGISTRY_TABLES, SOFT_PARENTS

SQL_DIR = Path(__file__).resolve().parents[2] / "posetrak/db/sql"

# Exceptions to automatic table classification: reasons state whether rows are
# intentionally omitted or selected by an explicit, non-FK production path.
TABLE_EXCEPTIONS = {
    "trial_sync_config_pointers": "The destination must explicitly select its effective config.",
    "capture_sync_selections": "Active destination selection requires explicit current source/artifact revalidation; imports do not select.",
    "control_endpoints": "Machine-local device transports are not portable trial inputs.",
    "settings": "Local preferences are excluded; capture/trial default configurations are explicit dependencies.",
    "capture_folder_writes": "The state of a file on this computer.",
    "run_progress": "Live worker heartbeats are process-local scratch, not portable run state.",
    "frame_cache_entries": "Optional image-cache rows are selected only by include_cache.",
    "session_cameras": "Membership is selected by the session/camera intersection in build_plan.",
    "sync_index_translations": "Qualified translations are selected through typed policy ledgers, not SQL FKs.",
    "camera_mode_readouts": "A machine's readout setting; stored timings keep their own, and a mode copied from the registry brings it.",
    **{table: "Index rows of the transferred capture videos are merged by content (copy_indexes)."
       for table in ("video_source_assets", "video_source_locations", "video_stream_indexes",
                     "video_index_frames", "capture_video_indexes")},
}

OMITTED_TABLES = frozenset({"capture_folder_writes", "trial_sync_config_pointers", "control_endpoints", "settings", "run_progress", "capture_sync_selections",
                            "camera_mode_readouts"})

COLUMN_EXCEPTIONS = {
    ("camera_mode_readouts", "sync_config_id"): "Provenance of a readout, possibly of another session; the table is not transferred.",
    ("camera_timings", "camera_mode_id"): "What the camera was timed with; a record, not followed.",
    ("camera_timings", "intrinsics_calibration_id"): "What the camera was timed with; a record, not followed.",
    ("capture_import_rows", "source_session_id"): "The session on another computer that the capture came from.",
    ("capture_folder_writes", "file_id"): "The name of a file, not a row ID.",
    ("capture_folder_writes", "writing_id"): "The name of a file, not a row ID.",
    ("capture_bookmarks", "topic_id"): "A topic slug within the plan's content_json, not a row ID.",
    ("capture_plans", "derived_from"): "Provenance of an edited plan, not followed: the plan it was edited from need not travel.",
    ("capture_persons", "default_calibration_id"): "Back-reference to a result that travels with its trial.",
    ("capture_objects", "default_calibration_id"): "Back-reference to a result that travels with its trial.",
    ("subject_calibrations", "parent_id"): "A result of the same trial, copied with it.",
    ("subject_calibrations", "source_calibration_id"): "Provenance, possibly of another session; not followed.",
    ("extrinsic_calibrations", "method"): "Names the table that records a refinement, not a row.",
    ("extrinsic_refinements", "inputs_json"): "Provenance only: the fitted runs need not travel with the calibration.",
    ("extrinsic_refinements", "residuals_json"): "Held-out run ids are provenance only, not followed.",
    ("camera_recordings", "index_space_id"): "Immutable complete-file recording map digest validated by RecordingRepository, not a separate relational owner.",
    ("detection_video_spaces", "image_transform_id"): "Native image-view transform fingerprint, validated by the producer repository, not a relational row key.",
    ("video_stream_indexes", "ledger_id"): "Content identity of the equivalent time map ledger, which need not exist.",
    ("video_stream_indexes", "transform_id"): "Native image-view name, not a relational row key.",
    (
        "capture_subjects",
        "id",
    ): "Polymorphic person/object identity; capture-owned parents and tombstones are copied together.",
    (
        "extrinsic_calibrations",
        "source_capture_id",
    ): "Provenance only, not followed: the stored label names the capture where it is absent.",
    (
        "extrinsic_calibrations",
        "source_capture_label",
    ): "Label snapshot that names the source capture where it is absent.",
    (
        "detection_keypoints",
        "noise_scale",
    ): "Scalar crop/noise factor used to produce observations, not an observation row ID.",
    (
        "detection_keypoints",
        "track_id",
    ): "Detector-local integer track key, not person_tracks.id.",
    (
        "detection_track_assignments",
        "track_id",
    ): "Detector-local track integer or segmentation mask label, not a global row ID.",
    (
        "dot_assignment_edits",
        "tracklet_id",
    ): "Detection-run/camera-local candidate tracklet, copied with its detection owner.",
    (
        "dot_flag_dismissals",
        "tracklet_id",
    ): "Detection-run/camera-local candidate tracklet, copied with its detection owner.",
    (
        "dot_assignment_proposals",
        "tracklet_id",
    ): "Detection-run/camera-local candidate tracklet, not a global row ID.",
    (
        "dot_review_ranges",
        "shown_proposal_set",
    ): "dot_assignment_proposals.proposal_set, a group of rows copied with their detection run.",
    (
        "frame_cache_entries",
        "track_id",
    ): "Local crop track key with -1 for non-person cache entries.",
    (
        "keypoint_obs_quality",
        "track_id",
    ): "Segmentation-local track/mask label, not person_tracks.id.",
    (
        "person_detections",
        "track_id",
    ): "Detector-local track integer scoped by run and video.",
    (
        "person_tracks",
        "track_id",
    ): "Local track number; this table's global row identity is id.",
    (
        "pose_observation_edits",
        "kp_blob",
    ): "Packed edited keypoint values aligned to a sequence layout, not row identities.",
    (
        "pose_observations",
        "source",
    ): "Observation-layout enum corresponding to detector region names, not a detection row key.",
    (
        "seg_masks",
        "revision",
    ): "Revision ordinal scoped by segmentation run; mask and revision collections copy together.",
    (
        "pose_observations",
        "person_id",
    ): "Sequence-local subject index; sequence_persons is copied through its sequence.",
    (
        "pose_sequence_keypoints",
        "obs_source",
    ): "Observation-source enum/layout discriminator, not an observation row key.",
    (
        "run_progress",
        "run_id",
    ): "Polymorphic live tracking/detection job ID in the excluded heartbeat table.",
    (
        "scene_marker_bodies",
        "marker_id",
    ): "Fiducial dictionary tag label, not a registry row identity.",
    (
        "sequence_persons",
        "person_id",
    ): "Sequence-local subject index, not capture_persons.id.",
    (
        "sync_clock_models",
        "model_id",
    ): "Clock key local to one configuration/video outcome.",
    (
        "sync_map_policies",
        "schema_id",
    ): "Wire schema/version identifier, not a database row key.",
    (
        "sync_observation_spaces",
        "index_space_id",
    ): "Canonical-or-translated space ID resolved and copied through typed ledger validation.",
    (
        "sync_points",
        "camera_instance_id",
    ): "Legacy camera-or-video alias; anchors copy opaquely without reinterpreting that historical field.",
    (
        "sync_time_intervals",
        "model_id",
    ): "Composite video/configuration clock reference; all models copy by config and repository validation checks it.",
    (
        "dot_assignment_edits",
        "carried_from_id",
    ): "Provenance of a carried decision: an edit of another detection run, which may be removed or not copied.",
    **{("marker_placement_sets", column):
       "Provenance of a placement set, not followed: it is carried when the scope holds the row."
       for column in ("parent_id", "pose_run_id", "detection_run_id", "seg_quality_run_id")},
    ("marker_fit_inputs", "detection_run_id"):
        "Rows are carried with their detection run as well as their set; they do not pull the run in.",
    ("marker_placement_sets", "truth_id"): "Provenance of a refit, not followed: the set's fit inputs say what it used.",
    **{(table, column): "Provenance of a frozen result, not followed: it is carried when the scope holds the row."
       for table, column in (("dot_truth_sets", "range_id"), ("dot_truth_sets", "proposal_set"),
                             ("dot_scores", "run_id"), ("dot_scores", "proposal_set"),
                             ("dot_scores", "placement_set_id"),
                             ("dot_assignment_proposals", "placement_set_id"))},
    **{(table, column): "Provenance of what a run or pass was given, not followed: it is carried when the scope holds the row."
       for table, column in (("dot_proposal_passes", "placement_set_id"), ("dot_proposal_passes", "pose_run_id"),
                             ("dot_proposal_passes", "seg_quality_run_id"), ("tracking_run_persons", "dot_detection_run_id"),
                             ("tracking_run_persons", "dot_edits_trial_id"), ("tracking_run_persons", "placement_set_id"),
                             ("tracking_dot_rules", "proposal_set"))},
    ("dot_proposal_passes", "proposal_set"): "dot_assignment_proposals.proposal_set, a group of rows copied with their detection run.",
    ("tracking_run_persons", "dot_rules_recorded"): "Flag saying whether tracking_dot_rules is complete, not an identity.",
    ("tracking_dot_rules", "person_id"): "Run-local subject index.",
    ("tracking_dot_rules", "tracklet_id"): "Detection-run/camera-local candidate tracklet, not a global row ID.",
    ("dot_truth_segments", "tracklet_id"): "Detection-run/camera-local candidate tracklet, not a global row ID.",
    ("marker_fit_inputs", "tracklet_id"): "Detection-run/camera-local candidate tracklet, not a global row ID.",
    (
        "tracker_configs",
        "active_joint_groups",
    ): "Skeleton group names controlling stages, not row identities.",
    (
        "tracker_configs",
        "kp_candidates_enabled",
    ): "Behavior flag selecting an observation layout, not a relational key.",
    (
        "tracker_configs",
        "kp_choice_skip_camera_ids",
    ): "Ordered-run integer camera indices, not camera_instances UUIDs.",
    (
        "tracker_configs",
        "velocity_mode_camera_ids",
    ): "Ordered-run integer camera indices, not camera_instances UUIDs.",
    (
        "tracking_assignment_trace",
        "person_id",
    ): "Run-local subject index in trace payloads.",
    (
        "tracking_assignment_trace",
        "tracklet_id",
    ): "Camera/detector-local tracklet index in a copied trace.",
    ("tracking_dot_outcomes", "candidate_row"): "Index into the step's raw candidate list, not a row ID.",
    ("tracking_dot_outcomes", "person_id"): "Run-local subject index, not a subject UUID.",
    ("tracking_dot_outcomes", "tracklet_id"): "Camera/detector-local tracklet index in a copied run.",
    ("tracking_kp_picks", "person_id"): "Run-local subject index, not a subject UUID.",
    (
        "tracking_kp_picks",
        "tracklet_ids",
    ): "Packed local candidate-tracklet indices with sentinel values, not global row IDs.",
    (
        "tracking_kp_picks",
        "video_frames",
    ): "Packed producer frame ordinals, not capture_videos row IDs.",
    ("tracking_obs_results", "person_id"): "Run-local subject index in result blobs.",
    ("tracking_results", "person_id"): "Run-local subject index in numeric results.",
    (
        "tracking_run_persons",
        "person_id",
    ): "Run-local subject index; subject_id provides the relational identity.",
    (
        "tracking_run_stages",
        "person_id",
    ): "Run-local subject index for stage completion.",
    (
        "tracking_runs",
        "active_camera_ids",
    ): "Ordered camera-label array indexing result blobs; camera rows copy through capture and extrinsic links.",
    (
        "tracking_runs",
        "status",
    ): "Run-status enum; mentioning heartbeat cleanup does not make this a run_progress key.",
}

CREATE_TABLE = re.compile(
    r"CREATE TABLE(?: IF NOT EXISTS)? (\w+)\s*\((.*?)^\);", re.M | re.S
)
COLUMN = re.compile(r"\s*(\w+)\s+(?:TEXT|INTEGER|REAL|BLOB|NUMERIC)\b", re.I)


def schemas():
    return tuple(
        (name, (SQL_DIR / name).read_text(encoding="utf-8"))
        for name in ("session_schema.sql", "registry_schema.sql")
    )


def schema_comments(sources):
    docs, registry = {}, set()
    for filename, sql in sources:
        for match in CREATE_TABLE.finditer(sql):
            table = match[1]
            if filename == "registry_schema.sql":
                registry.add(table)
            pending = []
            for line in match[2].splitlines():
                if line.strip().startswith("--"):
                    pending.append(line.strip()[2:].strip())
                    continue
                column = COLUMN.match(line)
                if column:
                    docs[(table, column[1])] = " ".join(
                        pending + [line.partition("--")[2]]
                    )
                if line.strip():
                    pending = []
            # Explicit named header comments also document columns in older tables.
            prefix = sql[: match.start()].splitlines()
            header = []
            for line in reversed(prefix):
                if line.strip() and not line.strip().startswith("--"):
                    break
                header.append(line)
            for line in header:
                named = re.match(r"\s*--\s*(\w+)\s*(?::|--)\s*(.*)", line)
                if named and (table, named[1]) in docs:
                    docs[(table, named[1])] += " " + named[2]
    return docs, registry


def documented_reference(text, names, own_table):
    for table in names:
        name = re.escape(table)
        if re.search(r"\b" + name + r"\s*(?:\.\w+|\(\s*\w+\s*\))", text):
            return True
        if re.search(
            r"\b(?:references?|refer(?:s|ring)? to|foreign key to)\s+(?:registry:\s*)?"
            + name
            + r"\b",
            text,
            re.I,
        ):
            return True
        if (
            table != own_table
            and "_" in table
            and re.search(r"\b" + name + r"\b", text)
        ):
            return True
    return False


def inventory_errors(
    conn,
    *,
    sources=None,
    children=CHILDREN,
    soft=SOFT_PARENTS,
    packed=JSON_PARENTS,
    registry=REGISTRY_TABLES,
):
    docs, declared_registry = schema_comments(
        sources if sources is not None else schemas()
    )
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    columns = {
        t: {r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')} for t in tables
    }
    fks = {t: list(conn.execute(f'PRAGMA foreign_key_list("{t}")')) for t in tables}
    errors = []
    for table in registry - tables:
        errors.append(f"stale registry table: {table}")
    for child, column, parent, pcolumn in children:
        if column not in columns.get(child, set()):
            errors.append(f"stale child link: {child}.{column}")
        if pcolumn not in columns.get(parent, set()):
            errors.append(f"stale child parent: {parent}.{pcolumn}")
    for child, column, parent in soft:
        if column not in columns.get(child, set()):
            errors.append(f"stale soft link: {child}.{column}")
        if "id" not in columns.get(parent, set()):
            errors.append(f"stale soft parent: {parent}.id")
    for child, column, _, parent in packed:
        if column not in columns.get(child, set()):
            errors.append(f"stale JSON link: {child}.{column}")
        if "id" not in columns.get(parent, set()):
            errors.append(f"stale JSON parent: {parent}.id")
    for table, reason in TABLE_EXCEPTIONS.items():
        if table not in tables or not reason.strip() or "\n" in reason:
            errors.append(f"stale/undocumented table exception: {table}")
    for (table, column), reason in COLUMN_EXCEPTIONS.items():
        if (
            column not in columns.get(table, set())
            or not reason.strip()
            or "\n" in reason
        ):
            errors.append(f"stale/undocumented column exception: {table}.{column}")
    for table in declared_registry - registry - TABLE_EXCEPTIONS.keys():
        errors.append(f"unclassified registry table: {table}")
    for table in OMITTED_TABLES - TABLE_EXCEPTIONS.keys():
        errors.append(f"missing exclusion reason: {table}")
    handled = (
        set(registry)
        | {r[0] for r in children}
        | (TABLE_EXCEPTIONS.keys() - OMITTED_TABLES)
    )
    # Parents are classified only when reachable from a handled source; an
    # unhandled new child or self-referencing table cannot classify itself.
    while True:
        parents = {fk[2] for t in handled & tables for fk in fks[t]}
        parents |= {parent for child, _, parent in soft if child in handled}
        parents |= {parent for child, _, _, parent in packed if child in handled}
        if parents <= handled:
            break
        handled |= parents
    for table in tables - handled - OMITTED_TABLES:
        errors.append(f"unclassified table: {table}")
    soft_columns = {(t, c) for t, c, _ in soft} | {(t, c) for t, c, _, _ in packed}
    for table in tables:
        declared = {fk[3] for fk in fks[table]}
        for column in columns[table]:
            if (
                (
                    column.endswith(("_id", "_ids"))
                    or documented_reference(
                        docs.get((table, column), ""), tables, table
                    )
                )
                and column not in declared
                and (table, column) not in soft_columns
                and (table, column) not in COLUMN_EXCEPTIONS
            ):
                errors.append(f"unclassified reference: {table}.{column}")
    return sorted(errors)


def test_session_schema_transfer_inventory_is_complete(session_db):
    assert inventory_errors(session_db) == []


# Deletion rules that need no child link of their own.
WALKED_BY_SCOPE = {"trials", "detection_runs", "pose_observation_sequences", "tracking_runs"}


def test_what_is_deleted_with_an_item_is_transferred_with_it():
    """Deletion and transfer agree on what belongs to an exported item."""
    links = {(child, column, parent) for child, column, parent, _ in CHILDREN}
    owners = ("captures", "trials", "detection_runs", "pose_observation_sequences",
              "tracking_runs", "seg_quality_runs")
    missing = [
        (rule.table, rule.column, owner)
        for owner in owners
        for rule in RULES[owner]
        if isinstance(rule, _Delete)
        and rule.table not in WALKED_BY_SCOPE | TABLE_EXCEPTIONS.keys()
        and (rule.table, rule.column, owner) not in links
    ]
    assert missing == []


@pytest.mark.parametrize(
    "definition",
    [
        "id TEXT PRIMARY KEY",
        "id TEXT PRIMARY KEY, capture_id TEXT REFERENCES captures(id)",
        "id TEXT PRIMARY KEY, parent_id TEXT REFERENCES future_rows(id)",
    ],
)
def test_new_table_requires_classification_even_with_foreign_keys(
    session_db, definition
):
    session_db.execute(f"CREATE TABLE future_rows ({definition})")
    assert "unclassified table: future_rows" in inventory_errors(session_db)


@pytest.mark.parametrize("column", ["future_owner_id", "future_owner_ids"])
def test_new_identifier_column_names_the_gap(session_db, column):
    session_db.execute(f"ALTER TABLE captures ADD COLUMN {column} TEXT")
    assert f"unclassified reference: captures.{column}" in inventory_errors(session_db)


@pytest.mark.parametrize("reference", ["skeletons(id)", "captures.id"])
def test_documented_reference_without_identifier_suffix_is_checked(
    session_db, reference
):
    session_db.execute("ALTER TABLE captures ADD COLUMN chosen TEXT")
    extra = f"CREATE TABLE captures (\n chosen TEXT -- references {reference}\n);"
    assert "unclassified reference: captures.chosen" in inventory_errors(
        session_db, sources=schemas() + (("injected.sql", extra),)
    )


def test_new_registry_table_requires_mirror_classification(session_db):
    session_db.execute("CREATE TABLE future_registry (id TEXT PRIMARY KEY)")
    extra = "\nCREATE TABLE future_registry (\n id TEXT PRIMARY KEY\n);"
    sources = tuple(
        (name, text + extra if name == "registry_schema.sql" else text)
        for name, text in schemas()
    )
    assert "unclassified registry table: future_registry" in inventory_errors(
        session_db, sources=sources
    )


def test_new_declared_parent_is_automatically_copied(session_db):
    session_db.execute("CREATE TABLE future_parent (id TEXT PRIMARY KEY)")
    session_db.execute(
        "ALTER TABLE captures ADD COLUMN future_parent_id TEXT REFERENCES future_parent(id)"
    )
    assert inventory_errors(session_db) == []


def test_removing_a_known_soft_link_is_detected(session_db):
    soft = tuple(
        r for r in SOFT_PARENTS if r[:2] != ("captures", "default_tracker_config_id")
    )
    assert (
        "unclassified reference: captures.default_tracker_config_id"
        in inventory_errors(session_db, soft=soft)
    )


def test_removing_the_json_links_is_detected(session_db):
    assert (
        "unclassified reference: wand_extrinsic_candidates.diagnostics_json"
        in inventory_errors(session_db, packed=())
    )


@pytest.mark.parametrize("linked", [False, True])
def test_optional_cache_provenance_follows_real_run_and_ignores_empty_sentinel(
    tmp_path, linked
):
    import sqlite3
    from posetrak.db.transfer_plan import RootSelection, build_plan
    from .transfer_fixture import make_fixture, insert

    source = make_fixture(tmp_path / "source.db")
    with sqlite3.connect(source.path) as conn:
        insert(
            conn,
            "frame_cache_entries",
            shot_video_id="video0",
            frame_idx=0,
            cache_type="thumb",
            image_data=b"cache",
            detection_run_id="detection" if linked else "",
        )
        conn.commit()
        plan = build_plan(
            conn,
            (RootSelection("capture_videos", ("video0",)),),
            "capture-only",
            include_cache=True,
        )
        tables = {b.table: b for b in plan.tables}
        assert "frame_cache_entries" in tables
        assert ("detection_runs" in tables) == linked
        assert inventory_errors(conn) == []


def test_parent_of_an_excluded_table_does_not_count_as_copied(session_db):
    session_db.execute("CREATE TABLE future_private (id TEXT PRIMARY KEY)")
    session_db.execute(
        "ALTER TABLE control_endpoints ADD COLUMN future_id TEXT REFERENCES future_private(id)"
    )
    assert "unclassified table: future_private" in inventory_errors(session_db)
