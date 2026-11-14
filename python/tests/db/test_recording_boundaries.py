# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Import cannot grant optical support from guessed cadence or duplicate state."""

from copy import deepcopy
import json
from pathlib import Path
import sqlite3

import pytest

from posetrak.sync.from_analysis import compile_chapter_boundary
from posetrak.sync.recording import make_recording, digest
from posetrak.db.recordings import RecordingRepository
from posetrak.db.recording_boundaries import BoundaryRepository, INPUT_COLUMNS
from .test_recordings import chapter, seed
from .chapter_boundary_fixture import evidence


def compile(recording, wire):
    return compile_chapter_boundary(
        recording,
        wire,
        expected_sha256=digest(wire),
        expected_profile="fixture-cadence-v1",
        expected_verifier="fixture-verifier-v1",
    )


@pytest.fixture
def recording(session_db):
    chapters = (chapter(0), chapter(1))
    seed(session_db, chapters)
    return RecordingRepository(session_db).put(make_recording("c", "camera", chapters))


@pytest.mark.parametrize(
    "case,reason",
    [
        ("contiguous", "contiguous_optical"),
        ("drop", "known_missing_sample"),
        ("none", "no_optical_evidence"),
        ("uncertainty", "unknown_uncertainty"),
        ("occlusion", "unqualified_lock"),
        ("epoch", "unknown_reference_or_epoch"),
        ("vfr", "unverified_cadence"),
        ("overlap", "overlapping_samples"),
        ("ambiguous", "ambiguous_gap"),
        ("unknown_gap", "unresolved_gap"),
        ("contradictory", "contradictory_evidence"),
        ("native", "incompatible_native_evidence"),
        ("cadence", "cadence_alternative"),
    ],
)
def test_classification_and_normalized_roundtrip(session_db, recording, case, reason):
    wire = evidence(recording)
    if case == "drop":
        wire = evidence(recording, gap=0.08)
    if case == "none":
        wire["evidence_kind"] = "none"
    if case == "uncertainty":
        wire["uncertainty_kind"] = "unknown"
    if case == "occlusion":
        wire["locks_qualified"] = False
    if case == "epoch":
        wire["right_endpoint"]["emission_epoch_key"] = "different"
    if case == "vfr":
        wire["cadence_verified"] = False
    if case == "overlap":
        wire = evidence(recording, gap=0)
    if case == "ambiguous":
        wire["left_endpoint"]["interval_s"] = [0.98, 1.02]
        wire["right_endpoint"]["interval_s"] = [1.04, 1.08]
    if case == "unknown_gap":
        wire["left_endpoint"]["interval_s"] = None
    if case == "contradictory":
        wire = evidence(recording, gap=0.2)
    if case == "native":
        wire["native_compatible"] = False
    if case == "cadence":
        wire = evidence(recording, gap=0.02)
        wire["hypotheses"].append(
            dict(
                kind="cadence", interval_s=[0.019, 0.021], missing_min=0, missing_max=0
            )
        )
    e, d = compile(recording, wire)
    assert d.reason_code == reason
    if case in {"none", "uncertainty", "occlusion", "epoch"}:
        assert d.delta_lower is None and d.delta_upper is None
        assert d.missing_min is None and d.missing_max is None
    assert d.status == ("supported" if case == "contiguous" else "unsupported")
    if case == "drop":
        assert (d.missing_min, d.missing_max) == (1, 2)
    if case == "unknown_gap":
        assert d.delta_lower is d.delta_upper is None
    repo = BoundaryRepository(session_db)
    kwargs = dict(
        expected_sha256=digest(wire),
        expected_profile="fixture-cadence-v1",
        expected_verifier="fixture-verifier-v1",
    )
    stored = repo.put(recording, wire, **kwargs)
    assert stored.evidence == e and stored.decision == d
    assert repo.load(stored.id) == stored
    assert repo.put(recording, wire, **kwargs) == stored
    body = json.loads(
        session_db.execute(
            "SELECT payload_json FROM recording_boundary_evidence"
        ).fetchone()[0]
    )
    assert not set(body) & (
        set(INPUT_COLUMNS)
        | {
            "status",
            "reason_code",
            "delta_lower",
            "delta_upper",
            "missing_min",
            "missing_max",
        }
    )
    with pytest.raises(sqlite3.IntegrityError, match="Immutable"):
        session_db.execute(
            "UPDATE recording_boundary_verifications SET status='supported'"
        )


@pytest.mark.parametrize(
    "change",
    [
        "status",
        "ordinal",
        "hash",
        "epoch_type",
        "flag",
        "hypothesis",
        "bool_count",
        "profile",
        "schema",
    ],
)
def test_invalid_wire_cannot_claim_support(recording, change):
    wire = evidence(recording)
    if change == "status":
        wire["status"] = "supported"
    if change == "ordinal":
        wire["right_endpoint"]["ordinal"] = 1
    if change == "hash":
        wire["left_endpoint"]["source_sha256"] = "b" * 64
    if change == "epoch_type":
        wire["right_endpoint"]["emission_epoch_key"] = True
    if change == "flag":
        wire["native_compatible"] = 1
    if change == "hypothesis":
        wire["hypotheses"].pop()
    if change == "bool_count":
        wire["hypotheses"][1]["missing_min"] = True
    if change == "profile":
        wire["profile_version"] = "unknown"
    if change == "schema":
        wire["schema"] = "future"
    with pytest.raises(ValueError):
        compile(recording, wire)


def test_unknown_hypothesis_and_partial_bounds_never_support(recording):
    wire = evidence(recording)
    wire["hypotheses"][1]["interval_s"] = None
    assert compile(recording, wire)[1].reason_code == "ambiguous_gap"
    wire = evidence(recording)
    wire["right_endpoint"]["interval_s"] = [1.038, 1.04]
    assert compile(recording, wire)[1].reason_code == "unresolved_gap"


def test_tamper_and_insert_failure_are_atomic(session_db, recording):
    wire = evidence(recording)
    kwargs = dict(
        expected_sha256=digest(wire),
        expected_profile="fixture-cadence-v1",
        expected_verifier="fixture-verifier-v1",
    )
    changed = deepcopy(wire)
    changed["locks_qualified"] = False
    with pytest.raises(ValueError, match="digest"):
        BoundaryRepository(session_db).put(recording, changed, **kwargs)
    session_db.execute(
        "CREATE TRIGGER fail_boundary BEFORE INSERT ON recording_boundary_evidence BEGIN SELECT RAISE(ABORT,'injected'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        BoundaryRepository(session_db).put(recording, wire, **kwargs)
    assert (
        session_db.execute(
            "SELECT count(*) FROM recording_boundary_verifications"
        ).fetchone()[0]
        == 0
    )
    session_db.execute("DROP TRIGGER fail_boundary")
    stored = BoundaryRepository(session_db).put(recording, wire, **kwargs)
    session_db.execute("DROP TRIGGER immutable_recording_boundary_evidence_update")
    session_db.execute("UPDATE recording_boundary_evidence SET payload_json='{}'")
    with pytest.raises(ValueError):
        BoundaryRepository(session_db).load(stored.id)


def test_python_boundary_conformance_vectors():
    from posetrak.sync.recording import RecordingChapter, native_ledger

    path = Path(__file__).resolve().parents[3] / "testdata/chapter-boundary-v1.json"
    vectors = json.loads(path.read_text(encoding="utf-8"))
    recording = make_recording(
        vectors["capture_id"],
        vectors["camera_id"],
        tuple(
            RecordingChapter(
                c["source_video_id"],
                native_ledger(c["ledger"]),
                c["width"],
                c["height"],
            )
            for c in vectors["chapters"]
        ),
    )
    for item in vectors["cases"]:

        def evaluate():
            return compile_chapter_boundary(
                recording,
                item["wire"],
                expected_sha256=item["sha256"],
                expected_profile="fixture-cadence-v1",
                expected_verifier="fixture-verifier-v1",
            )

        if item["expected"] is None:
            with pytest.raises(ValueError):
                evaluate()
        else:
            e, d = evaluate()
            assert [
                d.status,
                d.reason_code,
                d.delta_lower,
                d.delta_upper,
                d.missing_min,
                d.missing_max,
            ] == item["expected"]


def test_boundary_evidence_is_a_required_validated_transfer_child(
    session_db, recording
):
    from posetrak.db.transfer_plan import RootSelection, build_plan, TransferError

    session_db.execute(
        "INSERT INTO camera_models(id,manufacturer,model_name) VALUES ('m','test','test')"
    )
    session_db.execute(
        "INSERT INTO camera_instances(id,camera_model_id,label) VALUES ('camera','m','camera')"
    )
    wire = evidence(recording)
    stored = BoundaryRepository(session_db).put(
        recording,
        wire,
        expected_sha256=digest(wire),
        expected_profile="fixture-cadence-v1",
        expected_verifier="fixture-verifier-v1",
    )
    plan = build_plan(session_db, (RootSelection("captures", ("c",)),), "capture-only")
    assert (
        len(
            next(
                t for t in plan.tables if t.table == "recording_boundary_evidence"
            ).rows
        )
        == 1
    )
    with pytest.raises(TransferError, match="Cannot skip"):
        build_plan(
            session_db,
            (RootSelection("captures", ("c",)),),
            "capture-only",
            skip_tables=frozenset({"recording_boundary_evidence"}),
        )
    session_db.execute("DROP TRIGGER immutable_recording_boundary_evidence_update")
    session_db.execute("UPDATE recording_boundary_evidence SET payload_json='{}'")
    with pytest.raises(TransferError):
        build_plan(session_db, (RootSelection("captures", ("c",)),), "capture-only")


def test_published_boundary_schema_covers_valid_vectors():
    from jsonschema import Draft202012Validator

    root = Path(__file__).resolve().parents[3]
    schema = json.loads(
        (
            root
            / "python/posetrak/sync/schemas/chapter-boundary-evidence-v1.schema.json"
        ).read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    vectors = json.loads(
        (root / "testdata/chapter-boundary-v1.json").read_text(encoding="utf-8")
    )
    for item in vectors["cases"]:
        if item["expected"] is not None:
            validator.validate(item["wire"])
