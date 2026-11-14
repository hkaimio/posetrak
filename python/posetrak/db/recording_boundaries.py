# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Immutable input-only optical evidence and normalized compiled proof storage."""

from dataclasses import dataclass

from posetrak.sync.boundary_evidence import COMPILER, BoundaryEvidence, BoundaryDecision
from posetrak.sync.from_analysis import compile_chapter_boundary
from posetrak.sync.recording import canonical, digest, require
from .recordings import RecordingRepository
from .sync_storage import _object

COLUMNS = (
    "recording_id",
    "left_position",
    "right_position",
    "evidence_kind",
    "status",
    "reason_code",
    "verifier_version",
    "profile_version",
    "reference_key",
    "emission_epoch_key",
    "delta_lower",
    "delta_upper",
    "missing_min",
    "missing_max",
    "uncertainty_kind",
    "evidence_sha256",
)
INPUT_COLUMNS = (
    "recording_id",
    "left_position",
    "right_position",
    "evidence_kind",
    "verifier_version",
    "profile_version",
    "uncertainty_kind",
)


@dataclass(frozen=True, slots=True)
class StoredBoundary:
    id: str
    evidence: BoundaryEvidence
    decision: BoundaryDecision


def compiled_columns(evidence, decision):
    return (
        evidence.recording_id,
        evidence.left_position,
        evidence.right_position,
        evidence.evidence_kind,
        decision.status,
        decision.reason_code,
        evidence.verifier_version,
        evidence.profile_version,
        evidence.reference_key,
        evidence.emission_epoch_key,
        decision.delta_lower,
        decision.delta_upper,
        decision.missing_min,
        decision.missing_max,
        evidence.uncertainty_kind,
        evidence.sha256,
    )


def proof_id(values):
    return digest({"schema": COMPILER, "columns": dict(zip(COLUMNS, values))})


class BoundaryRepository:
    def __init__(self, connection):
        self.connection = connection

    def put(
        self,
        recording,
        document,
        *,
        expected_sha256,
        expected_profile,
        expected_verifier,
    ):
        require(
            RecordingRepository(self.connection).load(recording.id) == recording,
            "Boundary recording differs from stored owner",
        )
        evidence, decision = compile_chapter_boundary(
            recording,
            document,
            expected_sha256=expected_sha256,
            expected_profile=expected_profile,
            expected_verifier=expected_verifier,
        )
        values = compiled_columns(evidence, decision)
        identity = proof_id(values)
        existing = self.connection.execute(
            "SELECT 1 FROM recording_boundary_verifications WHERE id=?", (identity,)
        ).fetchone()
        if existing:
            old = self.load(identity)
            require(
                old.evidence == evidence and old.decision == decision,
                "Immutable boundary conflict",
            )
            return old
        # Each authoritative input field is stored once. Rehydrate it from the
        # normalized row when checking the original producer fingerprint.
        body = {
            k: v
            for k, v in document.items()
            if k not in INPUT_COLUMNS and k != "index_space_id"
        }
        conn = self.connection
        conn.execute("SAVEPOINT write_boundary")
        try:
            conn.execute(
                "INSERT INTO recording_boundary_verifications VALUES ("
                + ",".join("?" for _ in range(len(values) + 1))
                + ")",
                (identity, *values),
            )
            conn.execute(
                "INSERT INTO recording_boundary_evidence VALUES (?,?)",
                (identity, canonical(body)),
            )
            result = self.load(identity)
            conn.execute("RELEASE write_boundary")
            return result
        except BaseException:
            conn.execute("ROLLBACK TO write_boundary")
            conn.execute("RELEASE write_boundary")
            raise

    def load(self, identity):
        conn = self.connection
        row = conn.execute(
            "SELECT "
            + ",".join(COLUMNS)
            + " FROM recording_boundary_verifications WHERE id=?",
            (identity,),
        ).fetchone()
        require(row is not None, "Unknown boundary proof")
        columns = dict(zip(COLUMNS, row))
        recording = RecordingRepository(conn).load(columns["recording_id"])
        stored = conn.execute(
            "SELECT payload_json FROM recording_boundary_evidence WHERE verification_id=?",
            (identity,),
        ).fetchone()
        require(stored is not None, "Missing boundary evidence body")
        body = _object(stored[0])
        require(
            not set(body)
            & (
                set(INPUT_COLUMNS)
                | {
                    "index_space_id",
                    "status",
                    "reason_code",
                    "delta_lower",
                    "delta_upper",
                    "missing_min",
                    "missing_max",
                    "evidence_sha256",
                    "reference_key",
                    "emission_epoch_key",
                }
            ),
            "Boundary body repeats normalized columns",
        )
        document = {
            **body,
            **{key: columns[key] for key in INPUT_COLUMNS},
            "index_space_id": recording.index_space_id,
        }
        evidence, decision = compile_chapter_boundary(
            recording,
            document,
            expected_sha256=columns["evidence_sha256"],
            expected_profile=columns["profile_version"],
            expected_verifier=columns["verifier_version"],
        )
        values = compiled_columns(evidence, decision)
        require(
            tuple(row) == values and identity == proof_id(values),
            "Boundary proof column/digest mismatch",
        )
        return StoredBoundary(identity, evidence, decision)
