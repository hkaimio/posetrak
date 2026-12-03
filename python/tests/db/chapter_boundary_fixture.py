# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Synthetic producer evidence, not an empirical beacon decoder."""

from posetrak.sync.recording import RecordingIndex
from posetrak.sync.boundary_evidence import SCHEMA


def evidence(recording, *, gap=0.04, kind="optical"):
    index = RecordingIndex(recording)
    first = len(recording.chapters[0].ledger.frames)
    endpoints = []
    for n, time in [(first - 1, 1.0), (first, 1.0 + gap)]:
        a = index.locate(index.address(n))
        c = recording.chapters[0 if n < first else 1]
        endpoints.append(
            dict(
                source_video_id=a.source_video_id,
                source_sha256=c.ledger.source_sha256,
                ledger_id=a.ledger_id,
                ordinal=a.local_ordinal,
                pts=a.pts,
                time_base=str(a.time_base),
                pts_segment=a.pts_segment,
                image_sha256="a" * 64,
                interval_s=[time, time],
                reference_key="fixture-reference",
                emission_epoch_key="fixture-epoch",
            )
        )
    return dict(
        schema=SCHEMA,
        recording_id=recording.id,
        index_space_id=recording.index_space_id,
        left_position=0,
        right_position=1,
        evidence_kind=kind,
        verifier_version="fixture-verifier-v1",
        profile_version="fixture-cadence-v1",
        uncertainty_kind="bounded",
        left_endpoint=endpoints[0],
        right_endpoint=endpoints[1],
        locks_qualified=True,
        cadence_verified=True,
        native_compatible=True,
        hypotheses=[
            dict(
                kind="contiguous",
                interval_s=[0.039, 0.041],
                missing_min=0,
                missing_max=0,
            ),
            dict(
                kind="missing", interval_s=[0.079, 0.121], missing_min=1, missing_max=2
            ),
            dict(
                kind="overlap", interval_s=[-0.041, 0.001], missing_min=0, missing_max=0
            ),
        ],
    )
