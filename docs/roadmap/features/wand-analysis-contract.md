<!-- SPDX-FileCopyrightText: 2026 Harri Kaimio -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Multi-bank wand analysis admission

`posetrak.sync.from_wand_analysis` validates a standalone
`sync-device.wand-decode-result.v1` bundle without importing the optional decoder,
opening videos or writing a session. Its compiler returns
`posetrak.wand-sync-candidate.v1`, which is diagnostic and non-selectable.
Qualification, interpolation and configuration selection are separate operations.

## Inputs

`validate_wand_bundle(request, result, *, sources, indexes, evidence)` accepts the
original decoder request/result and three video-keyed mappings:

- `sources`: independently resolved host `sha256`, `camera_id`, `chapter_index`,
  `mode_id`, mode description and native `camera_model`.
- `indexes`: numeric arrays `ordinals`, integer `pts`, `domains`, and rational
  `time_base_numerators` / `time_base_denominators` for the complete native stream.
- `evidence`: the producer's per-domain numeric arrays, including exact selected
  ordinals, times, training roles, bank shape/reliability masks, raw residuals and
  support codes.

The function returns canonical Posetrak ledgers after verifying complete ordinal
order, increasing PTS inside each domain, domain boundaries, source bindings and
index fingerprints. Source media hashing, artifact authentication and safe file
loading remain host responsibilities. A producer name is provenance, not proof
that arbitrary supplied arrays came from a particular video. Consumers must not
build host `sources` from untrusted result claims and call that independent
source verification.

Known algorithm versions are admitted explicitly. The validator preserves the
documented OpenCV distortion-vector normalization. Every selected evidence frame
must exist exactly once, belong to one selected window and retain its fitting or
held-out role. Summary ranges/counts and raw held-out metrics are checked against
the numeric evidence. Fine results require the producer's full nine-hypothesis
coarse-cycle test, minimum symbol evidence and fine-validation thresholds.
These checks detect malformed or internally inconsistent evidence; they do not
rerun optical decoding or authenticate an adversarial producer.

## Candidate compilation

`compile_wand_candidate(..., capture_id=..., epoch_shift_s=0)` revalidates inputs
and returns a deterministic candidate. Identity includes result, host bindings,
compiler version, one group epoch shift and raw index/evidence payload hashes.
Array payload hashes bind dtype/shape/order as supplied; artifact writers should
retain the same arrays rather than rewriting them into a different encoding and
expecting the same candidate identity.

Each qualified-by-the-decoder domain contributes one affine optical model.
Its reference kind is `wand-image-row-model`, with a native location at image
centre and the original row convention retained in reference metadata. All bank
contributors and physical orders remain explicit. The effective response is
saved as `effective_image_response`, not as a verified `temporal_calibration`.
Unknown covariance and physical systematic uncertainty remain unknown.

Existing wire validation accepts named reference kinds and preserves opaque
reference/model metadata. Python and C++ frame queries therefore need no new
reader capability for this representation. The existing capabilities remain
`frame-ledger-v1`, `support-intervals-v1` and `spatial-reference-v1`. This does not
authorize pixel integration-centre queries: image-derived row/exposure fits have
not become calibrated readout metadata. Legacy readers still lack policy timing
capabilities and must continue to refuse it.

Only reliable observed ranges get `observed-supported` intervals. Contradictions,
unusable phases and omitted frames are invalid, with their reasons retained.
Coarse-only, ambiguous and missing outcomes cannot contribute usable clock models.
No clock or time continuity is fabricated across a native reset or chapter gap.
One optional epoch shift applies to every camera, preserving relative offsets.

The embedded `time_map` is valid wire data for testing, not an approved sync
configuration. No database importer or selection API is wired to this candidate
schema. A later admission operation must establish capture connectivity,
relative-reference qualification, coverage policy and current source identities.
It must not mutate the original diagnostic result into a physical calibration
claim.

## Validation

Focused regressions cover malformed source/index/domain/role bindings, fabricated
support and held-out summaries, weak coarse evidence, joint-bank identity,
ambiguous fits, missing selected frames and native clock resets. Normalized model
and interval bodies round-trip without losing contributor metadata. The optional
native conformance test uses `POSETRAK_TIME_MAP_CONFORMANCE` to compare all query
fields with the C++ reader. The six recorded moving-wand outputs are also admitted
and compiled outside the unit suite, without media decoding or session writes.

When running the complete Python suite directly, also configure the existing
native-test executables: `POSETRAK_TIME_MAP_CONSUMER`, `POSETRAK_MARKER_READER`,
`POSETRAK_TRANSFER_READER` and `POSETRAK_TRACKER`. They must point to the matching
build's `time-map-consumer`, `marker-pipeline-reader`, `transfer-reader` and tracker
CLI. Use that build's runtime dependency environment as well (including DLL
search paths on Windows). Meson supplies these paths to its registered tests;
a standalone `pytest python/tests/` invocation does not inherit Meson's per-test
environment. Missing mandatory native fixtures are failures, not algorithm
regressions or tests that should be silently skipped.
