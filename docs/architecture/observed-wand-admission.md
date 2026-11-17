# Observed-only wand admission and storage

A wand decoder publishes an immutable diagnostic bundle. Host qualification is a
separate record referencing that candidate; it does not rewrite `admission`,
`selectable`, clock references or uncertainty. There is no new wire support class
and no change to Python/C++ reader semantics.

`posetrak.sync.wand_qualification.qualify_wand_candidate` recompiles and validates
request/result, complete indexes and numeric evidence before computing a record.
It requires at least three requested cameras. Comparison edges use held-out,
observed frames with at least thirty matched samples spanning three seconds, and
raw pair differences within the sum of the existing one-millisecond per-side
observed gates. The comparison graph must connect the cameras; a complete graph
is not required. No unobserved frame is promoted.

The record reports observed/unsupported counts and reasons for every camera,
common contiguous observed spans for each pair and the complete camera set,
relative-reference status and explicitly unknown covariance/systematic uncertainty.
Common spans are bounded by observed frame centres; they do not extrapolate edges.

- `ready`: every requested camera/domain is fine-decoded, has observed support,
  has no contradictory evidence, has compatible reference/epoch, participates in
  the connected comparison graph, and has common observed support.
- `partial`: usable evidence exists but a requested camera, graph edge or common
  span is missing. Coarse-only evidence never makes the group ready.
- `needs-attention`: contradiction, ambiguity, incompatible reference/epoch,
  fewer than three cameras or no usable evidence blocks readiness.

The contradiction rule is intentionally conservative: even an excluded per-frame
bank contradiction blocks group readiness. It does not mean that the remaining
observed frame timestamps were deleted or changed. Partial/attention analyses can
be retained for inspection, but the explicit selection API refuses them.

## Persisting and selecting

`posetrak.db.wand_analysis.store_wand_candidate` authenticates the existing bundle,
pins every file's relative path/content hash, checks current media hashes and
capture/camera/mode/intrinsics bindings, then calls transactional `import_time_map`.
The normalized repository remains the sole map representation. No full candidate
or trace payload is duplicated into a new JSON map column.

The existing wizard jobs are in-memory worker lifecycles; run-progress storage
belongs to detection/tracking runs. Neither is a durable generic analysis-artifact
manifest. Published capture directories already provide the immutable artifact
layout. A narrow companion row pins that layout and its qualification instead of
inventing another job system or treating a wand job as a pose detection run.

Session schema 78 adds migration `038_wand_analyses.sql`:

- `sync_wand_analyses`: one manifest, manifest digest, qualification and
  qualification digest per normalized configuration, FK-owned by `sync_configs`.
- `capture_sync_selections`: an explicit capture-to-wand-configuration pointer.
  Existing automatic legacy selection and readers do not consult it. A dedicated
  pointer avoids silently changing their semantics or hiding portable references
  in machine-local settings.

Migration creates empty metadata tables only. It does not invent qualifications,
select configurations or convert timing documents. Every new column is documented
in the schema, and the schema-documentation ratchet includes both tables.

`select_wand_candidate` is separate and requires
`accept_unknown_uncertainty=True`. It rechecks qualification from pinned numeric
artifacts, original candidate identity, all required cameras, source hashes,
complete capture membership, mode metadata and exact analyzed intrinsics. Mode
rates allow the nominal value and its standard 1000/1001 counterpart; unspecified
or incompatible rates/lenses refuse. Artifact or source changes, one bad camera
or a non-ready outcome leave the previous selection untouched. No physical timing
accuracy is certified by accepting unknown uncertainty.

Source paths may relocate if bytes and bindings remain identical; manifest
artifact names are relative to a supplied root. Selection cannot use missing
sources or missing artifacts. In contrast, normalized loads and transfers are
media-free after admission, so readers do not reopen source videos per query.
Stored metadata integrity, referenced candidate identity, current DB mode/calibration
bindings and normalized map identity are still checked.

## Transfer and cleanup

The manifest table participates in the schema-driven transfer closure. The active
selection table has a documented, exact-name nonportable exception. Public
export/import preserve manifest, qualification, source references,
contributor metadata and unknown uncertainty. Missing/conflicting rows or skipped
required tables refuse atomically. Active selection pointers are intentionally
excluded from transfer: import never selects, and never overwrites a destination selection. An explicit destination
selection authenticates the supplied current media/artifacts.

`delete_wand_analysis` refuses configurations with consumers and requires explicit
permission to clear a selected pointer. It removes the unused configuration and
its companion records transactionally. It does not delete externally owned bundle
files or shared content-addressed frame ledgers/translations; those may be used by
other configurations. No unrelated selection is changed.

The separate [pair-query proposal](../roadmap/features/wand-pair-query-design.md)
covers future relative queries, qualified uncertainty and frame-aligned support.
None of those contract changes is implemented here.
