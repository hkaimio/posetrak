# Automatic wand analysis after capture ingestion

The capture daemon can analyze finalized captures when an explicit measured wand target request is configured. Analysis is off by default when no request is configured. It stores analysis/candidate evidence, and selects a `ready` result when the capture has no selected timing (see [Automatic selection](#automatic-selection)). This runs independently
of person detection, segmentation and Cutie. No new GUI screen or timing consumer behavior is added.

## Configuration

Add to the capture daemon TOML, using absolute paths:

```toml
[daemon]
session_db = "D:/captures/session.db"
auto_offload = true
wand_request = "D:/captures/measured-wand-request.json"
wand_workers = 4
wand_resource_cap = 24
# wand_output_dir = "D:/captures/wand-analysis"
```

`wand_request` is a JSON object containing `target` (the existing measured wand-target format) and
optional `options` (existing decoder options, for example the stop-aware profile). A full existing
wand decode request also works: its `target` and `options` are used; its video list, run and emission
IDs are not reused. The daemon builds a new capture-specific video list from registered files and
explicit session intrinsics, and uses `capture:<capture ID>` as the relative emission group. The target
must match the assembled wand: marker linkage, all four ordered 14-LED banks, strip identity/direction
and scale provenance must be reviewed. Re-characterize after any mechanical change; a target file
existing does not prove that it matches the current assembly. Geometry and provenance must be supplied
by the operator; presence of a file is not independent physical certification of its measurements.

The optional compatible `sync-device` decoder must be installed as described in
[Offline wand demonstrator](offline-wand-demonstrator.md). A missing decoder or missing target records
`not_analyzed` with a reason and does not fail or block successful offload/registration.
No decoder is imported at module load. No registry is opened by the hook.

The default state/artifact root is the absolute session database path with `.wand-ingestion` appended.
`wand_output_dir` overrides it. Operational records are hashed capture-ID JSON sidecars; they are not
a new timing wire/schema and do not grant selection authority. A run directory
(`<12 hex of the capture>-<12 hex of the input identity>/attempt-N/`) holds only copies,
requests, numeric artifacts and diagnostic receipts; source media are read-only. Sidecars are local
operational history, not exported capture timing metadata.

The analysis writes no path longer than 110 characters below this root (`WORK_PATH_BUDGET` in
`pipeline/capture/wand_ingestion.py`; a test measures the longest one). Windows refuses paths of 260
characters and more, so a session database path of up to 130 characters works.

After a result is stored, the daemon copies its bundle (only the bundle) into the capture folder as
`timing/<candidate id>/` and lists it in `capture.json`, so that `posetrak capture import` on another
computer stores the same result; see [Capture folder format](../capture-folder-format.md#timing-results).
The bundle's `result.json` records the decoder that made it (`decoder`: package, version, algorithm and
a digest of the decoder package's code), covered by the bundle's artifact hashes.

## Finalization boundary and release restrictions

`CaptureOffloader._run` calls the hook after all requested camera tasks have copied and registered
their files. Every requested camera must have successful registration with `verify_status='ok'`;
assumed/unknown/mismatched/unreadable modes do not qualify as finalized here. A failed or missing
camera records a non-fatal refusal. At least three requested cameras are required, with exactly one
registered chapter per camera and complete collection provenance, source SHA-256, mode and intrinsics.

Heterogeneous camera-model or mode IDs are an explicit ingestion release refusal. The released real
example is three HERO13 cameras in Linear 4K/120 mode. This does not establish other camera families,
mixed frame rates or multi-chapter support. Offline tools remain available for separate experiments.

Preparation reads the explicit session through its own read-only connection off the event loop.
It authenticates the copied bytes and checks file identity/size/mtime across a settling interval;
growing, missing or replaced files are refused. A per-camera expected mode comes from the armed
offload targets. The native orchestration also authenticates sources before and after decoding.
Authentication of a video reads the whole file only if this computer has not hashed it in its
present state ([file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)).
After analysis the hook rechecks the complete registration, modes, intrinsics, source identities and
target request. An additional caller input guard checks them inside the final import transaction to
close the registration-change/publication race. A changed input becomes `stale`, without publication
or selection. A camera without a lens calibration is refused with the two commands that give it one:
`posetrak capture set-intrinsics` for this capture, `posetrak calib default` for coming ones. The hook never repairs metadata or modifies media to make it pass.

## Scheduling, cancellation, retry and restart

The hook reuses the capture controller's `asyncio.create_task`, `asyncio.to_thread` and `EventBus`
facilities. The event loop only enqueues and reports operational state. Heavy preparation, numeric
qualification and publication validation run off it, through separate SQLite connections. One capture
is active per daemon; its native camera workers are bounded to one through four, with the existing
aggregate resource cap and single-threaded validation child. Native camera orchestration cancels
siblings if a camera fails. Numeric validation is sequential after native analysis.

A spawned analysis process uses a scratch session copy. It cannot publish into the actual session.
Only the parent can import a complete authenticated result, through the existing
admission service and a serialized publication section. Its SQL transaction covers final revalidation
and import, not the full decode. Source hashing and repeated bundle checks still cost time; publication
is not advertised as constant-time for arbitrarily large captures.

An OS file lease permits only one analysis process for the same output root, including overlap with
an orphan from a killed daemon. The child detects parent death through the multiprocessing parent
handle and requests cooperative cancellation. The OS releases its lease if it exits or is killed.
Normal cancellation follows the existing bounded sibling-cleanup and numeric-validation mechanisms.

There are at most **two analysis attempts per unchanged input identity**, including attempts interrupted
by restart. Worker failure gets one immediate retry; there is no infinite retry loop or timer. Missing
inputs/decoder, stale input and explicit cancellation are not automatically retried. New verified inputs
produce a new identity. Explicit retry revalidates but does not reset an exhausted unchanged identity.
A source mode change requires corrected/re-finalized registration, not an acknowledgement override.

On restart, queued/running jobs are recovered within that bound. Leftover child artifacts or scratch
rows are never a parent commit receipt and are not promoted. A valid row already committed in the
actual session can be recovered and revalidated, including a crash between SQL commit and operational
state update. Unchanged successful jobs reuse the same authenticated bundle and row indefinitely,
without spending retry slots or decoding again. Older configurations and any existing selection are
preserved.

## Automatic selection

When a capture has no selected timing, a `ready` result is selected: by the daemon when it has stored
the result, and by `posetrak capture import` for a result that came with the capture folder. Both go
through `select_ready_timing`, which uses the same revalidation and writes the same record as
`posetrak wand select`. A `partial` or `needs-attention` result is never selected automatically, and an
existing selection is never replaced. If the revalidation refuses, the result stays stored and
unselected; the daemon records the reason as `selection_error`, the import prints it.

`capture_sync_selections.selected_by` says who chose: `daemon`, `import`, or `manual` for a person. A person's
choice made on the capture computer stays `manual` after the import (`selected_by` in `capture.json`), and a
person who selects a timing that was chosen automatically makes it theirs. Only an automatic choice may ever
be replaced automatically; today none is.

## Visibility and operator commands

The existing `GET /api/state` and WebSocket event stream expose `wand_analysis` state/events. States
are `queued`, `running`, `stored` (plus qualification outcome), `not_analyzed` (plus reason/last error),
and `stale`. A stored result can be `partial` or `needs-attention`; those are stored unselected.
The operational record includes attempts, progress, timing and the immutable configuration ID/summary.

Read it without a GUI:

```sh
posetrak wand summary --database /data/session.db --capture 40
# If wand_output_dir overrides the default:
posetrak wand summary --database /data/session.db --capture 40 --state-root /data/wand-analysis
# Read the validated stored timing map itself:
posetrak --json wand summary --database /data/session.db --config-id CONFIG
```

The capture form (a capture number or id) lists every timing stored for the capture, wherever it was
analysed, with its state in words and which one is selected; it adds the operational record when that is
not simply `stored`. With `--json` the timings are under `timings`. Stored status describes the completed
job; after external input changes, re-finalize/retry to update that status. The config-ID form revalidates
stored host bindings. Neither form selects; `posetrak wand select` does.

Existing authenticated, lease-holder command routing also exposes:

```text
POST /api/wand/CAPTURE/cancel
POST /api/wand/CAPTURE/retry
```

Missing output storage records a non-fatal
operational failure; it must be repaired before restartable analysis can proceed.

## Cost and competition with pose work

Resource bounds apply to wand analysis, not to unrelated pose or Cutie processes. Video decoding,
ArUco tracking and fitting compete for CPU, memory bandwidth and RAM; pose may additionally need GPU
resources. Four workers with aggregate cap 24 map to six allocated slots per worker: five codec threads plus one OpenCV thread. In general, `per_worker = resource_cap // workers`, codec threads are `min(6, max(1, per_worker - 1))`, and OpenCV is limited to one thread. The measured four-camera, roughly 67 s run completed in 280 s and peaked at 11.08 GiB sampled aggregate working set (11.16 GiB private bytes). One camera at cap 7 completed in 168 s and peaked at 2.91 GiB. Use four workers/cap 24 only on a machine with adequate RAM and low competing load; lower the cap or schedule independent jobs sequentially under contention, and measure the whole-capture budget again. The scheduler does not reserve global resources for other applications.

The earlier three-camera 009 run took 246 s for a roughly 68 s take. The newer four-camera 016 run took 280 s for about 67 s media, with an 11.08 GiB peak. This narrowly meets the five-minute target on the measured workstation; it is not a service guarantee. Neither measurement ran concurrently with real pose/Cutie workloads.

## Decisions still open

Native consumers do not automatically read the capture selection pointer; downstream jobs bind a
configuration ID explicitly.

Before an extrinsics consumer, define its supported stop/frame query contract, how it uses or refuses
unsupported intervals, target/body geometry ownership and calibration provenance, and explicit binding
of its job to the chosen synchronization config. Physical timing accuracy, mixed-camera support,
multi-chapter support, pair queries and frame-aligned gap support remain separate work.

The parent allows two seconds for cooperative cancellation, then terminates a worker
that still runs. If the worker survives termination for another two seconds, the parent kills it. Cancellation prevents publication from using the worker result.

The registration guard and candidate import share a SQLite transaction. Publication
checks registration and source bindings again, including source content hashes.
The SQLite transaction cannot lock the files against external writers. Keep finalized
source files and the target unchanged during analysis and publication.
