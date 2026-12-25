# Automatic wand analysis after capture ingestion

The capture daemon can analyze finalized captures when an explicit measured wand target request is configured or [chosen on the phone](#choosing-the-beacon-or-wand). Analysis is off without one. It stores analysis/candidate evidence, and selects a `ready` result when the capture has no selected timing (see [Automatic selection](#automatic-selection)). This runs independently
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
existing does not prove that it matches the current assembly. The daemon keeps a copy of the target beside the
session, as `<session>.wand-targets/capture-daemon.json`, where `posetrak sync analyze` finds it. Geometry and provenance must be supplied
by the operator; presence of a file is not independent physical certification of its measurements.

### Choosing the beacon or wand

The Settings of the capture page list the configured target and those surveyed for the session
(`<session>.wand-targets/`), with the time and the largest LED error of the survey where the files tell. The client in
control chooses one by its id (`GET /api/timing-targets`, `PUT /api/timing-target`); a path is never sent. The choice
holds for captures started afterwards and over a restart, also when `wand_request` changes; choosing the configured
target again follows the configuration. It is refused while recording. A chosen survey runs with the `options` of `wand_request`.

**A capture keeps the target it was recorded with.** At START the daemon copies the request to `targets/` of the state
root, named by its content, and notes it for the capture in `targets/index.json`
(`pipeline/capture/timing_targets.py`). The analysis and every retry read that copy. A capture recorded without any
target takes the present one when it is retried. To time a capture with a newer survey use `posetrak sync analyze`
on the computer. One capture has one target.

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

`CaptureOffloader._run` calls the hook as soon as the videos of one camera are copied and registered, and once
more when the copy has ended or was cancelled. It names every camera that recorded the capture
(its start events, its manifest and the cameras of the copy), those still being copied (`copying`) and why the
video of others did not arrive. A camera that is still being copied is no failure: the state says
"Waiting for videos" until two cameras are timed, and nothing asks for attention.
The cameras that can be analysed are analysed, also a single one. A camera can be when it has exactly one
registered video with `verify_status='ok'`, collection provenance, source SHA-256, the mode it was armed
with and a lens, and for a static target a stored readout of its mode. Every other camera is listed in
the record's `cameras` with its reason (copying failed, copy by hand, no lens and the commands that give
it one) and is left out. The list is not part of the input identity.

Each camera has its own model, mode, readout and lens; they need not be the same. Measured results exist
for HERO13 cameras in Linear 4K/120 mode only, so this does not establish the accuracy of other camera
families or of mixed frame rates. A recording in several files per camera is not supported.

A camera whose video arrives while the videos of its capture are read joins that analysis: it is read as soon as a
worker is free, and the capture is put together once, when nothing that has arrived is left to read. A camera that
is still being copied holds up nobody; when it arrives after the reading, another analysis follows, which reads only
its video. The analysis names the videos of its result, and the daemon asks for another analysis when one it handed
over is not among them. A camera noted for such an analysis (`rerun`) is also taken along when the daemon
stops before it. When a person stops the analysis during a copy, the cameras that arrive later in that copy do
not start it again; Retry does. A stored analysis is bound to the videos it was made from, so it stays
valid when another camera's video is added.

## One timing per camera, and one per capture

**A camera is timed by itself.** The analysis of a video uses nothing of the other cameras. Its result is a
`camera_timings` row and a bundle folder with only that camera. The row never changes; its `input_sha256`
covers what the result depends on: the video's hash, the target, the decoder options, the camera mode, the
lens and the readout. A video with a usable row of the same inputs is not decoded again, on whichever
computer it was made. After another choice of lens or target the camera is timed again and gets a second row.
The decoder version is recorded and is not part of the inputs, so an update of the decoder does not make
finished work obsolete. The number of check windows is not either: a camera checked with at least as many as
wanted is used.

**The capture's timing is put together from these without decoding** (`posetrak/db/camera_timings.py`). The
combined bundle has the files of an analysis of all cameras at once, and the per-camera arrays are copied
byte for byte, so a camera's clock is the same in every version. Each version is a new `sync_configs` row;
the earlier ones stay. The same cameras always give the same bundle.

**Every camera is checked against the others before a version is stored.** A camera is left out, and named
with the reason, when

- its recording starts more than 10 s away from the time logged for it, or shares no moment with the group
  that the cameras timed before belong to: its video is of another capture;
- its analysis failed twice;
- it is what makes the timing need a look, and the timing of the others is usable without it.

The cameras of the timing in use are never the ones left out for a newcomer. When two new cameras disagree,
nothing tells which is wrong: both stay, and the timing needs a look.

**Versions that only add cameras are one timing.** When every clock of one version is in the other unchanged,
work made on either is used on both: a trial whose runs used two versions asks nothing, and dot detections
made on the earlier one are found (`sync_repository.same_timing`).

**Stop, failure and moves.** Each camera is committed when it is done. After a stop, a crash or a failed camera
the next analysis goes on with the cameras that are missing; a camera whose files are damaged is read again.
The finished cameras are in the capture folder (`timing/`), so the same holds after a move to another
computer.

Preparation reads the explicit session through its own read-only connection off the event loop.
It authenticates the copied bytes and checks file identity/size/mtime across a settling interval;
growing, missing or replaced files are refused. A per-camera expected mode comes from the armed
offload targets. The native orchestration also authenticates sources before and after decoding.
Authentication of a video reads the whole file only if this computer has not hashed it in its
present state ([file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)).
After analysis the hook rechecks the complete registration, modes, intrinsics, source identities and
target request. An additional caller input guard checks them inside the final import transaction to
close the registration-change/publication race. A changed input becomes `stale`, without publication
or selection. A camera without a lens calibration is left out, with the two commands that give it one:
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
by a killed daemon; a daemon that is stopped uses up none. Worker failure gets one immediate retry; there is no infinite retry loop or timer. Missing
inputs/decoder, stale input and explicit cancellation are not automatically retried. New verified inputs
produce a new identity. A camera that fails is tried once more at once and then left out until a retry;
the record's `failed_cameras` keeps its reason. A retry asked for by a person starts the count again: it always tries.
A source mode change requires corrected/re-finalized registration, not an acknowledgement override.

**Recording comes first.** From START to the end of STOP no analysis starts, and a running one pauses: its
camera workers stop between frames, hold their memory and go on from there. A clock validation that has
begun finishes, on one thread. The import of a finished result waits too.

**Copying and timing run at the same time.** Waiting for the last copy would let one slow camera hold up the
others. The analysis process and its workers run at below-normal priority, so the daemon, which receives and
hashes the videos, gets the processor first. The copying is limited by the wireless link, far below what a disk
reads and writes. While cameras are on their way, the first ones get only their share of the
processors, as the share of a camera cannot change once it is being read. A video that is registered while a result is published can refuse the write; the
publication is then repeated, without reading a video again and without using up an attempt.

On restart, queued/running jobs are recovered within that bound. Leftover child artifacts or scratch
rows are never a parent commit receipt and are not promoted. A valid row already committed in the
actual session can be recovered and revalidated, including a crash between SQL commit and operational
state update. Unchanged successful jobs reuse the same authenticated bundle and row indefinitely,
without spending retry slots or decoding again. Older configurations and any existing selection are
preserved.

## A beacon that has moved since its survey

A camera that sees a static beacon but cannot read its code gets a `led_check` in its result
(`quick_wand.led_check`). Two things are looked at, both placed by the beacon's marker alone:

- **Where the lights are.** The lights of 24 single pictures along the row are compared with the 14 surveyed places. At
  least 12 separate lights, with fewer than 11 places lit or at least 3 lights between two places, show a strip
  that has moved sideways, by a part of an LED, or at one end.
- **Which LED shows the code.** A strip that moved by a whole LED has a light at nearly every place again. The last
  two LEDs of a bank show the coarse code, one the inverse of the other. In 3 seconds of all frames, the pair of
  neighbouring places that locks tells how many LEDs the row is off, up to 3.

A dark, distant or blurred beacon, or another pattern, gives neither. The capture gets the reason
`leds_not_at_survey` when a camera sees a bank displaced and no camera reads it or sees it in place: a wrong lens
displaces it for one camera only. Without such evidence the camera gets `code_not_read`, whose advice names both
the picture and the strip as possible causes.

## Automatic selection

A `ready` result is selected by itself: by the daemon when it has stored the result, by
`posetrak sync analyze` when the capture has no selected timing, and by `posetrak capture import` for a result that came with the capture folder. So is a `partial` one whose only
notes are that its two cameras could not be compared, or that a camera has no fine timing
(`wand_qualification.selects_itself`). Both go through `select_ready_timing`, which uses the same
revalidation and writes the same record as `posetrak sync select`. Any other `partial` and every
`needs-attention` result waits for a person. If the revalidation refuses, the result stays stored and
unselected; the daemon records the reason as `selection_error`, the import prints it.

`capture_sync_selections.selected_by` says who chose: `daemon` (also for `sync analyze`), `import`, or `manual` for a person. A person's
choice made on the capture computer stays `manual` after the import (`selected_by` in `capture.json`), and a
person who selects a timing that was chosen automatically makes it theirs. Only an automatic choice is
replaced automatically, and only by a result that has all its cameras. After a person's choice the state says
"A newer timing is available" with the command that selects it.

A trial's fixed timing records the same (`trial_sync_config_history.selected_by`). One that was fixed
automatically follows to a version of the same timing with more cameras; a person's stays where it is.

| Cameras | Result |
|---|---|
| one timed | *1 of 5 cameras timed*; nothing is selected |
| two that agree | *Ready*, selected |
| two that share too little to be compared | *Ready, see notes*, selected with the note |
| two that disagree | *Needs a look*; nothing is selected and neither is left out |
| three and more | a camera that does not fit is left out and named; the rest is judged without it |

## Reading a whole video when quick timing is not enough

`posetrak/analysis/whole_fallback.py` reads the whole video of one camera by itself in two cases:

- **its quick timing failed** and more pictures can solve it: the beacon was seen too briefly, only its slow code was
  read, or its clock did not pass the checks;
- **fine timing contradicts its quick timing**: the clock jumps, or the slow code and the fine LEDs do not agree. The
  measured times are in use from the moment they are stored; the reading only looks for something better.

It is not read when that cannot help: the beacon was in none of its pictures, did not stand still or no longer fits its
survey; the video is of another capture; the file, the lens or the readout is missing. The capture's words say what
to do about these.

**What there is to read follows from the session**, so there is no queue to keep and an interrupted reading is found again
after a restart. It starts over, except that a finished first pass is reused. Each quick timing leads to one reading: its id is noted in
`<session>.wand-analyses/whole-tried.json` with the error, if any. Another video or another survey of the beacon gives another quick
timing, and with it another try. A reading that a person stopped is taken up when the program is started again.

**Who reads, and when.** The capture daemon and the main application both look every ten seconds, each for the session it has
open. One video at a time is read on a computer, at below-normal priority on half the processors, newest capture first. It does not start, and
holds where it is, while

- the computer runs **on battery**. Any computer on mains power reads, one without a battery always: whether
  it is a workstation cannot be told, and a laptop that is plugged in and has nothing to record has the time;
- a capture daemon on the computer records or has a quick timing to do. The daemon holds a lock file in the
  temporary directory meanwhile, which the operating system releases if the daemon dies.

**The result** is stored and selected by the [usual rules](#automatic-selection). The whole timing replaces the quick one of that
camera, unless only the quick one passes its own checks: a lost frame spoils a straight clock over the whole video, while a quick clock
with its fine corrections is right on both sides of it. Existing trials and runs keep the timing they were made with. The daemon then
puts the capture together again, which decodes nothing, so that the phone shows the new state.

## Visibility and operator commands

The existing `GET /api/state` and WebSocket event stream expose `wand_analysis` state/events. States
are `queued`, `running`, `stored` (plus qualification outcome), `not_analyzed` (plus reason/last error),
and `stale`. A stored result can be `partial` or `needs-attention`; see [Automatic selection](#automatic-selection).
The operational record includes attempts, progress, timing and the immutable configuration ID/summary.

Each record comes with a `view`: the state in the words an operator reads. `timing_view` builds it for the
phone page and `posetrak sync show`, so that both say the same. Its `advice` is one sentence on what a person can
do, or null when there is nothing to do. The sentences are in `posetrak/sync/qualification_text.py`; reason codes stay
in the record and in the log.

| Words | State |
|---|---|
| Waiting for videos | no camera's video is here, or fewer than two cameras are timed and others are being copied |
| Queued; *waits for the timing of capture 46* | waits for its turn; the second line names the capture it waits for, or says that its files are being checked |
| Timing… · 3 of 5 cameras · 40 % | runs; the percentage covers reading the videos of all cameras |
| Paused while recording | continues after STOP |
| Interrupted, continues by itself | the daemon was stopped or killed during the analysis |
| Ready · 3 of 5 cameras; Ready, see notes; Needs a look | stored, with its qualification |
| Ready · quick · 4 of 5 cameras; *13_02: reading the whole video, 40 %* | stored and usable, while one camera is [read whole](#reading-a-whole-video-when-quick-timing-is-not-enough) |
| 1 of 5 cameras timed | stored, but a timing needs two |
| Not timed: *reason* | not analysed or failed, with the command or action that fixes it |

The page of a capture on the phone shows its timing with every camera, and the beacon or wand it was made with. The list
of captures marks those that someone should look at. While a capture is recorded nothing about other captures is shown.
No timing state blocks arming.

Read it without a GUI:

```sh
posetrak -s /data/session.db sync show --capture 40
# If wand_output_dir overrides the default:
posetrak -s /data/session.db sync show --capture 40 --state-root /data/wand-analysis
# Read the validated stored timing map itself:
posetrak -s /data/session.db --json sync show --sync-config CONFIG
```

The capture form (a capture number or id) lists every timing stored for the capture, wherever it was
analysed, with its state in words and which one is selected, and every camera with when it was timed or
*not timed*; it adds the operational record when that is
not simply `stored`. With `--json` the timings are under `timings` and the cameras under `camera_timings`. Stored status describes the completed
job; after external input changes, re-finalize/retry to update that status. The config-ID form revalidates
stored host bindings. Neither form selects; `posetrak sync select` does.

Two requests act on an analysis:

```text
POST /api/wand/CAPTURE/cancel
POST /api/wand/CAPTURE/retry
```

Cancelling also stops the reading of a whole video of the capture. It needs the control lease. A retry needs only the access token: it sends nothing to a camera,
waits while a take is recording and does the same however often it is asked for, so a second phone cannot
contradict the first with it. The phone page has a **Retry** button for it.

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
of its job to the chosen synchronization config. Physical timing accuracy, measured mixed-camera results,
multi-chapter support, pair queries and frame-aligned gap support remain separate work.

The parent allows two seconds for cooperative cancellation, then terminates a worker
that still runs. If the worker survives termination for another two seconds, the parent kills it. Cancellation prevents publication from using the worker result.

The registration guard and candidate import share a SQLite transaction. Publication
checks registration and source bindings again, including source content hashes.
The SQLite transaction cannot lock the files against external writers. Keep finalized
source files and the target unchanged during analysis and publication.
