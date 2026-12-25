# Offline wand synchronization demonstrator

The `posetrak sync` command analyzes one finalized capture, qualifies its image-derived timing,
and stores an immutable configuration. An analysis started here takes the place of an automatic selection, and otherwise selects nothing. This headless
command lives in `python/posetrak/cli/sync.py`, alongside the other Click capture/session tools;
its reusable orchestration is `posetrak.analysis.wand_demonstrator`. It changes no reader or wire
semantics and requires no GUI or capture-control hardware.

## The session it writes

Analysis, selection, refinement and the readout commands write to the session they are given, as
detection and tracking do. The session must already have the current schema; a command that opens
sessions normally (`posetrak --session DB session list`) upgrades an older one, after copying it
beside itself. Summary is read-only.

## Analyze

```sh
posetrak -s /scratch/session.db --json sync analyze --capture CAPTURE \
  --request request.json --sources sources.json --output /scratch/run \
  --workers 3 --resource-cap 24
```

Without `--request`, `--sources` and `--bundle` the command builds them as the "Timing"
dialog does by default (`wand_demonstrator.default_inputs`, which the dialog also calls): every
video of the capture with a camera mode, lens, absolute file path and recorded hash, the bundled
wand target, automatic check windows. It first hashes any video of the capture without a recorded
hash. `--target` and `--check-windows` replace the target and the window count; `--output` defaults
to a new `<session>.wand-analyses/<time>` directory beside the session.

```sh
posetrak -s /scratch/session.db sync analyze --capture CAPTURE
```

### Quick and whole analysis

`default_inputs(quick=True)`, which `sync analyze` uses without `--whole` and ingestion always, sets the decode
option `quick` for a static target. `posetrak.analysis.quick_wand` then reads each video for the decoder's
`sync_device.wand_quick`:

1. The frame list comes from the packets, so every frame has its presentation time before anything is decoded. A
   file whose packets do not state it (no or equal time stamps, damaged packets, another count than its header)
   is read whole.
2. 24 to 64 single key pictures over the video show where the target is; more are looked at, twice, while the
   target has not been seen often enough to place its LEDs.
3. Three stretches of 6 s are read: the first and the last of the video fit the clock, one between them checks
   it. A stretch in which the LEDs are hidden is replaced, up to six in all.

All cameras of a capture check their clocks at the same moment of the target's clock, because two cameras are
compared only on frames both held out. The first camera that needs it decides, or the stored timings do. A whole
analysis beside quick timings keeps its training windows out of that moment.

A clock error shows in the check stretch or as contradicting frames in a stretch: a frame missing between the
ends moves the check by one frame period, and one missing at an end makes the frames beyond it contradict. Frames
outside the stretches are `outside_tested_envelope` in the evidence and get their time from the clock.

A stretch is reached by a seek only in the camera modes of `JUMPED_MODES`. For these every key frame of a take was
sought and its following frames compared with a read from the start, in order, time stamp and every byte. Add a
mode only after the same comparison. Other videos are read once from start to end, and the same stretches used.

Each camera's timing says in `camera_timings.mode` how it was read. A capture's timing may combine both kinds; the
decode option `quick` of the combined request is set only if all its cameras are quick. `analyze` prefers a stored
whole timing to a quick one, `_supersedes` refuses a timing that is quick where the selected one is whole, and
`renew_selection` lets a new timing replace an automatic selection.

### Fine timing of a range

A quick or whole timing is one straight clock per video, so it cannot follow a lost frame or a clock that changes
its rate. `posetrak sync refine --trial T`, or `--capture N --start S --end S`, compares every frame of a range with a
static beacon (`posetrak/analysis/fine_timing.py`). It starts from the LED places, brightness and clock of the
stored camera timing, so only the range is read.

- **Blocks.** A camera is read in blocks of 2 s on the beacon's clock, the same blocks for all cameras and ranges:
  those the range touches and one more on each side. Each block is a row of `fine_timing_blocks`, committed as soon as
  it is read. An overlapping range reads what is missing, and a stopped command goes on.
- **Corrections** (`posetrak/sync/fine_correction.py`). Each block gives one correction, the middle of its readings.
  Between the blocks' middles it changes linearly, and over 2 s beside the blocks it fades out. The outer blocks only
  support the inner ones, so what is read beside a range later does not change the times inside it.
  Corrections more than 1 ms apart are a jump, placed at the frame where the readings change.
  Where a frame is there twice, time is stretched over the frames before it, so that it never stands still.
- **Versions.** The corrected time map is a new `sync_configs` row whose provenance names, under `fine_timing`, the
  timing it was made from and the blocks used. Each stretch between two corrections has a clock model of its own, so
  readers of time maps need nothing new. `same_timing` counts the versions as one timing, `finest_timing` gives the
  newest, which has all blocks read so far, and lists of timings show only the one they were made from. A trial uses
  the newest; a run keeps the version it was made on.
- **States.** 1 s of readable beacon in the range is enough. With less, the beacon is looked for up to 10 s before and
  after the range. A camera keeps its quick or whole timing when the beacon is hidden there too, when its frame times
  are uneven (readings spread more than 1 ms), or when the slow code and the fast LEDs do not agree. Nothing fails for
  that: `range_timing` tells the state of each camera without reading anything.

**Which work starts it.** `markers propose`, `markers calibrate`, `track run` and `track run-persons` time their range
finely first (`timing_for_work`) and then use the newest version. With `--quick-timing` they measure nothing and use
what has been measured so far; an explicit `--sync-config` is used exactly as it is. Dot detection stores frame
numbers and does not depend on the result, so it starts fine timing beside itself (`start_alongside`) and does not wait
for it. Work on a detection run reads the run's timing with all fine stretches measured since. If fine timing fails,
the work says so and goes on.

If a camera gets another clock later, its stored readings are compared with that clock without decoding.

### Manual sync of one camera

`posetrak/db/manual_sync.py` puts a camera that the beacon did not time on the clock of one that it did, from pictures
a person found to show the same moments. `manual_syncs` keeps the moments and no clock. The clock is in a version of
the timing, as fine timing makes them, whose provenance lists the manual syncs under `manual_sync`; the clocks of
the other cameras are copied unchanged. Its model has `source_kind` `manual`, and its frames are `unqualified` with the
reason `manual_sync`, which every display turns into the words "manual sync". No uncertainty is stored.

- **Rate.** Cameras run within some 20 ppm of their nominal rate, while a picture is off by up to half a frame. Over
  a minute, a line through two moments would make the rate wrong by 70 ppm. So the rate is drawn towards the nominal
  one, by half when the moments are about 200 s apart.
- **It follows the timing.** `select_wand_candidate`, the import of a capture and fine timing make the version again
  from the stored moments, for each new timing and on the finer clock of the other camera. A camera that has a clock
  of its own in the new timing keeps that one, and the moments wait.
- **Left out.** `manual_syncs.left_out` says that a camera is not to be timed. It has no time then, so neither
  detection nor tracking uses it.

Request and source JSON use the existing capture-wide native adapter contracts, described in
[Reusable wand integration](../roadmap/features/wand-analysis-contract.md).
The request specifies the measured target and decode profile plus native camera models and video
IDs/paths. Relative paths resolve against the request file. Sources bind the same videos to
camera/chapter IDs, SHA-256, explicit modes and intrinsics. They must agree with the session's
capture membership and calibration. The command does not guess a target, camera mode or
calibration from a filename. Native analysis uses the existing bounded camera-worker orchestration,
then runs numeric exclusion/refit and independent coarse validation in a separate interruptible
child, followed by pure qualification and the existing validated database importer.

The optional decoder must be a compatible `sync-device` checkout/package providing
`rigid-wand-row-clock-v2` and `stop-aware-v2`. Install it with
`pip install /path/to/sync-device` and its dependencies in the Posetrak environment.
The decoder is imported only when decoding or computing missing validation evidence. Pure
bundle admission, summary and selection need no decoder. No registry is opened by this command.

To keep the application away from the user's registry, for example when trying a workflow on a
scratch session, set `POSETRAK_REGISTRY` to a scratch registry file. Both `posetrak` and
`python -m app.ui.main` use it; the application creates the file if it does not exist. Do not redirect
`USERPROFILE` for this: with a Python interpreter installed from the Microsoft Store, the analysis
decode workers of such a process fail ("The handle is invalid" or "Access is denied").

Before decoding, `analyze` loads the capture's stored analyses, because the new result may be
identical to one of them. An analysis whose timing map has another format cannot be identical: it
is not compared, and the progress events and the result (`skipped_analyses`) name it. Any other
unreadable analysis refuses the run as stale inputs.

For authenticated retained artifacts, replace `--request/--sources` with:

```sh
posetrak -s /scratch/session.db --json sync analyze --capture CAPTURE \
  --bundle /data/validated-bundle --output /scratch/retained-run
```

A bundle with existing validation evidence needs no decoding or optimization. Otherwise numeric
validation is computed from retained traces without reopening the videos for decoding. Source
media are still verified against their hashes ([file verification](../roadmap/features/video-ingest-index/design.md#verification-of-a-file-on-this-computer)). Outputs must be outside the immutable
input bundle. A camera failure publishes no database analysis and changes no selection. Existing
native diagnostics or failed scratch directories remain for diagnosis; retry failed runs with a
new output directory. There is no automatic recovery that promotes incomplete camera results.

Unchanged reruns reauthenticate source bytes, host mode/intrinsics, artifacts and qualification.
They reuse the same analysis row, including when a new output directory is used for the same
bundle. A successful run writes `run.json`, `summary.json` and `summary.txt`. Reuse of a run directory
requires the same request, sources, complete host bindings and artifact identities; changes are
reported as stale. New requests need a new output directory. A new valid candidate appends a new
configuration; older configurations and any existing selection remain unchanged. No source,
request or artifact is mutated to repair a stale result.

## Create a wand timing in the UI

**Find timing…** or **Time again…** on the capture page opens the **Timing** window, which runs the same analysis on the open session. The dialog
takes a wand target file (or a decode request, whose target and options are used) and builds the
request and sources from the capture's videos, camera modes, intrinsics and stored hashes, so no
JSON is written by hand. A video lacking one of these is listed with the reason and cannot be
chosen; one file per camera is supported. With a static target the cameras are timed quickly, as by `sync analyze`,
and `whole_fallback.analyze` then reads the video of a camera whole where its quick timing failed for want of
pictures. **Read whole videos** reads all of them whole, as is always done for a moving wand.
A moving wand fits each camera's readout; for a static target the stored readout of each camera's mode is passed (see [Static targets](#static-targets-and-the-camera-readout)). The analysis
directory is created beside the session and must be kept: selecting the result needs it. The
result is taken into use by itself by the rule of `sync analyze`: when it needs no decision and the capture has no timing that a person selected. Else **Use this timing…** leads to it, also listed under **Details**, **All timings…** on the capture page. Cameras timed before are
not read again (see [One timing per camera](wand-capture-ingestion.md#one-timing-per-camera-and-one-per-capture)); their folders are in
`cameras/` beside the analysis directory and must be kept too. An earlier analysis that was not
compared is named in the result. To keep the application away from the user's registry, set
`POSETRAK_REGISTRY` as described under [Analyze](#analyze).

The page of the window has one line per camera: its length before the start, a bar while it is read, and then
*timed*, or in amber why it is not. *Ready · 4 of 4 cameras* is green only when every camera with a video is
timed; otherwise the headline is an amber *3 of 4 cameras timed*. The target file, the files' facts, check
windows, result folder, stages, ids and shares are behind **Details**.

## Static targets and the camera readout

The decoder's row-clock model has an effective readout per camera (`camera_model.readout_ms` of the
request): fitted when it is `null`, held fixed otherwise. A moving wand spans enough image rows to
fit it. A static target does not: free fits on static targets spread over 0-6 ms and moved clocks by
0.2-1.7 ms (readout error × (target row − 0.5) for targets at 0.27-0.39 of the image height), while
the held-out residuals passed and even shrank. The held-out gate cannot catch this, because the
held-out frames see the same few rows.

- **Static flag.** A target file marks itself `"static": true`. The flag belongs to the target, which
  is the thing that does not move, so a request cannot be built for it with the wrong setting.
  Inferring it from the geometry or the target id would not survive the next board. The
  decoder echoes the target it parsed, which the admission compares with the request's.
  `capture_inputs` therefore keeps the key only when the installed decoder reads it
  (`reusable_wand.decoder_reads_static`). Such a decoder holds a static target's LED positions
  through a hidden marker, refuses or splits a target that moved, and decodes every held frame,
  with all frames outside its fitting windows as held-out frames (sync-device's
  `doc/standalone-wand-decoder.md`, "Static targets"). Its held frames that pass the per-frame gates
  become observed support, where the moving-wand window plan left most of them
  `outside_tested_envelope`. An older decoder gets the request without the key and analyses the
  target like a moving wand with fixed readouts. The stored first pass keeps a static target's scan
  poses (`scan_pose`), which the held positions are fitted from.
- **Storage.** `camera_mode_readouts` (registry schema, so in the registry and every session) holds
  one readout per camera mode with its source: `user`, or `wand-analysis` with the analysis id.
  It is a table of its own and not columns of `camera_modes`: a stored wand analysis snapshots the
  whole mode row in its host binding and refuses to load when that row changes. A readout set after
  the analysis would otherwise invalidate it. The session's row is the one an analysis reads.
  `posetrak sync readout set|keep` writes the session and, when it holds the mode, the registry.
  Copying a mode from the registry into a session copies its readout when the session has none.
  Session transfers leave the table out. A stored timing keeps its readout in its own time map, and
  a differing value in the destination must not block an import.
- **Use.** For a static target each camera model gets its mode's readout and a provenance suffix
  naming the value and its source. The value is part of the request, the candidate identity and the
  stored time map. A moving target's request is unchanged whether or not readouts are stored.
- **Missing value.** A camera whose mode has no readout is refused: `source_problems` lists it, the
  dialog cannot select it and warns, the command line prints a warning and skips it, and
  `capture_inputs` raises for an explicit list. A warning with a marked result would still store a
  fine-looking clock that extrinsics and tracking use without seeing the mark, off by up to the
  1.7 ms above, against a held-out p95 of 0.1-0.3 ms.
- **Keeping a fit** is one explicit command, not automatic. Fits of one mode differ between moving
  analyses by up to 5 ms (single-camera fits of 4.8-9.6 ms for one mode). Keeping the latest automatically
  would make a static clock depend on which analysis ran last, also on scratch copies. `keep`
  takes, per mode, the median of the fits of cameras with all domains fine. Each fit must lie
  strictly inside the decoder's 0-12 ms bounds, and the fits must agree within 2 ms. It skips
  cameras that were given their readout. It cannot recognize a static analysis made from a
  hand-written request without readouts. Such an analysis must not be kept.


## Static beacon survey and target choice

A static beacon built without a drawing is surveyed from the capture (`posetrak beacon calibrate`,
library `posetrak/analysis/beacon_survey.py`). No calibration video and no room markers are needed:
a marker body of known geometry, normally the unlit T-wand, rests in view for a moment.

- **Static solve.** Per camera, the median ArUco corners over the moment (every sixth frame, a
  marker counts from three detections). Unknowns: the camera poses (intrinsics as stored) and one
  pose per beacon tag at its given side; the world is the resting body's frame, so there is no
  gauge freedom. Cameras that see the body start from PnP on it, tags from IPPE on a posed camera,
  and further cameras from the tags they see, until nothing grows; one robust least-squares fit
  (soft L1, 1 px) then refines everything. A second fit with each tag's side free is only reported,
  as a check of the given size; the target uses the given size. The body links cameras that see
  different faces and no common tag, and sets the scale.
- **LED centres.** Every frame of the moment feeds a max-minus-min image (smallest colour channel);
  the blinking LEDs are what changes. Per camera and bank, the changed pixels within four tag sides
  of the tag, nearer to it than to any other beacon tag that camera sees and outside the tag
  itself, are thresholded at half their maximum and fitted with a weighted line. The brightness
  profile along the line, as the maximum across a narrow band, has one peak per LED; the 14 highest
  peaks at least 0.6 of the expected pitch apart are refined to the centroid of the bright pixels
  around them. Blooming LEDs merge into one blob, which is why peaks along the line are used
  rather than connected components.
- **Order.** LED 0 is the end on the tag's left seen face on (the side of corners 0 and 3), found by
  projecting the centres on the image direction of the tag's top edge, so the order needs no image
  convention and holds for a tilted camera. A bank wired the other way is marked `--reverse`.
- **Triangulation and refusal.** Each LED is triangulated linearly from undistorted rays and refined
  on reprojection. A bank is refused when fewer than two cameras find its 14 LEDs, or when an
  LED's reprojection error in some camera exceeds 0.25 of that camera's LED pitch in pixels. The
  decoder follows an LED within 0.35 pitch of its predicted place, so this leaves margin; any refused
  bank refuses the whole target, because a target that silently lacks a bank the firmware drives
  looks complete. The report gives per bank the cameras, the LED reprojection rms per camera, the
  worst error over the pitch, the 3-D pitch (min, median, max), the row's length and its straightness
  (off-line rms), plus the corner rms per camera and marker and the fitted tag sizes.
- **Target.** The sync-device target format, `"static": true`, one marker per tag and one bank per
  tag with its firmware bank number; any number of banks. On a two-face beacon (3 and 2 cameras,
  LED pitch 13-33 px) the survey gave LED rms 0.5-1.0 px and a worst error of 0.13 pitch, and the LED
  positions agreed with an independent hand survey of the same moment within 4 mm (one LED 6 mm).
- **Stray pixels.** Single bright pixels away from the strip (noise, reflections) tilt the
  line and stretch it by a pitch, which shifts every LED index. The thresholded pixels are therefore
  joined (dilated by 0.3 tag side, which bridges the gap between LEDs) and only the heaviest group,
  the strip, is fitted.

**Walkaround survey** (`posetrak beacon calibrate-video`, `survey_walkaround` in the same module).
The still survey needs two fixed cameras seeing each bank at once. With fewer cameras, one camera is
walked around the beacon in a separate video with every LED lit (the beacon's all-on mode), the way
the T-wand's own LED geometry was measured.

- **Frames.** Every `--stride`-th frame (default 5). ArUco corners with sub-pixel refinement; a frame
  is used when it shows a beacon tag or an anchor and its tags' edges are sharp: the edge width is
  the tag's contrast (5th to 95th percentile) over its steepest gradient (99th percentile), taken
  across columns and across rows apart with the flatter one counting, since motion blurs only edges
  across the motion; the median over the frame's tags must be at most 4 px (2 for an ideal step; about 3 for sharp 4K action-camera frames).
- **Camera track.** `solve_camera_track` (`posetrak/calibration/video_marker_body.py`, shared with
  the one-camera marker body calibration): per-frame IPPE poses of each tag, the pairwise tag poses
  chained from the reference over the maximum spanning tree of tags seen together, then one sparse
  robust bundle adjustment (soft L1) of every tag pose and every frame's camera pose to the
  undistorted corners, and a second fit without sightings that still fit worse than 3 px or three
  times the median. Frames that see a single tag are posed too. The given tag size fixes the scale.
  The reference is the tag of the lowest bank number, and the target is written in its frame (x
  along the tag's top edge, y up, z out of the tag). Nothing downstream depends on the target's
  frame: the decoder poses the target from the tags each camera sees, and the static hold keeps
  LED pixels, not world positions. Anchors (`--anchor-markers`) are fitted like tags and left out of
  the target; they link faces that no frame sees together, such as two faces back to back. A tag
  that no chain links to the reference refuses its bank.
- **Frames read in parallel.** One process decodes a 4K 120 frames/s video at about 20 frames/s,
  and every frame has to be decoded, as the skipped ones are references of later ones. The sampled
  frames are split into consecutive parts, four per process, each decoded from its nearest keyframe
  in its own process (`--workers`, default one per core, at most 8), OpenCV single-threaded in each.
  A 45 s walkaround (5,400 frames, 1,088 sampled) takes about 2 minutes with 8 processes.
- **LED spots.** White top-hats with line kernels of 0.15 tag sides in eight directions 22.5°
  apart, of which the smallest counts: it keeps what is brighter than its surroundings in every
  direction, the LED spots, and removes bright areas (paper, walls, windows) and thin bright edges,
  into which the kernel along them fits. A round kernel keeps such edges: on the T-wand's all-on
  walkaround a lit plank edge beside the row outshone the LEDs and was taken for the row in most
  frames. The top-hat is taken of both the brightest and the darkest colour channel and the larger
  counts: a coloured diffuser around the LEDs saturates the brightest channel along the whole row
  (a blue channel at 220-255 between the LEDs as on them), while the LEDs' white cores still stand
  out in the darkest channel (about 230 against 60-100 between them). The search runs on a copy of
  the region within 4.5 tag sides of the tag, reduced so the tag side is at most 100 px; every seen
  tag grown by a tenth is blanked. Only the strongest 400 local maxima are kept.
- **The row.** A strip parallel to its tag's top edge maps into the tag's plane (through the
  homography of the tag's corners) as a line parallel to the tag's x axis with evenly spaced LEDs,
  from any viewpoint and however far the strip lies out of the tag's plane: central projection onto
  a plane parallel to a line scales the line uniformly. Every pair of spots at most 15° off x, at
  most 2 × 4 / 13 tag sides apart, seeds a row grown one pitch at a time (a spot within a quarter of
  the pitch of the predicted place, the pitch refitted from the row so far); a row of 14 with an rms
  off an even line of at most 0.12 pitch qualifies. The strip may lie above or below its tag, and
  other tags may lie nearer to it than its own. A row with a spot one pitch beyond either end at
  least 0.9 times as bright (core brightness in the darkest channel) as its median LED is refused as
  ambiguous: a longer row, or this one shifted by an LED. The strip's aluminium end caps (about
  0.85 of an LED) and the glow past its connector (about 0.5) are dimmer. Of the qualifying rows
  the brightest wins. The centres are refined at full resolution to the centroid, within 0.4 pitch,
  of what is brighter than the middle of the darkest and brightest value there, in the darkest
  channel, where the blue halo does not pull them off the core.
- **Triangulation.** Each LED from all its frames with the camera poses fixed: linear start, soft-L1
  fit, then plain fits on the sightings within 0.5 of that frame's image pitch (beyond that it is
  not the LED). Then again only from the frames in which most of the bank's LEDs agreed, so a frame
  whose row was something else drops out whole.
- **Refusal.** Per bank: tag not linked; fewer than 8 agreeing frames; fewer than 3 viewing
  directions 5° apart or a spread under 15°; the row's centre more than four tag sides from its tag
  (a wrong binding); an LED agreeing in under half the frames; the 95th percentile of an LED's
  agreeing errors over 0.25 pitch. The still survey's rule uses the worst camera, which with two to
  four cameras is the same as all of them; over hundreds of frames the worst is set by the odd
  frame, so the walkaround uses the 95th percentile. The report has the frames sampled, used,
  blurred and without tags with the median edge width, the corner rms and frame count per tag, and
  per bank the frames found and agreeing, spread and directions, LED rms, worst p95 over the pitch,
  agreeing share of the worst LED, pitch, length and straightness.
- **Motion.** A slow walk (about 0.3 m/s at 1-2 m) at 120 frames/s moves the image by a few pixels
  per frame; with a short exposure the tags stay sharp. Rolling shutter displaces the LED row
  against its tag by the image motion during the readout between their rows. On a 4K 120 frames/s
  walkaround of the T-wand (one row, 74 agreeing frames, view turning 10-80°/s, median 18°/s), the
  LED residual was 0.03 pitch median at every speed, with no trend (correlation 0.03-0.09), so
  neither rolling shutter nor blur showed at that pace.
- **Viewing angle.** A strip in a diffuser channel shows each LED as the glow on the diffuser, which
  moves against the LED as the view turns. On a beacon walkaround whose views of one face stayed 42°
  to 78° from face on (median 49°), that bank's worst LED p95 error was 0.26 pitch; its views within
  50° alone gave 0.11, while the other face, seen from 19° on, gave 0.15 from all its views. Walk
  past each face straight on.
- **The T-wand's rows** are parallel to their tags within 2°, 0.75 tag sides below them and up to
  2.4 tag sides along them; the rows of banks 1 and 2 run side by side 22 mm apart and no two lie end
  to end, so the row rule above holds for them too.

**Storage.** A surveyed target is a small JSON file in `<session stem>.wand-targets/` beside the
session, next to `<stem>.wand-analyses/`, with its report as `<id>.survey-report.json`. Not a table:
a target is a few kilobytes that only the session's own analyses read, an analysis copies the target
into its request (so a stored timing never depends on the file), and a file keeps the session schema
and its transfer rules unchanged. A target id is never overwritten.

**Choice by tag ids** (`posetrak/analysis/wand_targets.py`). An analysis started without a target
(`sync analyze` without `--target` or `--request`; the dialog when it opens) uses the bundled T-wand
target when the session stores no surveyed target, without reading any video. Otherwise it searches
five frames spread over each video for tags of the stored targets' dictionaries. A stored target
with at least two of its tags seen (all of them if it has fewer) wins, the one with the most tags seen and
then the newest; else the T-wand. One tag is not enough because a fixed room marker may share its id. A beacon wins over the T-wand even when the wand's tags are seen, because a beacon is
surveyed while the wand rests in its view. The dialog fills in the T-wand at once, searches in a
background job while **Start** waits, then fills in the choice with its reason, unless the
user changed the target meanwhile, in which case the reason is shown and the user's target is kept.

## Inspect and select

```sh
posetrak -s /scratch/session.db sync show --capture 40
posetrak -s /scratch/session.db --json sync show --sync-config CONFIG
posetrak -s /scratch/session.db sync select --capture 40
# A "Ready, see notes" result (partial), or one of several:
posetrak -s /scratch/session.db sync select --capture 40 --sync-config CONFIG \
  --accept-unknown-uncertainty --accept-excluded-intervals
```

`--capture` takes the capture number or an id. The single stored timing is chosen; with several the
command lists them and asks for `--sync-config`. The bundle is found where the store recorded it; give
`--bundle` only when it was moved (`run.json` names the original).
Selection revalidates the group and returns a JSON receipt listing every excluded frame interval,
with an exclusive end. `partial` requires both flags; `ready` requires none. The
physical uncertainty of every image-derived timing is unknown, so asking for that acknowledgement for a
`ready` result would tell the user nothing about this one; in a `partial` result cameras may have only
coarse timing and frames are left out, and there the user has something to weigh.
`needs-attention` cannot be selected. No gate is relaxed.

The summaries name cameras/modes, admission reasons, per-camera observed/unsupported counts by
reason, excluded intervals, separate common observed spans and their longest continuous length,
image-derived relative reference and epoch, unknown uncertainty, stage costs and explicit limits.
A sum of separated common spans is not continuous coverage. Numeric residuals demonstrate internal
image-timing consistency, not independently measured physical accuracy. UTC, covariance and physical
systematic uncertainty are not established. No prediction through gaps or extrinsics is supplied.

## Progress, cancellation and exit contract

Progress is JSONL on stderr, with `stage`, optional `capture_id` and per-worker scan/window details.
Stages include authenticate, decode, clock_validation, qualify, store and complete. Final summary
is JSON with global `--json`, otherwise readable text. Ctrl-C exits 130; programmatic callers can
supply `cancelled` and `progress` callbacks. Native workers are cooperatively stopped, then bounded
force-stopped; validation's child is terminated and reaped. The validation stage reports start/end,
not optimizer-iteration progress. BLAS/OpenMP pools in that child are bounded to one thread.

Exit codes: 0 completed (including stored needs-attention diagnostics), 1 refused/failed,
2 CLI usage, 3 stale authenticated inputs, 130 cancelled. Completion is not selection authority;
inspect qualification status. Failed output writes roll back database admission. Selection is its
own atomic transaction. A process killed between file receipt and database commit can leave a
receipt without a row; reuse revalidates and reconstructs admission rather than trusting the receipt.

## Existing consumers and export

`capture_sync_selections` records an explicit capture choice. Existing native consumers do **not**
automatically resolve that pointer. `SessionReader` consumes the `sync_config_id` explicitly bound
to an observation sequence/job; its labelled-point, dot and keypoint readers call frame timing once
per frame, drop unsupported frames and report reasons. The OpenPose loader behaves similarly.
Policy readers refuse unsupported references/capabilities and legacy-only readers reject policy
maps. There is no fallback interpolation/extrapolation through excluded frames. Reading the selected
ID explicitly with `SyncConfigRepository` uses the same production clock implementation in Python
and C++. Existing UI/setup active-sync discovery still excludes policy configurations. The command
does not rebind existing detections, sequences or tracker jobs and is not yet a fully connected
production tracking workflow.

Public session export/import retains the normalized time map, image-derived reference, validation
manifest and qualification but omits the capture selection pointer. An imported result remains
unselected until explicitly revalidated and selected against its source artifacts.

## Capture ingestion integration

After capture finalization has complete files/hashes, membership, exact modes and intrinsics, the
capture ingestion worker can call `analyze` with its explicit session connection, target request,
source bindings and unique output directory. Schedule once per capture, independently of pose,
segmentation and Cutie. Bound concurrent captures as well as the one-to-four camera workers and
aggregate decoder budget; three camera workers with cap 24 is a measured configuration, not an
unbounded default across simultaneous captures. Run the operation off the UI/database event loop,
route cancellation and JSON progress, and serialize the short database admission transaction.
The validation child is sequential after decoding. Its cost and repeated authentication count
against the whole-operation budget of 300 seconds per minute of take.

The automatic hook, which selects a `ready` result when the capture has no selection, is documented in [Capture ingestion](wand-capture-ingestion.md), including bounded retry and restart policy. Future chapter support, and propagation of the selected ID to downstream jobs remain undecided. Pair query, frame-aligned support and consumer changes are not implemented.

## Wand extrinsics stop selection

`app.setup.box_video.scan_stationary_runs()` is the shared low-level marker scan.
Each retained sample carries its decoded native-frame ordinal, centroid and exact
fiducial detections. `find_stationary_windows()` remains the box-calibration
compatibility view and returns the same midpoint ordinals as before.

`app.setup.wand_extrinsics.select_stationary_stop_intersections()` takes camera run
bindings (camera/video/index-space identity, scan run, and native frame period), a
typed `TimeMap`, optional per-camera clock guards, a provisional guard (15 ms by
default), a minimum guarded duration (0.10 s by default), a minimum camera count
(three by default), and an explicit set of accepted timing support classes. The
consumer accepts `observed`, `predicted` and `unqualified` estimates by default when
they have a usable clock model. Callers may restrict the set. Invalid/unusable clock
domains, PTS resets/non-monotonic mappings and mismatched video/index-space identities
remain excluded. It shrinks each interval by its guard and intersects camera subsets.
Intermediate scan samples establish visual stationarity; they need not each have a
timestamp. For each overlap midpoint it asks the typed clock for the nearest native
frame, then verifies source identity, permitted support, run membership, guarded
membership and the one-local-frame-period selection tolerance. The result records
the selected `FrameAddress` per camera, pair spread, guard provenance, support-class
mix per stop, excluded runs and a deduplicated physical-stop count. Support totals are
available by camera subset. Unknown tested bounds use the labelled provisional guard;
they are not represented as measured physical accuracy.

The 013 v2 replay compared same-native-frame clock estimates against prototype frame
edges and measured a 0 ms median offset for all four cameras (maximum absolute
floating-point difference below 1.2e-10 ms). The apparent 0.20 s mismatch was a legacy
prototype merge defect: selector interval 520.445-520.566 s matches raw prototype
intersection 520.445-520.616 s, but that old merge dropped it and reported the next
interval at 520.646-520.766 s. With all three model-backed support classes accepted,
the typed selector returns 28 four-camera and 35 01/03/04 stops, versus 47 / 55 legacy
prototype results (50 / 59 raw intersections). Every selected stop matches a raw
prototype intersection after accounting for the 50 ms endpoint extension; none are
selector-only. The 22 / 24 raw intersections not selected fall below the selector's
100 ms minimum when that unobserved extension is removed. The apparent 0.20 s
mismatch came from the old prototype merge dropping a valid interval. The current
selector's four-camera and 01/03/04 stop sets were assembled and solved in scratch from
exact native PTS. The camera-1 frame is the world gauge and the characterized 0.141 m
anchor marker fixes scale; other marker corners are free per-stop groups in
`run_calibration`.

The 28-stop four-camera solve admitted all selected stops; the 35-stop 01/03/04
selection admitted 34 exact images and rejected one image without the target marker.
The primary four-camera baselines were 2.639, 3.644, 1.360, 4.628, 1.846 and 4.699 m
for pairs 01/02, 01/03, 01/04, 02/03, 02/04 and 03/04. Across primary, alternate and
half-train splits, four-camera baseline changes stayed below 0.7%; held-out
reprojection p95 stayed at or below 4.43 px. The three-camera primary split had a
single held-out outlier at stop 21 (12.29 px in camera 03 and 6.54 px in camera 04);
the alternate split trains on it and its held-out p95 values are 2.20 / 2.50 / 2.17 px.
The evidence localizes the issue to that stop but cannot distinguish corner detection,
wand motion/flex or model uncertainty. Tape comparisons are within -4.74% to +4.42%
for measured pairs. Camera intrinsics remain provisional model-level Hero13 Linear
values, and the 15 ms guard is not an independently measured timing bound. These
scratch results do not add a production solve or persistence workflow.

Synthetic tests cover support-class acceptance/refusal, boundary erosion, unsupported
frames, source identity, resets, changing camera subsets and one-frame offsets.
## Trial refinement

Select the capture wand config before refining a trial. Make a scratch copy if
working with a test session. Then run the dedicated optical pass:

```text
posetrak -s scratch.db sync refine --trial TRIAL --parent PARENT \
    --request request.json --sources sources.json --output refinement-bundle \
    --workers 4 --resource-cap 24
posetrak --session scratch.db trial sync set TRIAL CHILD --reason "Trial optical pass"
posetrak --session scratch.db trial sync show TRIAL
posetrak --session scratch.db trial sync history TRIAL
```

For a capture time range, replace the trial flag with capture ID, start and end.
The range is expressed on the parent shared timeline. Selection uses native
presentation timestamps and separates clock domains. The second pass samples
every requested ordinal. Container decoding may read outside the selected
range to enumerate source identities or reach the optical samples.

The analyser validates its clock and epoch from the measured data. Publication
compares the fit with the parent at native frames and checks relative offsets
over common time. The parent clock supplies the issued timestamps. A new
observation qualifies only when the measured residual and parent displacement
fit inside the existing observed timing gate. The child stores replacement
observed spans and inherits the parent's remaining intervals and tested limits.
Parent and sequence rows stay immutable. The artifact bundle records the
independent fit.

Refine returns the child ID. Add the set-effective flag to move the trial
pointer atomically at publication, or use the separate set command above.
Writes to an unmarked session require explicit live-write authorization.
Tracking uses the trial pointer unless the run supplies an explicit sync
configuration. Transfer copies the sparse child and its parent but leaves the
destination pointer unset.
