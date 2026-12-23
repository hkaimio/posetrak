# Capture folder format

A capture folder is what the capture daemon copies a capture's videos into, and the unit that moves a
capture from the computer at the rig to another one, and back. Every computer keeps its own session
database and takes the capture into it from the folder.

```
capture-034/
  manifest.json              which files are expected from which camera (the copy contract)
  capture.db                 everything about the capture, as a session database (see below)
  capture.json               the capture's ids, name, comments, camera events and camera rows
  gopro13_01/100GOPRO/GX010123.MP4
  gopro13_01/100GOPRO/GX010123.MP4.json   copy sidecar: size, sha256, camera_info
  timing/<candidate id>/     a wand analysis bundle of the capture (request, result, candidate,
                             sources, per video index, evidence and traces), or of one camera that
                             is timed but in none of these
  ...
```

`manifest.json` and the sidecars are described in `python/posetrak/db/capture_folder.py`.

The number is the capture's. A new take gets one that is higher than those of the session and of every
`capture-NNN` folder in the destination, whichever session made it. If the destination cannot be read when the
cameras are armed, the session's own next number is used; should that folder turn out to be another capture's,
nothing is put into it, and copying says so and leaves the videos on the cameras.

## capture.json

Schema id `posetrak.capture-folder.v1`. Written by the daemon when recording starts and rewritten,
through a temporary file and a rename, whenever the capture's name or comments, its camera events or its
videos change, when a bookmark is added, annotated or undone, and when a timing result of the capture is
stored. Written by `posetrak.db.capture_json`.

```json
{
  "schema": "posetrak.capture-folder.v1",
  "capture": {"id": "<uuid>", "number": 34, "label": "Pair grips", "notes": "…", "plan_id": "<sha256>"},
  "session": {"id": "<uuid>", "recorded_at": "2026-12-20", "location": "home"},
  "videos": {
    "gopro13_01": [{"id": "<uuid>", "camera_instance_id": "<uuid>", "file": "100GOPRO/GX010123.MP4", "sha256": "…",
                    "intrinsics_calibration_id": "<uuid>"}]
  },
  "events": [{"camera_instance_id": "<uuid>", "start_cmd_ts": "…", "start_ack_ts": "…", "start_confirm_ts": "…",
              "stop_cmd_ts": "…", "stop_ack_ts": "…", "stop_confirm_ts": "…", "confidence": "confirmed",
              "status": "ok", "notes": null, "camera_mode_id": "<uuid>", "settings_json": "{…}"}],
  "cameras": {
    "camera_models": [{"id": "…", "manufacturer": "GoPro", "model_name": "Hero13", "sensor_size": null}],
    "camera_modes": [{"id": "…", "camera_model_id": "…", "width_px": 3840, "…": "…"}],
    "intrinsics_calibrations": [{"id": "…", "fx": 1500.0, "dist_coeffs": {"base64": "…"}, "…": "…"}],
    "camera_mode_readouts": [{"camera_mode_id": "…", "readout_ms": 7.6, "…": "…"}],
    "camera_instances": [{"id": "…", "camera_model_id": "…", "serial_number": "…", "label": "gopro13_01"}]
  },
  "bookmarks": [{"id": "<uuid>", "source": "daemon", "pressed_utc": "2026-12-20T10:41:07.412+00:00",
                 "pressed_ago_ms": 0, "note": null, "created_by": "web:phone", "created_at": "…",
                 "updated_at": "…", "deleted": 0, "plan_id": "<sha256>", "topic_id": "kote-gaeshi"}],
  "plans": [{"id": "<sha256>", "name": "Aikido pairs", "kind": "shot_list",
             "topics": [{"id": "kote-gaeshi", "label": "Kote-gaeshi", "hint": "both sides"}],
             "derived_from": null, "created_at": "…"}],
  "timing": [{"bundle": "timing/<candidate id>/", "candidate_id": "…", "sync_config_id": "<uuid>",
              "state": "ready", "selected": true, "selected_by": "daemon",
              "fingerprint": {"candidate_sha256": "…", "time_map_sha256": "…", "artifacts_sha256": "…",
                              "request_sha256": "…", "detector_fingerprint": "…",
                              "decoder": {"package": "sync_device", "version": "…", "algorithm": "…",
                                          "sources_sha256": "…"},
                              "sources": {"<video id>": {"camera_id": "<uuid>", "sha256": "…", "mode_id": "<uuid>",
                                                         "intrinsics_calibration_id": "<uuid>"}}}}]
}
```

| Key | Meaning |
|---|---|
| `capture` | the `captures` row: id, number, label (name), notes (comments) and `plan_id` (the capture's plan; null: none) |
| `session` | the session the capture was recorded in, kept as provenance; the importing computer links the capture to its own session |
| `videos` | per camera folder, the registered videos: `capture_videos.id`, the camera, the path relative to the camera folder, the SHA-256 and the lens calibration the video uses (`intrinsics_calibrations.id`, its row in `cameras`; null: none) |
| `events` | the capture's `capture_events` rows (start and stop times on the daemon's clock) |
| `cameras` | a snapshot of the registry rows describing the capture's cameras, as table name -> rows; columns as in `registry_schema.sql`. Byte values are `{"base64": "…"}`. The undistortion maps of a lens are left out (they are rebuilt from the lens) |
| `bookmarks` | the capture's `capture_bookmarks` rows without `capture_id` (columns in `session_schema.sql`), undone ones included as tombstones (`deleted: 1`); a press of a plan's topic button has `plan_id` and `topic_id` |
| `plans` | every plan the capture or a bookmark names, as `capture_plans` rows with the topics as a list (`posetrak/db/capture_plans.py`); a plan's id is the SHA-256 of its content, and import refuses one whose id does not match |
| `timing` | one entry per wand analysis bundle in `timing/` that is stored in the session: the bundle's path, its candidate id, the `sync_configs.id` it is stored as on the capture computer (provenance only), `state` (the qualification: `ready`, `partial`, `needs-attention`), `selected` (whether it was the capture's selected timing there when the file was written), `selected_by` (who chose it: `manual` a person, `daemon` or `import` automatically; null when not selected; absent in older files, which means a person) and `fingerprint`, what the result depends on: the candidate's and time map's hashes, the hash of the bundle's artifact list, the request (target and options), the marker detector, the decoder that made it (null for a bundle made before results recorded it) and per video the source hash, camera mode and lens it was analysed with |

Credentials and network names live in registry-only tables (`registry_private_schema.sql`) and are never
written.

## capture.db

A session database (`session_schema.sql`, version in `PRAGMA user_version`) that holds exactly one capture.
It is written by itself (see [below](#when-it-is-written)) or with `posetrak capture write-folder --capture N`,
which also brings `capture.json` and `timing/` up to date.
It is written beside the old file as `capture.db.partial` and takes its name in one step, so a reader never
sees half of it; if a program has the old one open, Windows refuses that and the old file stays. Nobody
works in it. Written and read by `posetrak.db.capture_db`.

| In it | Not in it |
|---|---|
| the capture, its videos, camera events and bookmarks | other captures and what belongs to them |
| its trials, persons, props with their geometry, skeletons and tracker configurations | props, cameras and lenses the capture does not use |
| the modes, lenses, readouts and camera calibration it uses | the undistortion maps of a lens (calculated from the lens) |
| detections, masks, track and dot assignments, keypoint edits, tracking runs | picture caches; detection and tracking runs that are still running, masks open for editing |
| its timings and which one is selected | passwords and network names, local settings |

Paths of files inside the folder are stored relative to it, so the folder can be moved; a video outside it
keeps its full path. A camera calibration made from another capture comes without that capture:
`source_capture_label` names it with its number ("40 Wand dance").

### When it is written

| Written by | When |
|---|---|
| capture daemon | after STOP, after a video is copied, when a timing is finished, and before it stops |
| main application | one minute after the last change, after a finished run, before the session is closed |
| either | when it opens a session whose folder is behind, for example after a crash |

- **Only the session file in charge of a folder writes it by itself**, `capture.json` included: the one that
  recorded the capture or imported the folder, or in which a person used **Write now** or `capture write-folder`.
  It is recorded by its path and computer (`kept_by`, `kept_on`), so a copied or moved session file, and a
  capture from before this was recorded, writes nothing until a person asks. A copy says which file is in charge;
  after **Write now** there, the other one no longer writes to the folder.
- **Nothing is written while a take is recording**, except `capture.json`. The daemon holds the lock file
  `<session>.recording` meanwhile, and a write in progress stops.
- A capture whose last write took more than 10 seconds is written only on closing and with **Write now**.
- One program writes at a time (lock file `<session>.folder-writer`). Both locks end with the program that holds
  them, also when it is killed; the files stay and mean nothing.
- The writer is a program of its own with low priority (`python -m posetrak.db.folder_writer SESSION`). It
  compares a hash of the capture's rows with the one of the last write (`capture_folder_writes`), so it does not
  matter which program changed something, and nothing is written when nothing changed.
- A failed write leaves the old file and is tried again after five minutes.
- A `capture.db` that this session neither wrote nor imported is **not replaced**: it can hold work from another
  computer. The message says to import the folder first. Nothing is imported by itself.

The capture page and the phone show the state: "Folder up to date · 14:32", "Folder: changes not written yet",
"Folder could not be written: reason", "Folder is not kept up to date by this session". `posetrak capture show N`
prints the same. The application's **Show folder** writes what is missing first, if the session is in charge.

### Importing it, also again

Each item keeps its id. The import remembers what each item looked like when it arrived
(`capture_import_rows`), also in the direction back, and compares:

| Here, since the last import | In the folder | Result |
|---|---|---|
| unchanged | changed | the folder's version is taken |
| changed | unchanged | the version here stays |
| changed | changed differently | the version here stays, and it is listed: `Trial 'Ikkyo 2': name differs … [--use-folder ID]` |
| deleted | still there | stays deleted |
| still there | deleted | stays, and is listed |
| never there | new | added |

- `posetrak capture import FOLDER --use-folder ID` takes the folder's version of a listed item, `--use-folder
  all` that of every difference this import finds. A difference is listed as one only the first time; the ID
  still works later. `--dry-run` lists without writing.
- When the capture then moves back, the version that was kept is newer there and is taken.
- Results (timings, detections, tracking runs) never change after they are made: they are only added, and of
  their own rows only the name and notes are compared. A mask revision is added when the ones before it are
  the same here; masks edited on both computers are listed, and those here stay.
- An item that cannot be added, because it refers to something deleted here or its name is taken, never
  stops the others: it is listed, or added under a numbered name.
- A timing a person selected in the folder is selected here too, unless a person selected another one here.
  Otherwise a Ready one is selected when the capture has none.
- Camera, lens, skeleton and configuration rows are added where the session lacks them and never changed.
  They keep the ids the folder has, also where the registry has merged them into others
  (see [Moving cameras between computers](user-guide/moving-cameras.md)); the registry is not written.
- A video that is missing or whose content is not the recorded one is listed and stops nothing.

Afterwards `capture.json` and `manifest.json` add what was put into the folder since `capture.db` was
written: videos, camera events, bookmarks and timings.

**Versions.** An older `capture.db` is upgraded in a temporary copy. One of a newer Posetrak is not read:
the videos, camera events, bookmarks and timings come from `capture.json`, and the import says to update
Posetrak to get the trials and calibrations. Importing again after the update brings them.

**Video ids.** The id of a video is calculated from the capture's id, the file's size and its first and last
megabyte when it is added (`posetrak.db.db.video_id_for`), so the same file added on two computers is one
video, also before its hash is known. The import compares the full hashes, and calculates one that is missing.
A video with an id from an earlier version keeps it; the import recognises its content under another id and
lists it instead of adding it twice.

## Import without capture.db

`posetrak capture import FOLDER` registers the videos of `manifest.json`. When `capture.json` is present it
also:

- keeps the capture id and the video ids, so that what refers to them (bookmarks, events, a timing result
  carried in the folder) refers to the same rows on both computers;
- takes the capture's name and comments (a name or comment already given on the importing computer is
  kept) and adds its camera events;
- adds the snapshot's camera rows that the session lacks to the session, so a camera unknown to the
  registry comes with its model, modes and lenses; with `--to-registry` it also adds the rows the registry
  lacks to the registry. A row is never changed. A row that the registry probably has under another id is
  reported with the command that merges the two, and a row merged into another one is not added again (see
  [Moving cameras between computers](user-guide/moving-cameras.md));
- refuses a video whose SHA-256 differs from the one `capture.json` records for its id;
- merges bookmarks by id: a new one is added, a tombstone undoes the local copy and an undone bookmark
  never comes back, and a note fills only an empty note;
- adds the plans to the session and gives the capture its plan, unless one was chosen for it on the
  importing computer (`posetrak plan choose`); with `--to-registry` the plans also go to the registry. The
  result names the capture's plan (`plan: NAME (ID)` or `plan: none`).

- gives each video the lens calibration `capture.json` records for it, when the session or the registry
  has it as a calibration of the video's mode (the snapshot brings it), else the mode's default lens;
- stores each bundle of `timing` after the videos, in the same transaction (see below).

A video that `manifest.json` lists but the folder lacks is named and left out; the result says "videos of 3
of 4 cameras" and names the others (see [Missing videos](#missing-videos)). A file that is there but differs
from its sidecar still refuses the folder.

Importing the same folder again adds only what is new, such as a video that has arrived since. Without `capture.json` import works from the
manifest alone and a camera unknown to the session and the registry is refused.

## Missing videos

`posetrak.db.missing_videos.capture_cameras` says how each camera of a capture stands; the commands, the
capture daemon's page and the application show what it returns. The cameras are those the daemon told to
record the capture (`capture_events`), those `manifest.json` lists and those with a video. A capture that was
not made by the daemon has only the last kind, so there a video is missing only when its file is gone. A
camera that was started by hand is not expected, but its video can be added at any time.

| State | When |
|---|---|
| `video` | a video of the camera is there and not damaged; further files that are missing are named |
| `copy_failed` | `manifest.json` lists a file that never arrived, or only a part of it did |
| `missing` | nothing was copied, the file is gone or damaged, or it is there but not in the session |
| `skipped` | a person said that no video will come (`capture_events.skipped_at`) and there is none |

A skip is a change like any other: `capture.db` carries it. A video of the camera, whichever way it is added,
ends it. The daemon does not offer to copy a skipped camera's files again.

`manifest.json` holds the size of each file the camera listed under `sizes` (`{file: bytes}`), also of those
that were not copied. A folder without it is read as before.
A camera that could not be read after the take has no `files` but `before`, the videos that were on it when it was
armed; the capture daemon uses it to tell the take's video later, and other readers can ignore it.

**Finding a video.** `capture find-videos --capture N FOLDER` looks through a folder or a card and proposes
files, the strongest evidence first. It adds nothing.

| Evidence | Shown as |
|---|---|
| content of a video the capture has, or name and size (or hash) of a listed file | yes |
| the camera's serial number and the length of the take | yes; "?" when several files fit |
| the serial number, when the length of the take is not known | ? |
| length, with or without the time of day | ? |
| time of day | ? |

The length may differ by 3 s from the time between start and stop. The time of day may differ by 5 minutes and
any number of whole hours below 14, because a camera's clock is often in another time zone or not set. A file
with another camera's serial number, of another length, or shorter than the listed file of its name is not
proposed. GoPro and Insta360 cameras write their serial number into the file; phones do not. It matches only
when the registry has the camera's serial number.

**Adding a video.** `capture add-video --capture N --camera LABEL --file PATH` refuses a file that is not
proposed for one of the reasons above, or that the capture has already, unless `--force` is given. It copies
the file to `<camera>/<path on the camera>` under a temporary name (`.partial`), compares the SHA-256 of the
copy with the original's, and only then gives it its name; a file that is there already is never replaced. The
copy gets a sidecar and its place in `manifest.json`. With `--in-place` the file is used where it is, and does
not come along when the folder is moved; a file inside another capture folder can only be copied. The file of a video the capture knows comes back under the same id.

**In the application** the same is on the capture page: a line says how many cameras have no video, and "Find
videos…" (or "Missing videos…" under Advanced) opens a window with every camera and its state. A file can be
chosen for a camera, a camera skipped, and a folder or card searched; the matches that the table above calls "yes" are
ticked, and nothing is added before the person presses Add. A card or drive that is connected while the window
is open is offered for searching. A file on a card is always copied. A file that seems to be of another take or
camera is added only after a question. "Add video…" of the manual timing window does the same for any camera of
the session or the registry. **File > Open capture folder…** runs `capture import` for the chosen folder, or for
every capture folder directly in it, and lists the differences so that the folder's version can be taken.

## Timing results

When the daemon's wand ingestion stores a result in its session, the daemon copies the result's bundle
into `timing/<candidate id>/` (checked against the stored artifact hashes before it takes its name) and
rewrites `capture.json`. The daemon's operational sidecars and scratch (`<session>.wand-ingestion/`:
state files, attempt folders, the analysis' session copy) never move.

Import stores each listed bundle through `store_wand_candidate`, which authenticates the bundle without
the decoder or the media and checks its sources against the capture's videos. The result line names the
bundle (`timing <candidate id>`), the state in words and where it was analysed. Then:

| Case | What happens |
|---|---|
| The videos are the analysed ones | the time map and the qualification are stored; the manifest's `carried` record keeps what the folder said, the bundle's path on this computer (selection reads the bundle from there, so the capture folder stays where it was imported from), the lens notes and the decoder identity |
| A video's hash, camera or mode differs, or a video is missing | not imported; one line per video says why, and the line offers `posetrak sync analyze` to analyse the timing here |
| The bundle's files differ from the `artifacts_sha256` listed | not imported, with that reason |
| A video uses another lens than the one analysed | imported, with a note naming both lenses. The lens is an input of the LED search (tag pose, LED projection), not of the clock fit, so it is never a reason to refuse a timing result. Admitting an analysis on the computer that ran it keeps the strict lens check: there a changed lens means the analysis ran on inputs that are no longer the capture's |
| Made by another or an older decoder | imported as it is (the bundle is self-contained evidence); the line names the decoder it was made with and this computer's |
| usable without a decision (see [Automatic selection](architecture/wand-capture-ingestion.md#automatic-selection)) | the capture's selected timing becomes this result, unless a person selected one on the importing computer or the selected one covers a camera that this one lacks. Of several, the one with `selected` goes first. The output line says what was selected and why |
| any other | imported unselected, also when it was `selected` on the capture computer; select it with `posetrak sync select --capture NUMBER` |

Importing again stores nothing new: the same time map is recognised and reused.

Every camera in these bundles is stored as a `camera_timings` row too, and so is a camera whose bundle is in
`timing/` but in no listed result (one that was left out, or finished before the analysis was stopped). An
analysis on the importing computer therefore reads only the videos of the cameras that are not timed yet.
