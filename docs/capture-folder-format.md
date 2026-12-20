# Capture folder format

A capture folder is what the capture daemon copies a capture's videos into, and the unit that moves a
capture from the computer at the rig to another one. Every computer builds its own session rows from it;
session databases themselves are not copied.

```
capture-034/
  manifest.json              which files are expected from which camera (the copy contract)
  capture.json               the capture's ids, name, comments, camera events and camera rows
  gopro13_01/100GOPRO/GX010123.MP4
  gopro13_01/100GOPRO/GX010123.MP4.json   copy sidecar: size, sha256, camera_info
  ...
```

`manifest.json` and the sidecars are described in `python/posetrak/db/capture_folder.py`.

## capture.json

Schema id `posetrak.capture-folder.v1`. Written by the daemon when recording starts and rewritten,
through a temporary file and a rename, whenever the capture's name or comments, its camera events or its
videos change, and when a bookmark is added, annotated or undone. Written by `posetrak.db.capture_json`.

```json
{
  "schema": "posetrak.capture-folder.v1",
  "capture": {"id": "<uuid>", "number": 34, "label": "Pair grips", "notes": "…", "plan_id": "<sha256>"},
  "session": {"id": "<uuid>", "recorded_at": "2026-12-20", "location": "home"},
  "videos": {
    "gopro13_01": [{"id": "<uuid>", "camera_instance_id": "<uuid>", "file": "100GOPRO/GX010123.MP4", "sha256": "…"}]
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
             "derived_from": null, "created_at": "…"}]
}
```

| Key | Meaning |
|---|---|
| `capture` | the `captures` row: id, number, label (name), notes (comments) and `plan_id` (the capture's plan; null: none) |
| `session` | the session the capture was recorded in, kept as provenance; the importing computer links the capture to its own session |
| `videos` | per camera folder, the registered videos: `capture_videos.id`, the camera, the path relative to the camera folder, the SHA-256 |
| `events` | the capture's `capture_events` rows (start and stop times on the daemon's clock) |
| `cameras` | a snapshot of the registry rows describing the capture's cameras, as table name -> rows; columns as in `registry_schema.sql`. Byte values are `{"base64": "…"}`. The undistortion maps of a lens are left out (they are rebuilt from the lens) |
| `bookmarks` | the capture's `capture_bookmarks` rows without `capture_id` (columns in `session_schema.sql`), undone ones included as tombstones (`deleted: 1`); a press of a plan's topic button has `plan_id` and `topic_id` |
| `plans` | every plan the capture or a bookmark names, as `capture_plans` rows with the topics as a list (`posetrak/db/capture_plans.py`); a plan's id is the SHA-256 of its content, and import refuses one whose id does not match |

Credentials and network names live in registry-only tables (`registry_private_schema.sql`) and are never
written.

## Import

`posetrak capture import FOLDER` registers the videos of `manifest.json`. When `capture.json` is present it
also:

- keeps the capture id and the video ids, so that what refers to them (bookmarks, events, a timing result
  carried in the folder) refers to the same rows on both computers;
- takes the capture's name and comments (a name or comment already given on the importing computer is
  kept) and adds its camera events;
- adds the snapshot's camera rows that the session lacks to the session, so a camera unknown to the
  registry comes with its model, modes and lenses; with `--to-registry` it also adds the rows the registry
  lacks to the registry. A row is never changed;
- refuses a video whose SHA-256 differs from the one `capture.json` records for its id;
- merges bookmarks by id: a new one is added, a tombstone undoes the local copy and an undone bookmark
  never comes back, and a note fills only an empty note;
- adds the plans to the session and gives the capture its plan, unless one was chosen for it on the
  importing computer (`posetrak plan choose`); with `--to-registry` the plans also go to the registry. The
  result names the capture's plan (`plan: NAME (ID)` or `plan: none`).

Importing the same folder again adds only what is new. Without `capture.json` import works from the
manifest alone and a camera unknown to the session and the registry is refused.
