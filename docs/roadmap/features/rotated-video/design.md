# Rotated recordings

A recording may state that its picture is to be shown turned by 90, 180 or 270 degrees: a phone
held in portrait or upside down, or a camera mounted that way. This design covers using such
recordings in every capture, including captures timed with the optical wand. Paths below are
relative to `python/`; `sd:` is `host/sync_device/` of the sync-device repository.

## Image convention

**All pixel coordinates, picture sizes, intrinsic calibrations and images refer to the upright
picture: the decoded picture turned clockwise by the rotation the file states.** An unrotated file
is unchanged by this.

It is the convention the manual-sync path already uses (`posetrak/detection/frame_source.py`,
`posetrak/detection/proxy_cache.py`, and OpenCV's automatic rotation, on by default), and
therefore the one of stored 2-D observations, segmentation masks and of calibrations made in the
application (`app/setup/intrinsics_calib_dialog.py` reads frames with OpenCV and stores the size of
the upright picture). The native path has stored nothing for rotated files, because it refuses them.

## Current behaviour

Measured with generated files, OpenCV 4.13, PyAV 17 (FFmpeg 8), against the FFmpeg command line.

| Decode site | Used by | Rotated MP4 today |
|---|---|---|
| `posetrak/analysis/native_video.py` `VideoFrames` | wand sync, refinement, validation, video index, time-map pose and marker detection, policy review reads | refused |
| `posetrak/detection/frame_source.py` | pose, hand and marker detection, rig calibration, box video | rotated |
| `posetrak/detection/proxy_cache.py`, `app/pose/frame_service.py` | proxy cache, scrubbing | rotated |
| `app/setup/review_frame_reader.py` | time-map review, Cutie, hand re-detection | no check; unreachable without a time map |
| `posetrak/calibration/wand_extrinsics.py` (exact frames), `app/setup/wand_extrinsics_dialog.py` (preview) | wand extrinsics, floor stops | rotated from the stream tag only; a display matrix is ignored |
| `cv2.VideoCapture`: `app/pose/{cutie_worker,cutie_init_panel,frame_cache,frame_view,finalise,wide_crop_cache}.py`, `app/setup/{frame_cache,video_reader,video_probe,intrinsics_calib_dialog,led_sync,page_sync}.py`, `app/ui/{content_panels,hand_redetect_worker}.py`, `posetrak/calibration/video_marker_body.py` | manual-sync review, masks, calibration, sizes | rotated by OpenCV |
| `pipeline/capture/mode_detect.py` (exiftool) | camera-mode choice on registration | compares the **stored** size, unlike the wizard (`app/setup/page_shots.py`), which compares the upright one |
| `posetrak/db/video_export.py` (`ffmpeg -c copy`) | clip export | rotation tag is kept |
| `sd:wand_decode.py`, `sd:file_input.py`, `sd:scan_experiment.py` | standalone decoder and tools | **accepted, analysed unrotated**: they test a stream tag that MP4 files no longer carry |
| `sd:posetrak_sync.py` `index_video`, `sd:video.py` | frame times only | no check |
| C++ | decodes no video | not affected |

Further defects:

- A mirrored picture is read as a rotation (horizontal flip as 180, transpose as 90) or as
  unrotated (vertical flip, which the native path also accepts). An angle such as 45 degrees is
  ignored.
- OpenCV does not apply a Matroska display matrix, PyAV paths do.
- The stream tag is looked up as `rotate`; Matroska reports `ROTATE`.
- The OpenCV fallback of `iter_frames` rotates twice.

`tools/` and `pipeline/` (other than `mode_detect`) are standalone scripts and stay as they are.

## Reading the orientation

One function in `native_video.py` decides it from a decoded frame and its stream:

- display matrix (MP4 track header, Matroska projection, codec display orientation): must be a pure
  rotation by 0, 90, 180 or 270 degrees; translation terms are ignored;
- stream tag `rotate` (any letter case), clockwise degrees: same set;
- both present and different: refused.

Refusals name the file and the reason: `mirrored picture`, `rotation of N degrees`, `scaled or
skewed picture`, `conflicting rotation information`, `rotation changes within the file`. The native
decoder checks every frame. Registering a video (wizard and daemon) makes the same check, so such a
file is refused when it is added.

sync-device does not import Posetrak, so it holds its own copy of the function (about 30 lines).
A Posetrak test runs both on the same generated files.

## Applying and recording it

| Place | Change |
|---|---|
| `NativeImage.bgr(region)` | `region` is in upright coordinates: map it to the stored picture, crop, convert, rotate. Pixel values equal "convert, then `cv2.rotate`", as on the manual path |
| `FrameIdentity.width/height`, `NativeView`, video index size | upright size |
| `transform_id` (frame ledger, `video_stream_indexes`, `detection_video_spaces`, marker caches) | `native-v1` for 0 degrees; `native-rot90-v1`, `native-rot180-v1`, `native-rot270-v1` otherwise (degrees clockwise). Code that compares with the literal `native-v1` takes the file's id |
| OpenCV sites | one small `VideoCapture` subclass beside the function: automatic rotation off, same rotation and size as the native decoder |
| `frame_source`, `proxy_cache`, `wand_extrinsics`, its dialog, `ReviewFrameReader`, `check_parity` | use the function |
| `mode_detect` | upright size |
| Wand request | per video `image_rotation_deg`, omitted when 0 |
| `sd:wand_fitting.py` | rolling-shutter row (below) |

**Rolling shutter.** The wand clock fit models exposure time along sensor rows and takes the image
`y` as the row. In an upright picture of width `W` and height `H` the row fraction is `y/H` (0),
`(W-1-x)/W` (90), `(H-1-y)/H` (180), `x/W` (270), and the reference row count is the stored height.
Without this a rotated camera gets a wrong readout model and biased frame times.

Separately, a stored readout calibration of a time map (`temporal_calibration`, Python and C++) is
defined for `native-v1` pixels only. Nothing writes one; it stays unsupported for rotated videos.

**Reuse of stored results.** The rotation is part of the file's bytes, so a re-tagged file has a
new SHA-256. The `transform_id` additionally keeps apart results made from the same bytes in
another orientation (standalone analyses made from the unrotated picture): its ledger id differs,
so import and producer checks refuse them. The wand request is checked against the file's
orientation when it is imported.

## Intrinsic calibrations

A calibration is valid for the upright picture it was made from. Its orientation is not recorded.

- Calibration image size or camera-mode size equal to the video's size with width and height
  exchanged: refused by wand sync preflight, wand extrinsics and detection start, with "calibration
  is for a W×H picture, the video is H×W after rotation; use a camera mode and calibration made in
  this orientation". Wand sync also checks the calibration's own size against the mode (it checks
  the mode only today).
- Portrait and landscape recordings of a camera are separate camera modes.
- 0 against 180, and 90 against 270, have equal sizes and **cannot be detected**. The calibration
  must be recorded with the camera turned the same way. Using an upright calibration for an upside
  down recording shifts the principal point by twice its offset from the centre, which for typical
  4K calibrations is 10 to 60 pixels. A rotated video is reported with this assumption wherever
  calibration is checked.
- Intrinsics are not rotated automatically (see open question 1).

A camera that turns the pixels itself and writes no rotation information cannot be recognised.

## Existing data

- Unrotated files: no rotation code runs; same pixels, sizes, ledger ids, index ids and request
  documents. Stored first passes of a wand analysis are rescanned once, because their key covers
  the decoder code.
- Rotated MP4/MOV on the manual-sync path: same pictures as before.
- Mirrored or oddly angled files, previously accepted, are now refused.
- A time map imported from a standalone analysis of a rotated file no longer verifies; its
  coordinates do not match the upright calibrations, so it must be analysed again.
- **No migration**: `transform_id` and size columns exist and have no value constraint. Their
  schema comments are extended with the new ids.

## Tests

- Generated files (asymmetric pattern): 90, 180, 270 by display matrix (MP4, Matroska) and by
  stream tag (Matroska, NUT); mirrored, 45 degrees, scaled, conflicting: refused by name.
- Native decoder, `iter_frames`, proxy cache, review reader and the OpenCV subclass give identical
  pixels and size, equal to FFmpeg's orientation; crops equal slices of the full upright picture.
- Video index, ledger id and parity for rotated and unrotated files; unrotated ids equal to values
  recorded from the current code.
- sync-device: orientation function; row fraction for four rotations; a synthetic observation set
  rotated by each angle gives the same clock.
- Intrinsics refusal for exchanged sizes.
- Recording check (heavy slot): a short cut of one project camera re-tagged by stream copy for 90
  and 180 degrees, with intrinsics rotated by the test script, against the uncut orientation:
  pixels equal after rotation, marker corners equal after mapping, frame times compared.

## Overlap with unmerged work

| Branch | Files this design also changes |
|---|---|
| Posetrak `feat/wand-reuse` | `posetrak/analysis/reusable_wand.py`, `posetrak/analysis/wand_capture.py`, `tests/analysis/test_wand_capture.py`. Its first-pass key hashes `native_video.py`, so the function is covered |
| sync-device `feat/wand-reuse` | none (`wand_decoder.py`, `wand_tracking.py` are not changed) |
| Posetrak `fix/floor-stops` | `posetrak/calibration/wand_extrinsics.py`, `app/setup/wand_extrinsics_dialog.py`, `app/ui/content_panels.py` |
| Posetrak `ux/dead-ends` | `app/setup/wand_extrinsics_dialog.py`, `app/ui/content_panels.py` |

Expected size: about 450 changed lines without tests, over both repositories.

## Open questions

1. **Calibration orientation.** Proposed: as above, no schema change; the operator calibrates in
   the recording orientation. Alternative: record the rotation with each calibration (new column,
   migration) and derive a rotated calibration when it differs, which lets one upright calibration
   serve an upside down camera. That is a separate, larger change (registry, calibration dialog, a
   way to create the derived calibration).
2. **Stream tag without display matrix.** FFmpeg and OpenCV players ignore it. Proposed: honour it,
   so a Matroska or NUT file carrying only the tag is turned.
3. **Standalone sync-device tools.** Proposed: the wand decoder and frame index support rotation;
   `file_input` and `scan_experiment` only refuse correctly.
