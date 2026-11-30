# Rotated recordings

A recording may state that its picture is to be shown turned by 90, 180 or 270 degrees: a phone
held in portrait or upside down, or a camera mounted that way. Such recordings are usable in every
capture, including captures timed with the optical wand. Paths below are relative to `python/`;
`sd:` is `host/sync_device/` of the sync-device repository.

## Image convention

**All pixel coordinates, picture sizes, intrinsic calibrations and images refer to the upright
picture: the decoded picture turned clockwise by the rotation the file states.** For an unrotated
file this is the decoded picture.

OpenCV applies the same turn by default, so stored 2-D observations, segmentation masks and
calibrations made in the application (`app/setup/intrinsics_calib_dialog.py` reads frames with
OpenCV and stores the size of the upright picture) are in this convention.

## Accepted orientations

The rotation is the display matrix of an **MP4/MOV** track header, which phones and cameras
write. One function (`frame_rotation` in `posetrak/analysis/native_video.py`) decides it from a
decoded frame and its stream. Everything else is refused, naming the file and the reason:

| Reason | Meaning |
|---|---|
| `mirrored picture` | the matrix has a negative determinant (horizontal or vertical flip, transpose) |
| `rotation of N degrees` | not a multiple of 90 |
| `scaled or skewed picture` | not a pure rotation |
| `conflicting rotation information` | a stream tag `rotate` disagrees with the display matrix |
| `rotation stated in a … file; only MP4/MOV recordings may be rotated` | display matrix or stream tag in another container: not every reader applies it (OpenCV ignores a Matroska display matrix) |
| `rotation changes within the file` | the native decoder checks every frame |

Translation terms of the matrix are ignored. Registering a video (wizard, "Add video", CLI and
capture daemon) makes the same check, so such a file is refused when it is added.

sync-device does not import Posetrak and holds its own copy of the function (`sd:video.py`). A
Posetrak test runs both on the same generated files.

## Where the turn is applied

| Reader | Used by |
|---|---|
| `posetrak/analysis/native_video.py` `VideoFrames`, `NativeImage` | wand sync, refinement, validation, video index, time-map pose and marker detection, policy review reads |
| `posetrak/detection/frame_source.py` | pose, hand and marker detection, rig calibration, box video |
| `posetrak/detection/proxy_cache.py`, `app/pose/frame_service.py` | proxy cache, scrubbing |
| `app/setup/review_frame_reader.py` | time-map review, Cutie, hand re-detection |
| `posetrak/calibration/wand_extrinsics.py`, `app/setup/wand_extrinsics_dialog.py` | wand extrinsics, floor stops, previews |
| `video_index.check_parity` | index verification |
| `cv2.VideoCapture` | manual-sync review, masks, calibration, size probes: OpenCV's own automatic rotation, identical for MP4/MOV (tested) |
| `pipeline/capture/mode_detect.py` | camera modes are sized as the upright picture, as in the wizard |
| `sd:wand_decode.py` | standalone wand decoder |
| `sd:file_input.py`, `sd:scan_experiment.py` | standalone diagnostic tools: **refuse** rotated files |

Clip export (`posetrak/db/video_export.py`) copies streams, which keeps the display matrix. C++
decodes no video. `tools/` and the rest of `pipeline/` are standalone scripts outside this design.

`NativeImage.bgr(region)` takes the region in upright coordinates, maps it to the stored picture,
crops, converts and turns. Pixel values equal "convert, then turn" on the whole picture.

## Recording the view

`transform_id` (frame ledger, `video_stream_indexes`, `detection_video_spaces`) names the view:
`native-v1` for 0 degrees; `native-rot90-v1`, `native-rot180-v1`, `native-rot270-v1` otherwise
(degrees clockwise; `NATIVE_VIEWS` in `posetrak/sync/values.py`). Frame identities, `NativeView`
and index sizes are upright.

A re-tagged file has other bytes and therefore another SHA-256. The view id additionally keeps
apart timing made from the same bytes in another orientation: storing a wand analysis whose ledger
view differs from the file's upright view is refused. Marker caches of the wand analysis hold only
upright-picture observations and need no view in their key.

## Wand timing

A wand decode request states `image_rotation_deg` for a rotated video and omits it otherwise.
Both decoders refuse a request that disagrees with its file.

The clock fit models exposure time along **sensor rows**. In an upright picture of width `W` and
height `H` the row fraction is `y/H` (0), `(W-1-x)/W` (90), `(H-1-y)/H` (180), `x/W` (270), and
the reference row count is the stored height (`VideoSpec.sensor_rows` and `sensor_height` in
`sd:wand_models.py`). Taking the image `y` as the row would give a turned camera a wrong readout
model and biased frame times.

A stored readout calibration of a time map (`temporal_calibration`, Python and C++) is defined for
`native-v1` pixels only. Nothing writes one; it is unsupported for rotated videos.

## Intrinsic calibrations

A calibration is valid for the upright picture it was made from. Its orientation is not recorded.

- A calibration whose image size is the video's upright size with width and height exchanged is
  refused by wand sync, wand extrinsics and detection start. The calibration's own size decides;
  the camera mode's size is used only when the calibration states none. A camera mode may
  therefore be sized as the stored picture while its calibration is upright, which manual-sync
  detection and tracking use correctly, since they take the calibration's size.
- Wand sync (preflight and analysis) additionally refuses an exchanged camera-mode size, because
  the analysis takes the mode's size as the picture size. Time-map detection requires the mode's
  size to equal the upright picture. Portrait and landscape recordings of a camera are therefore
  separate camera modes for these paths.
- 0 against 180, and 90 against 270, have equal sizes and **cannot be detected**. The calibration
  must be recorded with the camera turned the same way. An upright calibration used for an upside
  down recording shifts the principal point by twice its offset from the centre, typically 10 to
  60 pixels at 4K. Every calibration check of a rotated video states this assumption: in the
  "Problem" column of the wand sync dialog (the video stays selectable), in the progress text of
  wand extrinsics, and in the log at detection start.
- Intrinsics are not rotated automatically. Doing so needs the orientation of each calibration to
  be recorded (a new column) and a way to derive the turned calibration.

A camera that turns the pixels itself and writes no rotation information cannot be recognised.

## Existing data

- Unrotated files: no turn is applied; pixels, sizes, ledger ids, index ids and request documents
  are those of a decoder without rotation support. Stored first passes of a wand analysis, where
  present, are keyed by the decoder code and are scanned again once.
- Rotated MP4/MOV used with manual sync: same pictures.
- Mirrored or oddly angled files, and files of other containers that state a rotation, are refused.
- A time map from a standalone analysis of a rotated file's unturned picture does not verify; its
  coordinates do not match upright calibrations, so the video has to be analysed again.
- **No migration**: the view id and size columns exist and have no value constraint.

## Tests

`tests/analysis/test_rotated_video.py` re-tags a generated H.264 file:

- native decoder, `iter_frames`, proxy decode and OpenCV give identical pixels and size at 0, 90,
  180 and 270 degrees; crops equal slices of the upright picture;
- view id, ledger id and stored index per rotation;
- refusals by name, including rotation stated in Matroska and NUT, in both repositories;
- exchanged calibration sizes;
- review reader, wand request, both wand decoders, and sensor rows independent of the turn.

`tests/db/test_from_wand_analysis.py` covers the ledger view and reference rows of a bundle.

On real footage, a 40 s stream-copy cut of one 4K 120 fps camera, re-tagged 90 and 180 degrees and
analysed with intrinsics turned to match, gives sampled pictures identical after turning, the same
fitted readout time, and frame times within 0.002 ms of the unrotated analysis. Full-frame marker
corners agree in the median; single detections differ by up to 5 px, because marker detection is
not exactly independent of the picture's orientation. This is self-consistency: it shows that the
turn does not change the timing, not that the timing is accurate.
