# Synchronizing videos

*Draft — outline only.*

Cameras record independently, so their video frames aren't captured at
the same real-world moments (each has its own start delay, and frame
rate can drift slightly over a long take). Posetrak needs to know, for
every camera, which of its frames corresponds to which moment on a
shared timeline before it can combine multiple cameras' observations of
the same instant.

## What the capture page says

The top of the capture page has a line for each thing still to do, in the order to do it: a video that is
missing, a camera without timing, missing camera positions. The filled button is the next one to press. With
nothing left it says **All ready**.

- **gopro_02 has no timing** names the camera and the reason. The other cameras can be used all the same, also for
  trials and tracking. **Time again…** times the cameras that have no timing yet.
- **Timing… 45 %** stands in place of the timing lines while a timing is being made by the capture program on this
  computer, or a whole video is being read. The page takes the result by itself, once no other window of it is open,
  and stays at the moment you are looking at.
- **Video of gopro_03 missing**: **Find videos…** looks for it. **No video will come** ends the search; it can be
  taken back under **Details**, **Missing videos…**.
- **Details** has the rest: the folder and its export, the check of the files, manual sync, all timings
  of the capture, and the camera positions in use.

## Setting up sync points

- On the capture page, open **Details** and press **Set manually…** (**Edit
  manually…** once set). For every video, you set
  at least 2 (frame, shared timestamp) points — Posetrak interpolates
  between them, and can flag drift if you set more than 2.
- Picking frames that are easy to identify precisely in every camera is
  the whole game here. Two techniques that work well:
  - **Clapper / hand-clap** — a sharp, visually distinct action performed
    at a single instant. Doing it at both the start and end of a take
    syncs the beginning and lets you catch drift over a long take.
  - **Blinking light** (LED, headlamp) placed in view of every camera —
    a light turning *on* is an even sharper, easier-to-pick single frame
    than a clap, and doesn't need a performer.
- *(TBD: what the sync UI itself looks like — the frame scrubber, how a
  sync point actually gets marked, how per-camera offset/drift is
  reported once 2+ points are set.)*

## Manual sync of one camera

Sometimes the timing beacon or wand times all cameras but one: the beacon was
hidden from it, or it is too far away. You can sync that camera manually with
one that is timed. The timing of the other cameras does not change.

1. On the capture page, in the line *gopro13_02 has no timing*, choose **Other
   ways**, **Manual sync…**. The camera is on the left, a timed one on the right;
   choose the timed camera that sees the same things best. The pictures open near
   the same time if Posetrak started both cameras.
2. Find a moment that both cameras show clearly, near the start of the
   recording: a clap, a foot that meets the floor, a ball that bounces. Step the
   left picture with **A** and **D** and the right one with **J** and **L**, with
   Shift ten frames at a time. Press **These show the same moment**.
3. Press **Near the end** and do the same there. The two moments must be at least
   half of the recording apart. More moments between them are welcome.
4. Press **Use as manual sync**. The two cameras then stand side by side on one
   time bar: play them, and look at quick movements near the start, in the middle
   and near the end. If they do not fit, press **Change the moments**.

From the command line, give for each moment the frame of the camera without
timing, then the frame of the timed camera, both counted from 0:

```
posetrak --session SESSION sync link --capture 5 --camera gopro13_02 --with gopro13_01 --at 310=1204 --at 7630=8525
```

The capture then says, for example, "Ready · quick · 3 of 4 cameras, 1 manual
sync". The camera is used for detection and tracking like the others.

**Accuracy.** It is not known, and Posetrak does not guess it. It is about as
good as the frames you matched: one frame at 120 fps is 8 ms, in which a fast
hand moves several centimetres. With three moments or more, **Details** on the
capture page and `sync show` tell by how much they disagree with each other; that does not tell how far all of them
are off.

**What happens later**

- When the beacon or wand times the camera after all, that timing is used, and
  `sync show` says so. A manual sync never replaces it.
- Adding cameras, timing the capture again or timing a range finely keeps the
  manual sync. Fine timing passes over the camera.
- It goes with the capture to another session or computer.
- Tracking runs you have made keep the timing they were made with.
- **Change…** and **Remove** beside the camera under **Details** correct the
  manual sync or take it away; on the command line, give the moments again, or
  `sync link … --remove`.

**When it is refused**

- *One moment only.* Nothing would show that it is wrong.
- *Too close together.* The message says how far apart the moments must be.
- *The moments cannot all be right.* By them the camera would have recorded at
  another frame rate than its video has. One of them is probably not the same
  moment; look at the frames again.
- *The video plays 4 times slower than it was recorded.* It is slow motion. Use
  **Set manually…** for the whole capture, which can correct the frame rate.

### Leave a camera out

If you do not need the camera, choose **Other ways**, **Leave out** in its line on
the capture page. It is no longer reported as missing. On the command line:

```
posetrak --session SESSION sync leave-out --capture 5 --camera gopro13_02
```

The capture says "3 of 4 cameras, gopro13_02 left out", and tracking does not use
the camera. **Use gopro13_02** under **Details**, or `--undo`, takes it back, and a manual sync it had is used again. The
**Timing** window does not tick a camera that is left out, and its whole video is
not read in the background. If you tick it and the beacon can be read, it is timed.

## Troubleshooting

- **Frame rate ratio warning when marking a sync pair** — some phones'
  slow-motion recording modes capture at a much higher rate (e.g. 120
  fps) than the frame rate the video file itself declares (e.g. 30 fps,
  intended for slow-motion playback). Posetrak computes each camera's
  actual frame rate from your sync points and warns when it doesn't
  match what the file claims. Click the suggested corrected fps in the
  warning dialog — the timeline recalculates using the real capture
  rate, which is what lets that camera line up with the others.
- **A video is labelled with the wrong camera** — do not swap the file
  paths between the capture's videos: the sync points belong to each video
  row and would stay with the wrong file. Use **Fix camera assignment…** in the
  capture page's **Advanced** section (or `posetrak capture reassign-camera --capture ID
  --assign VIDEO=CAMERA`, repeated to exchange two videos' cameras). The
  video keeps its file, frame range and sync points; the camera and, for a
  camera of another model, its mode and intrinsics change. If detection or
  tracking has been run for the capture the change is refused until you
  confirm that those results will be recomputed (they keep the old camera
  ids); an extrinsic calibration linked to the capture belongs to the cameras
  by id, so check it afterwards or calibrate again.
- *(TBD: what it looks like when sync is off in other ways — warnings at
  trial creation? bad triangulation later on? how to tell sync is the
  actual cause rather than, say, extrinsics.)*

## When video files are checked

Posetrak identifies a video by the SHA-256 of its content and refuses a file
that differs from the one the timing, a frame index or an analysis was made
from. Reading a large file for this takes a while, so each computer notes the
files it has read. A file is read again only when its path, size, modification
time or file identity has changed. A session or video that came from another
computer is always read once here.

This trusts your media folder: a file rewritten with the same size and
modification time in place is not noticed. To force a full check:

- set the environment variable `POSETRAK_FULL_HASH=1` before starting the
  application or a command; every check then reads the whole file;
- `posetrak --session SESSION video index VIDEO_OR_CAPTURE_ID --check` always
  reads the files it checks (it needs a stored frame index, and also decodes
  them completely).

The notes are in `verified-files.db`, in the folder of your registry
(`~/.posetrak`, or the folder of `POSETRAK_REGISTRY` if that is set; the
`--registry` option does not move it). It is not part of a session or of an
export. Deleting it is safe: files are then read again.

## See also

- [Your first capture](first-capture.md)
- [Extrinsics calibration](extrinsics-calibration.md) — assumes sync is
  already set up for the capture.
