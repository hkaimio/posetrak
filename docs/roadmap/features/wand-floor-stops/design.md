# Choosing floor moments from wand stops

Status: design, not implemented. It extends
[Ground-aligned world frame from a wand](../wand-world-frame-design.md), which defines the body
axes, the measured floor offset and the single-stop transform.

## Problem

A ground frame needs a moment at which the wand lay flat on the floor. With a single proposed stop:

- The proposal list may not contain the intended moment. Video cannot tell a floor from a stool: in
  a reference take the only long stop seen by all three cameras was the wand on a stool, and using
  it would have put the floor 0.49 m high.
- The floor direction rests on one pose of a body about 0.8 m long. A few millimetres of corner
  noise are then several tenths of a degree.
- Changing the choice repeats the whole camera solve, which takes minutes.

The user therefore picks the floor moments from the stationary periods of the take: one **primary**
stop, which fixes the origin and the X and Y directions, and any number of **secondary** stops,
which together with the primary fix the up direction and the floor height. The choice is applied to
the solved cameras without solving them again.

## 1. Which stops are offered

### Eligibility

A stationary period is offered when

- at least two of the solve cameras hold the wand still during a common interval on the pinned
  clock for at least 2 s (shorter holds are mostly pauses of a hand-held wand, see the
  measurements below), and
- the corners seen by two or more of them triangulate to at least six points on two markers, and
- those points fit the rigid body within 15 mm RMS.

Periods failing the last two tests are listed under "not usable" with the reason, so a missing
floor moment can be explained. Cameras outside the solve set take no part.

Intervals that overlap in time belong to one placement and are listed once, even when some cameras
lose sight of the wand in between. The period shows the whole span of the placement and uses the
samples of its whole span; the single proposal list shows only the best-covered part of it. A slow
creep can chain two positions, so a group is split when the triangulated wand moves by more than
30 mm inside it.

Corner pixels are averaged per camera and marker over the stationary samples of the period, for
the cameras that are in one of its intervals. This is the rule of the single floor stop, so
choosing one placement alone gives the same camera heights. A camera that saw the wand still for
less than the minimum hold is left out although it has samples in the span: on a reference take,
including one such camera with a single marker moved the camera heights by 4 to 22 mm, and neither
result is known to be more accurate. A single frame carries the full detection noise (up to 5 px
has been seen on a distant marker). The split compares the mean displacement of
the triangulated corners an interval shares with the first judged interval of its group; an interval
that shares none stays in the group. Periods split from a creep can overlap in time.

### What each stop shows

| Column | Content |
|---|---|
| Time | start and end of the placement on the shared clock, duration |
| Cameras | cameras that triangulate it, and marker ids |
| Picture | one thumbnail per camera at the middle of the period, enlarged on click |
| Height | height above the floor of the current selection, in cm |
| Tilt | angle between the wand's up axis and the current up direction |
| Kind | derived from height and tilt, below |
| Role | primary, floor, or unused |

Before anything is chosen the earliest usable stop is preselected as the primary, and height and
tilt are relative to it. They are recomputed whenever the selection changes.

Raised surfaces are not used, even level ones: nothing shows that a raised surface is level.
The limits above, the 2 s minimum hold and the flag limits of section 2 are adjustable values.

| Kind | Rule (against the current floor) | Meaning and treatment |
|---|---|---|
| not flat | tilt above 3° | held or leaning; cannot be selected |
| raised, level | tilt within 3°, height above 5 cm | a stool, table or step; shown with its height, cannot be selected |
| below this floor | tilt within 3°, height below -5 cm | the current selection is raised; a banner names the stop and offers to make it the primary |
| on this floor | height within 5 cm, tilt within 3° | can be selected |

The current floor is the plane fitted to the whole selection (section 2); with only the primary
selected it is the primary's own floor. A selection is accepted when every selected stop, the
primary included, is on the floor fitted to all of them; otherwise it is refused, naming each
selected stop with its height and tilt, furthest from the fit first. Judging a secondary against the
primary alone would refuse good floor stops: 1° of error in the direction of one stop is 5 cm at
3 m, which the fit over stops that far apart removes. The refusal order cannot say which of two
stops is the odd one, since two stops are about equally far from the plane between them; computing
with one of them alone shows the other against it.

The classification is relative, so it is only as good as the selection. It never selects or removes
a stop by itself: video cannot show which surface is the floor, nor a tilt of the resting wand as a
whole. A raised primary is only visible through other periods below it. That is warned about, and
the result can still be stored.

## 2. Geometry

All quantities are in the frame of the current camera poses. Because every step is rigid, it does
not matter whether those are camera-origin poses or poses already expressed in an earlier ground
frame.

### Per stop

From the measured floor reference of the wand body: up axis `u` (leg axis × hat axis), join point
`j`, join height above the floor `h_j`. For stop `i` with triangulated corners `P_ik` of body
corners `b_k`:

- the rigid fit gives the pose `(R_i, t_i)`, hence the stop's own up direction `n_i = R_i u`;
- the centroid `g_i` of the observed corners has the known height
  `h_i = h_j + u · (mean(b_k) - j)` above the floor.

The height condition uses observed points and their own mean height, so a tilt error of the stop's
pose is not extrapolated out to the join.
All observed corners are used rather than only the lower ones of each marker: with one offset and
one up axis for the body, every corner's height follows from the same two quantities. If the heights
of the lower corners are measured individually (open question 1), the condition uses those corners.

### What a single stop constrains

Everything: up (two angles) from `n_i`, floor height from `g_i` and `h_i`, and heading and origin
from the leg axis and the join. Additional stops add no new unknown; they average and check the
up direction and the height.

### Plane fit over the selected stops

Find the unit vector `n` and the offset `d` of the floor plane `n · x = d` minimising

    sum over selected stops of  ((n · g_i - d - h_i) / s_h)^2  +  (angle(n, n_i) / s_n)^2

with `s_h = 10 mm` and `s_n = 0.5°` as tunable defaults, chosen from the spread between stops of
one take (a few millimetres in height, a few tenths of a degree in direction). For a given `n`,
`d` is the mean of `n · g_i - h_i`; `n` is found by Gauss-Newton over two tilt angles, starting at
the mean of the `n_i`. Each stop has the same weight whatever its number of corners or cameras,
because the corners of one stop share their errors. With one stop the result equals the
single-stop transform.

The two terms behave differently. The direction of one stop comes from a short baseline. The
heights of stops that lie metres apart constrain the plane over a long one: 10 mm over 3 m is 0.2°.
An error of the body's up axis rotates with the wand's heading, so it averages out in the direction
term when the stops have different headings, and it hardly enters the height term. The capture
protocol should therefore ask for floor placements spread over the working area, with varied
headings.

### Origin and axes

- `+Z` is `n`, pointing from the floor to the wand.
- The origin is the primary stop's join projected onto the fitted plane.
- `+X` is the primary stop's leg axis projected onto the plane; `+Y = Z × X`.

The primary has no extra weight in the plane fit. It decides only where the origin is and which way
X points.

### Reported numbers

Shown for the selection, and recorded with the candidate:

| Number | Per | Flag when |
|---|---|---|
| height residual `n · g_i - d - h_i` (mm) | stop | above 30 mm |
| direction difference `angle(n, n_i)` (deg) | stop | above 2° |
| change of up (deg) and of the largest camera height (mm) when the stop is left out | stop | for information |
| largest horizontal distance between selected stops (m) | selection | below 1 m: "the stops do not check the floor tilt" |
| number of stops | selection | 1: "no cross-check" |

A flagged stop stays selected; the user decides. These numbers say how well the chosen stops agree
with each other and with the camera solve. They are **not accuracy figures**: an error common to all
stops (floor offset, body geometry, camera calibration, a floor that is not level) does not show.
The dialog says so next to the numbers.

A floor that is not a plane (a mat, a step) appears as height residuals. A single plane is the only
model; the remedy is to leave the odd stop out.

## 3. Applying the choice without a re-solve

This is possible. The floor observations are not part of the bundle adjustment, so the ground
frame is a rigid transform composed with the solved poses (`compose_camera_poses`), computed from
the camera poses and the corner observations of the chosen stops. Camera positions relative to
each other cannot change. It runs in well under a second and needs no video once the observations
are stored (section 4).

Changing floor moments always creates a **new** calibration and candidate. The poses of an existing
calibration are never edited: tracking runs reference the calibration they used, and overlays and
the export's frame warning read it from the run.

### Replacing applied positions

Applying currently refuses when the capture already references another calibration. It should offer
"Replace the current camera positions?" instead, and name:

- the current and the new calibration (frame, floor stops, time stored);
- the number of tracking runs of this capture made with the current one; they keep it, so old and
  new results are in different world frames;
- scene markers anchored from the current calibration (`scene_marker_bodies`), which stay in the
  old frame and have to be anchored again;
- the provisional flags, with the same explicit consent as a first application.

Other captures linked to the old calibration keep it. The database function takes an explicit
`replace` argument; without it the refusal stays. The same confirmation should serve the other
calibration methods, which currently replace without asking.

## 4. Storage

No schema change. Everything fits in `wand_extrinsic_candidates.diagnostics_json`; the column
comment in `session_schema.sql` gains the two keys below. A recomposed candidate is an ordinary row
in `extrinsic_calibrations` (`method` `wand-video-candidate`), `extrinsic_entries` and
`wand_extrinsic_candidates`, with the parent's capture, sync configuration, target body, solve
range and provisional flag.

`floor_observations`, written by every analysis whether or not a floor was chosen:

```json
{"periods": [{
  "id": 3, "start_s": 403.07, "end_s": 409.53,
  "frames": {"cam-a": {"ordinal": 389, "pts": 1234}},
  "corners": {"cam-a": {"53": [[x, y], [x, y], [x, y], [x, y]]}},
  "samples": {"cam-a": {"53": 129}},
  "usable": true, "reason": null
}]}
```

Pixels are in the coordinates the solve uses (distorted image pixels of the oriented frame). Tens
of periods are a few tens of kilobytes.

- `frames`: per camera, the scanned frame nearest the middle of the period, for a picture of it.
- `corners`: a corner without a resting position (mean of the positions within 3 px of their median,
  needing at least 3 frames and more than half of them) is `null`; a marker with none is left out.
- `samples`: per camera and marker, the number of scanned frames in the period that show the marker;
  a corner may be averaged over fewer.

`ground_frame`, with a new `schema` value `posetrak.wand-ground-frame.v2`, is written when the
floor of a stored candidate is chosen. An analysis with a confirmed floor stop records that single
stop in its own earlier form, with `schema` `posetrak.wand-ground-reference.v1`.

- `status` (`ready`) and `derived_from`: the parent candidate id;
- `primary_period`, `secondary_periods`: ids in `floor_observations`;
- `floor_reference`: the offset record used, and `body_revision_id` of the revision it came from;
- `plane`: `n` and `d` in the parent frame, the weights `s_h` and `s_n`;
- `stops`: per selected period its role, kind, height residual, direction difference, rigid fit
  RMS and the leave-one-out changes;
- `stop_spread_m` and `warnings`;
- `floor_check`: the poses below the floor among the usable periods (lowest corner more than 5 cm
  below), the periods not judged with the reason, and the statement of what is outside the check;
- `T_ground_from_parent`, `cameras` (heights and tilts), `operator_confirmed_flat`.

The offset revision may differ from the candidate's `marker_body_definition_id` (the offset is
often measured after the solve), but only if both have the same corner geometry; this is checked.

Candidates without `floor_observations` cannot be recomposed. Their analysis has to be run again.

### Command line

`extrinsics set-floor CANDIDATE` lists the stationary periods, with height and tilt against the
earliest usable one. `--primary PERIOD [--floor PERIOD ...] [--marker-body REVISION]` computes the
selection and prints the reported numbers; `--store` writes the new candidate.

Every output states what the floor check judged and what it did not. It covers the stored periods
only. The check of an analysis also covers the solve stops, which are shorter and not stored, so no
warning from a recomposition is a weaker statement than none from an analysis.

## 5. Floor offset in the UI

The offset belongs to the wand body, not to a capture. It stays where it is: the `ground_reference`
record of a marker-body revision (`marker_body_definitions.yaml_content`). Revisions are immutable,
so saving creates a new one in the registry and copies it into the session, exactly as
`extrinsics set-floor-offset` does; that code moves into a function both use.

Entry point: a **Set floor offset…** button next to the "Floor reference" line of the wand
extrinsics dialog. Its form has the join-to-floor distance, its uncertainty and how it was
measured. The join point and the leg and hat axes are properties of the wand's geometry: they are
taken from the selected revision when it already has them, and otherwise entered once under
"Wand axes". After saving, the new revision is selected and the floor stops are recomputed; no
solve is needed.

## 6. UI and implementation cards

### In the dialog

The wand analysis ends as today with the camera review. Below it, a section **Floor**:

1. A line with the floor offset of the wand and **Set floor offset…**.
2. A table of stationary periods in time order, with thumbnails, height, tilt, kind and a role
   control (primary: one; floor: any number). Unusable periods are folded away.
3. A summary of the selection: number of stops and their spread, the largest residuals, camera
   heights and tilts, warnings, and the sentence that these show agreement, not accuracy.
4. **Store with this floor**, and for a stored candidate **Apply…**, which asks before replacing.

The same section opens for a stored candidate from the list of camera solutions, so the floor can
be changed later. The single proposal list and "Confirm this floor stop and re-solve" go away.

### Cards

| Card | Content | Size (lines without tests) |
|---|---|---|
| A | Stationary periods with averaged corners and usability, stored by every analysis | about 150 |
| B | Multi-stop plane fit, classification, reported numbers; synthetic tests | about 150 |
| C | New candidate from a stored one and a stop selection; command `extrinsics set-floor` | about 120 |
| D | Replace applied positions with confirmation, database and dialog | about 100 |
| E | Floor section of the dialog: table, thumbnails, roles, summary | about 300 |
| F | Floor offset form and shared revision function | about 150 |

A, B and C come first and are usable from the command line. D and F are independent of the others.
E follows C.

## Measurements on a real take

One take of 242 s, three cameras, solved from 59 stationary stops; the floor offset was derived
from measured marker heights, not surveyed. Periods were evaluated against the first floor
placement with the corners averaged over each period, using the product's triangulation and rigid
fit. All figures are agreement within one solve, not accuracy.

| Periods held by at least two cameras | Found |
|---|---|
| at least 0.5 s | 40, of which 25 usable (the rest: fewer than two markers triangulate, or the fit fails) |
| of those, longer than 1.5 s | 2: the first floor placement (6.5 s) and a stool (from 507.6 s to the end) |
| on the floor | 1 placement (the 6.5 s period and a 0.5 s hold at the same position) |

| Comparison with the first floor placement | Height | Up direction |
|---|---|---|
| second hold at the same position (411.3 s) | 0.0 cm | 0.12° |
| stool (516 to 570 s) | +49.1 cm | 0.20° |

- The take has **no second floor placement**, so how much separate floor placements disagree, and
  what the plane fit gains over a single stop, could not be measured. A take with several
  placements is needed before the weights and thresholds are fixed.
- Short holds are a poor filter: among holds of 0.5 to 1.4 s, hand-held poses 0.5 to 1.6 m above
  the floor pass the 3° tilt rule (0.9 to 2.9°). A 2 s minimum removes all of them here while
  keeping both real placements.
- With the earliest placement confirmed, the solved cameras were bit-identical to those of a solve
  without a floor stop, and none of 40 checked poses reached below the floor. With the stool taken
  as the floor, the floor-lying wand lies 43 cm below it and is reported.
- Every usable fit was below 15 mm RMS (2.3 to 13.7 mm); the one period rejected for its fit had 37.5 mm.

## Open questions

1. How is the floor offset measured: one join height, or the heights of the lower marker corners
   above the floor, from which both the height and the up axis follow? In one take the plane through
   such measured heights was 0.85° from the body's nominal up axis.
2. Should the capture protocol ask for several floor placements (for example three, spread over the
   area, with different headings)?
3. Should replacing positions be refused, rather than confirmed, when tracking runs exist?
