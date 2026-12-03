# Person marker work in the main application: design

How a person's marker placements are calibrated, reviewed, refitted, used for tracking and scored,
with everything kept in the session database and done from the main application or the `posetrak`
command line. Screens: [main-app-marker-workflow-mockup.html](main-app-marker-workflow-mockup.html)
(open in a browser; bracketed numbers below, such as [1.4], refer to it).

## 1. The loop

```
detect dots ─► person mask ─► calibrate placements over a time range ─► propose ─► review
                                   ▲                                              │
                                   └────────── refit from frozen truth ◄──────────┘
                                                      │
                                       track with mask, proposals, decisions ─► score
```

A pose tracking run without dots ("pose run") comes first: every step predicts the slots from its
poses. Placements are only as good as that run, so every result records which run it came from, and
the screens show it.

Rules that shape the design:

- Tracking, review, refit and scoring work from the session database alone. YAML attachment sets
  remain only as import and export.
- Anything a later result depends on is a new immutable version: placement sets, proposal sets,
  frozen truth, scores. Only the review decisions in progress are editable.
- Automatic steps never overwrite a locked placement.
- Final acceptance of a placement is a human act, and can be changed later.
- Nothing depends on the physical kind of marker. A placement is the position of the observed dot
  centre in its bone's frame; a surface normal is optional (without one the slot is treated as
  visible from every side).

## 2. Data

New tables are in the session database. All of them follow the schema documentation rule (every
column commented, listed in `DOCUMENTED_TABLES`), are registered in `deletion.py` and
`transfer_plan.py`, and are covered by session export. Subjects are `capture_subjects.id`.

### 2.1 Placements

`marker_placement_sets`: one immutable version of one subject's placements.

| column | holds |
|---|---|
| `id` | uuid |
| `subject_id` | `capture_subjects.id` |
| `parent_id` | set this version was made from; NULL for a first version |
| `origin` | `calibrate`, `refit`, `edit` (human change) or `import` |
| `name`, `note` | display name; free text or NULL |
| `base_skeleton_id` | skeleton whose bone frames the offsets are expressed in |
| `skeleton_id` | skeleton composed from the base and this set's usable rows; NULL if none is usable |
| `pose_run_id` | pose run the fit used; NULL for `import` and `edit` |
| `detection_run_id` | dot detection run the fit used; NULL as above |
| `seg_quality_run_id`, `seg_revision` | mask used and its revision; NULL without a mask |
| `truth_id` | `dot_truth_sets.id` a refit used; NULL otherwise |
| `time_start_s`, `time_end_s` | range calibrated, seconds on the detection run's timing; NULL otherwise |
| `created_at` | UTC |

`marker_placements`: one row per slot of a set.

| column | holds |
|---|---|
| `set_id`, `marker_name` | key |
| `parent_joint` | bone of the base skeleton |
| `offset_x/y/z` | dot centre in the bone frame, metres |
| `normal_x/y/z` | outward direction in the bone frame; all NULL: visible from any side |
| `marker_type` | physical marker, free text (`flat`, `ball`); NULL if not recorded; informative only |
| `source` | `fitted`, `manual`, `nominal` (catalog or body-model position, not measured) or `imported` |
| `fit_method` | `window`, `median` or `rays`; NULL unless `fitted` |
| `locked` | 1: calibration and refit copy the row unchanged |
| `review` | NULL (not judged), `accepted` or `rejected` |
| `n_samples`, `n_windows`, `n_cameras` | data behind the fit; NULL if not fitted |
| `spread_m`, `rms_px` | scatter in the bone frame; reprojection error; NULL if not computed |
| `runner_up`, `runner_up_margin` | next best slot for the same dots and its extra cost; NULL if none |
| `confidence` | `high`, `medium`, `low`; NULL if not fitted |
| `locked_disagreement_m` | distance of the latest fit from a locked row's offset; NULL otherwise |

`marker_unplaced_clusters`: `set_id`, `cluster_idx`, `parent_joint`, `offset_x/y/z`, `n_samples`,
`n_windows`: rigid dot clusters a calibration found that no slot took. This is where missing slots
show up.

Rules:

- A set is never updated. Accept, reject, lock, edit and add each write a new set with
  `origin='edit'` (a set is a few dozen rows). The screen batches the changes of one sitting into
  one version on "Save".
- Editing an offset or adding a slot by hand sets `source='manual'` and `locked=1`. The user may
  unlock. Accepting does not lock.
- Calibration and refit take a parent set. A locked row is copied; what the new data says about it
  goes to `locked_disagreement_m` and is shown, never applied. A "refit locked slots too" option,
  off by default, overrides this for one run.
- A refit that moves an accepted, unlocked slot clears its `review`.

### 2.2 Relation to the dot-augmented skeleton

The skeleton the tracker reads is derived from a set: the base skeleton plus one `markers:` entry on
the dot track per row that is not `rejected` and is either measured (`source` other than `nominal`)
or `accepted`. The composer is the code of `tools/build_dot_augmented_skeleton.py` moved to
`posetrak/markers/skeleton.py`. It runs when the set is written; the result is an ordinary
content-addressed `skeletons` row with `parent_id` the base. The tracker is unchanged.

"Use for tracking" sets `capture_persons.default_skeleton_id` to the composed skeleton; the previous
value is shown beside it so it can be put back. A pose run must use the set's base skeleton or one
composed from it; calibration and refit refuse another base, because offsets mean nothing in other
bone frames.

### 2.3 Proposals

`dot_proposal_sets` (header, `id` equal to `dot_assignment_proposals.proposal_set`; the migration
makes one for each existing set): `detection_run_id`, `subject_id`, `placement_set_id`,
`pose_run_id`, `seg_quality_run_id`, `seg_revision`, `max_cost_px`, `created_at`. Columns unknown
for old sets are NULL.

`dot_assignment_proposals` gains `nearest_slot`: for a tracklet without a slot, the slot closest to
it (its distance is already `cost_px`); NULL when no slot faced the camera.

`dot_tracklet_screens`: `proposal_set`, `camera_instance_id`, `tracklet_id`, `first_frame`,
`last_frame`, `outcome` (`too_short`, `off_mask`, `camera_skipped`), `on_mask_fraction` (NULL if not
tested). Every tracklet of the range is then in exactly one of the two tables, which is what the
timeline's mask filter and "why" need.

### 2.4 Decisions and frozen truth

`dot_assignment_edits` stays the working state of a review, per trial, detection run and subject
(`subject_id` is now always written). Undo and "clear" delete rows, as today.

`dot_truth_sets`: `id`, `trial_id`, `detection_run_id`, `subject_id`, `name`, `description`,
`time_start_s`, `time_end_s`, `proposal_set` (shown during the review; NULL if none), `created_at`.
`dot_truth_segments`: `truth_id`, `camera_instance_id`, `tracklet_id`, `first_frame`, `last_frame`,
`label_kind` (`slot`, `not_a_marker`, `other_subject`), `slot_name` (NULL unless `slot`).

Freezing copies the effective human decisions of every edited tracklet, clipped to the range. It
reads the edits themselves, not the tracklets of the newest proposal set, so a decision on a
tracklet without a proposal is kept. It reports how many tracklets in the range are undecided; those
are not scored. Truth is bound to its detection run (tracklet ids). Which range fits and which
scores is not a property of the truth; it is recorded by who used it (`truth_id` of a set, of a
score).

### 2.5 Tracking runs and scores

`tracking_run_persons` gains `dot_detection_run_id`, `placement_set_id`, `dot_proposal_set` and
`dot_edits_trial_id` (each NULL when not used).

`tracking_dot_rules`: `run_id`, `person_id`, `camera_instance_id`, `tracklet_id`, `first_frame`,
`last_frame`, `kind` (`assign`, `suggest`, `forbid`, `reject`, `other`), `slot_name`, `origin`
(`proposal` or `edit`). A copy of the rules the run was given, written by the runner. The CSV the
tracker reads becomes a temporary file; later edits do not change what a run is known to have used.

`tracking_dot_outcomes`, written by the tracker for runs with dot slots, one row per candidate and
step: `run_id`, `tracker_step`, `camera_idx`, `candidate_row`, `tracklet_id`, `video_frame`, `x`,
`y` (undistorted px), `outcome` (`assigned`, `slot_taken`, `outside_gate`, `excluded`, `no_slot`),
`person_id`, `marker_idx` (assigned slot, else the cheapest; NULL for `no_slot`), `mahal_cost`,
`excluded_by`. About 400 000 rows per minute of six-camera footage with 60 dots a step; the full
per-slot trace stays opt-in.

`dot_scores`: `id`, `truth_id`, `kind` (`tracking` or `proposals`), `run_id`, `proposal_set` (the
one that applies to `kind`), `placement_set_id`, `used_edits` (1 if the scored run followed review
decisions inside the truth's range: an upper bound, labelled so everywhere), `created_at`.
`dot_score_counts`: `score_id`, `truth_kind`, `truth_slot`, `got_slot` (empty string: none),
`confidence` (proposals only, else empty), `n`. Precision, recall, per-slot results, confusions,
the "high-confidence precision" and "unassigned among placed slots" figures are all queries on it.
`n` counts tracklet-frames (every third labelled frame for a tracking score). A labelled tracklet
that has no proposal counts as given no slot, not as absent.

## 3. Screens

Everything is in `PersonPanel` of the main viewer. `app/ui/dot_review.py` is moved into it and then
removed.

### 3.1 Markers box in the person sidebar [1.1]

A checklist in the order of the loop, each line with its state and one button: Dots, Person mask,
Pose run, Placements, Proposals, Review, Frozen truth, Scores. A line that cannot run yet says which
line to do first. No wizard: the loop is repeated from different places.

| line | shows | button opens |
|---|---|---|
| Dots | detection run, candidates per camera per frame | detection dialog [2] |
| Person mask | segmentation, revision, frames covered | existing segmentation panel; later "From tracked pose…" |
| Pose run | markerless run used for prediction | selector |
| Placements | current set, slots placed / accepted / locked | placements screen [4] |
| Proposals | set, share of tracklets with a slot | "Propose…" (range, set, mask) |
| Review | decided / left in range | dot timeline [1.3] |
| Frozen truth | truth sets with ranges | "Freeze range…" [5.1] |
| Scores | latest per truth set | score table [6] |

### 3.2 Detect dots [2]

The existing detection dialog (`run_detection_dialog`) gets the type "Reflective dots": per camera
threshold, background mode and saturation limit, and a **check** per camera that runs the detector
on the frame at the time cursor and shows the candidates and their count before the long run. The
run is attached to the person's sequence when it ends (`sequence add-dots`), shown as part of the
same job. Reused: dialog, progress and cancel handling, `dot_blob_detector`.

### 3.3 Calibrate placements [3]

Dialog: parent set (or "catalog only"), modules, dot run, mask, pose run, range (filled from the
timeline selection, [1.7]), "refit locked slots too" (off). Runs as a job with progress per window
and cancel. Ends on the placements screen with the new set.

### 3.4 Placements [4]

A table of the set: slot, bone, source, state, lock, samples / windows / cameras, spread, rms,
confidence, move against the parent set, locked disagreement. Catalog slots without a row are listed
as "missing"; unplaced clusters below. Actions: Accept, Reject, Lock, Unlock, Edit… (offset, normal,
marker type, in numbers), Add slot from cluster…, Save as new version, Use for tracking, Import…,
Export…. Selecting a slot highlights its predicted position in the crop grid at the current time
[4.5]. Version selector at the top; earlier versions are read-only.

Hand placement has three routes, in order of preference: assign the dot's tracklets in the review
and refit; take an unplaced cluster for the slot; type or import numbers (from the Blender reference
workflow). A 3D placement editor is not part of this design.

### 3.5 Dot timeline and review [1.3-1.9]

A switch above the lower area of `PersonPanel`: **Keypoints | Dots**. "Dots" replaces the keypoint
timeline with the dope sheet of the focused camera; the crop grid above is the frame view.

Reused from `dot_review`: `ReviewData` (extended), `DopeSheet` (moved to `app/ui/dot_timeline.py`),
the context menu, keys, duplicate-claim marking, "Next to review", accept all high, undo, the
"edit applies to" ranges. `posetrak.markers.review` is unchanged as the edit store. Dropped:
`FramePane`, `ReviewWindow`, the command line entry. The grid gains dot rings labelled with the
slot, click to select, and "follow selection" zoom (the behaviour of `FramePane`).

New compared with the standalone tool:

- **All tracklets.** Rows for slots, then Unassigned, Filtered out (too short, off mask; collapsed),
  Not a marker, Other subject [1.5]. Without any proposal set every tracklet is under Unassigned and
  can be assigned, so review does not require a mask or placements. The slot list is the catalog
  plus the set's slots, so a slot that is not placed yet can be assigned, which is how it gets
  placed.
- **Source of each assignment** [1.4]: bar fill says who decided what is shown: your decision,
  proposal by confidence, tracker (when a run is selected). A selector chooses "Proposals and
  decisions" or "Tracking run <name>". With a run, a bar shows the slot the tracker gave the
  tracklet's dots; a thin stripe marks disagreement with the decision or proposal. The source reads
  *forced* (a decision), *proposal* (followed), *tracker* (neither) or *none*.
- **Mask filter** [1.2]: all / on mask / off mask.
- **Why** [1.8]: for the selected tracklet, one box: the screen outcome, the proposal with distance,
  margin, support, or the nearest slot and its distance; with a run, the share of steps per outcome
  ("outside gate 64 %, nearest forehead, cost 31 against gate 9.2; excluded by mask 12 %").
  Without outcome rows (older run) it says the run did not record them.
- **Range selection** [1.7]: drag in the ruler; used by freeze, calibrate and propose.

Duplicate slot claims and the "needs review" order work as before.

### 3.6 Freeze, refit, score [5, 6]

"Freeze range…": name, range, count of decided and undecided tracklets per camera; undecided ones
can be listed in the timeline before confirming.

"Refit from truth…": parent set, truth set(s), pose run, "add slots found in the truth" (on),
"refit locked slots too" (off). The result opens on the placements screen with the move column.
A slot with at least 30 triangulated samples gets the median offset; one seen by a single camera is
fitted on camera rays towards its previous or catalog position and marked `rays`; one with neither
keeps its parent row or stays missing, with the reason in the report.

Score table: one row per score: truth set, what was scored, precision, recall, high-confidence
precision, unassigned share of placed slots, "includes review decisions" badge; expanding a row
shows per slot results and confusions. A slot seen by fewer than two cameras in the truth is shown
as unverified.

### 3.7 Tracking [7]

`RunTrackerDialog` gets a "Markers" group: placement set (selects its skeleton), mask and label,
"hard distance to mask" (px), "follow proposals" (set selector), "follow my review decisions". The
last two settings of the tracker configuration are edited here and stored the usual way (a new
configuration row), so no SQL is needed. When the chosen decisions overlap a truth range the dialog
says the run's score on it will be an upper bound. `track run-persons` and multi-person runs accept
the same inputs per person.

## 4. Command line

New group `posetrak markers`; it takes `--session` like the others, resolves ids by exact id, name,
then unique prefix, and `--json` on list and report commands. `--subject` is a capture person name
or id. Listed in the order they are needed.

For the freeze, refit and score cycle:

| command | inputs | output |
|---|---|---|
| `markers import FILE.yaml` | `--subject`, `--base-skeleton`, `[--name]`, `[--parent SET]`, `[--drop SLOT]...` | new set and composed skeleton; ids |
| `markers export SET` | `[--output FILE.yaml]` | attachment set YAML |
| `markers freeze` | `--trial`, `--dot-run`, `--subject`, `--name`, `--start`, `--end`, `[--description]` | truth set id; decided and undecided counts per camera |
| `markers refit` | `--set`, `--truth` (repeatable), `--pose-run`, `[--no-add-slots]`, `[--include-locked]` | new set; per slot: method, samples, cameras, spread, move, or why not fitted |
| `markers propose` | `--set`, `--dot-run`, `--pose-run`, `[--seg-run]`, `--start`, `--end`, `[--skip-camera]...`, `[--extend]` | proposal set id; counts by confidence and screen outcome |
| `track run` (existing) | plus `--placement-set` (instead of `--skeleton`), `--proposal-set` (instead of the newest) | run id; rules and inputs recorded |
| `markers score` | `--truth`, `--run RUN` (repeatable) or `--proposals SET` | stored score and its report |

Then:

| command | inputs | output |
|---|---|---|
| `markers calibrate` | `--subject`, `--dot-run`, `--pose-run`, `[--seg-run]`, `--start`, `--end`, `--module`..., `[--parent SET]`, `[--include-locked]` | new set; placed slots; unplaced clusters |
| `markers sets`, `markers show SET` | | versions of a subject; one set's rows |
| `markers edit SET` | `--accept/--reject/--lock/--unlock SLOT`, `--offset SLOT=x,y,z`, `--add SLOT=cluster:N` | new set |
| `markers use SET` | | the person's default skeleton |
| `seg from-pose` | `--pose-run`, `--subject`, `--start`, `--end` | segmentation run seeded at the tracked limbs |

Scoring a held-out range: refit on the truth of range A, `propose` over A and B with the new set,
track with `--proposal-set` and **without** `--dot-edits-trial`, score on the truth of B. Proposals
and the pose run never read the truth, so B stays independent of it; it is not independent of the
videos or the pose run.

`python -m posetrak.markers.proposals`, `python -m posetrak.markers.evaluate_tracker` and the
attachment-set arguments of `refit.py` are replaced by these commands. A truth JSON written by
`evaluate.freeze` can be imported with `markers freeze --from-json`.

## 5. Implementation cards

In order. Each leaves the application usable and is done when its test on a real capture passes, run
on a copy of the session. C = capture-025 trial 1 (wand timing, six cameras); F = the full-body
capture with frozen truth.

| # | card | content | test on a real capture |
|---|---|---|---|
| 1 | Placement sets | migration for 2.1, composer (2.2), `markers import/export` | C: import the mask-calibrated attachment set without its rejected slots; composed skeleton has the same markers as the script's; a 10 s track with each is identical |
| 2 | Truth and scores | 2.4, `dot_scores`, `markers freeze/score` | F: import the frozen JSON truth, score the stored best runs; precision and recall equal the module's. C: freeze a reviewed range; counts equal the edits in it |
| 3 | Refit | `markers refit` with new slots and locks | C: refit on range A; at least one slot absent from the parent is placed or its reason is stated; a locked row is unchanged and its disagreement filled |
| 4 | Proposals and run record | 2.3, `tracking_run_persons` columns, `tracking_dot_rules`, `markers propose`, `track run` options | C: proposals from the imported set equal the stored set made from the same YAML; track B with them, score; the rules rows equal the CSV |
| 5 | Calibrate command | `markers calibrate`, unplaced clusters, `sets/show/edit/use` | C: reproduces the library calibration's slots and offsets with the same inputs |
| 6 | Dot timeline, read only | Dots view in `PersonPanel`, all tracklets, mask filter, proposal "why", ring labels | C: tracklet counts per camera equal the database; an unassigned dot seen in the grid is found in the timeline with its reason |
| 7 | Review in the main app | editing, keys, range selection, freeze dialog; remove `dot_review` | C: decisions made in the old tool show unchanged; a new decision on an unproposed tracklet is in the frozen truth |
| 8 | Tracker outcomes | `tracking_dot_outcomes` (C++), tracker source and run "why" in the timeline | C: assigned outcomes match `tracking_obs_results` used dots; run time within 5 % |
| 9 | Placements screen, refit and scores | [4], [5], [6] | C: the cycle of card 3 done by clicking, same set and score as the commands |
| 10 | Tracking from the GUI | [7], `run-persons` inputs | C: a GUI run and a CLI run with the same inputs are identical; two-person capture with masks runs |
| 11 | Dot detection in the dialog | [2] | C: GUI run rows byte-identical to the CLI run's |
| 12 | Mask from the tracked pose | `seg from-pose`, button | C: a mask run over a trial; inspected on sampled frames; opens in the panel |
| 13 | Calibrate dialog | [3] | C: same set as the command |
| 14 | Quality and clean-up | backface culling for person dot slots, detection memory limit, prototype ports worth keeping, delete replaced tools, user guide | F and C: scores before and after culling |

Cards 1-4 are the commands the verification on capture-025 needs; 5 completes the command line;
6-8 the timeline; 9-13 the setup steps. Card 14's culling moves earlier if reviews show errors from
dots assigned to slots facing away.

Dependencies outside these cards: mask-gated tracking and the mask history rule on wand timing must
be known to work before card 4's test means anything; migration numbers are taken at merge time.

## 6. Open questions

1. **Does accepting a placement lock it?** Recommended: no. Only hand-edited and hand-added rows
   lock by themselves; a refit that moves an accepted slot returns it to "not judged", with the move
   shown. Locking on accept would freeze early, weak fits.
2. **May a set that is not fully accepted be used for tracking?** Recommended: yes, with the run
   marked "placements not all accepted". The loop needs tracking in order to judge placements.
3. **Reusing placements in another capture** (markers re-attached): Recommended: copy as a new set
   of that capture's subject with every row unlocked and not judged, then calibrate or refit there.
