# Marker work in the main application: design

How the marker placements of a tracked subject (a person or a rigid object) are calibrated, reviewed,
refitted, used for tracking and scored, with everything kept in the session database and done from the
main application or the `posetrak` command line. Screens:
[main-app-marker-workflow-mockup.html](main-app-marker-workflow-mockup.html) (open in a browser;
bracketed numbers below, such as [1.4], refer to it).

## 1. The loop

```
detect dots ─► subject masks ─► calibrate placements ─► propose ─► review ◄──────┐
     ▲                                  ▲                             │          │
     │                                  │                             └─ refit in the background
     └─ redetect, carrying decisions    └──────── save placements ◄───┘
                                                       │
                                       track with mask, proposals, decisions ─► score
```

A pose tracking run without dots ("pose run") comes first for a person: every step predicts the slots
from its poses. For an object it is a run on its coded markers. Placements and proposals are only as
good as that run, so every result records which run it came from, and the screens show it. Where the
run is wrong (a flipped object, a lost limb) proposals are wrong or missing.

Reviewing is the expensive step: a person watches pictures and decides, tracklet by tracklet, over
thousands of tracklets per minute of footage. The design spends its effort there: decisions improve
the remaining proposals, the screens say where looking is worth it, and what better detection
settings can fix is not left to hand work.

Rules that shape the design:

- Tracking, review, refit and scoring work from the session database alone. YAML attachment sets
  remain only as import and export.
- Anything a later result depends on is a new immutable version: placement sets, proposal sets,
  frozen truth, scores. Only the review decisions in progress are editable.
- A human decision is never changed, removed or extended by an automatic step. Automatic steps
  change only what is undecided, and never overwrite a locked placement.
- What a person decided and what a program proposed look different everywhere, and only the former
  counts as verified.
- Final acceptance of a placement is a human act, and can be changed later.
- A time range used for scoring never feeds anything that produced what is scored, and each score
  says whether that holds.
- Several subjects can be reviewed, proposed and tracked over the same dots. No table or screen
  assumes one subject.
- Nothing depends on the physical kind of marker. A placement is the position of the observed dot
  centre in its bone's frame; a surface normal is optional (without one the slot is treated as
  visible from every side).

## 2. Data

New tables are in the session database. All of them follow the schema documentation rule (every
column commented, listed in `DOCUMENTED_TABLES`), are registered in `deletion.py` and
`transfer_plan.py`, and are covered by session export. Subjects are `capture_subjects.id`, so a
person and an object are handled alike. The base skeleton of an object is its rigid-body skeleton and
its slots are that skeleton's dots, all on one joint.

### 2.1 Placements

`marker_placement_sets`: one immutable version of one subject's placements.

| column | holds |
|---|---|
| `id` | uuid |
| `subject_id` | `capture_subjects.id` |
| `parent_id` | set this version was made from; NULL for a first version |
| `origin` | `calibrate`, `refit`, `review` (saved from a refit during review), `edit` (human change) or `import` |
| `name`, `note` | display name; free text or NULL |
| `base_skeleton_id` | skeleton whose bone frames the offsets are expressed in |
| `skeleton_id` | skeleton composed from the base and this set's usable rows; NULL if none is usable |
| `pose_run_id` | pose run the fit used; NULL for `import` and `edit` |
| `detection_run_id` | dot detection run the fit used; NULL as above |
| `seg_quality_run_id`, `seg_revision` | mask used and its revision; NULL without a mask |
| `truth_id` | `dot_truth_sets.id` a refit used; NULL otherwise, and for a refit from several truth sets |
| `time_start_s`, `time_end_s` | range calibrated, or stated at import as fitted on, seconds on the detection run's timing; NULL otherwise |
| `created_at` | UTC |

`marker_placements`: one row per slot of a set.

| column | holds |
|---|---|
| `set_id`, `marker_name` | key |
| `row_idx` | position in the set; the order of the markers in the composed skeleton |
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

`marker_fit_inputs`: `set_id`, `detection_run_id`, `camera_instance_id`, `tracklet_id`,
`first_frame`, `last_frame`, `marker_name`: the labelled dots a fit used. With the inputs of the
parent sets this says which footage a placement has seen, which scoring checks (2.6). A set made by
calibration records its range in the header and no rows. An imported set records neither unless the
import states what the file was fitted on (dot run, pose run and range, kept like a calibration's);
without that its scores say that its independence is unknown. The statement is the importer's: it
cannot be checked. A set that states a range but has no input rows (a calibration, a stated import)
may have used any tracklet seen there, so all of them are left out of a score outside it.

`marker_unplaced_clusters`: `set_id`, `cluster_idx`, `parent_joint`, `offset_x/y/z`, `n_samples`,
`n_windows`: rigid dot clusters a calibration found that no slot took. This is where missing slots,
and markers worn but not in the catalog, show up.

Rules:

- A set is never updated. Accept, reject, lock, edit and add each write a new set with
  `origin='edit'` (a set is a few dozen rows). The screen batches the changes of one sitting into
  one version on "Save".
- Editing an offset or adding a slot by hand sets `source='manual'` and `locked=1`. The user may
  unlock. Accepting does not lock (question 3).
- Calibration and refit take a parent set. A locked row is copied; what the new data says about it
  goes to `locked_disagreement_m` and is shown, never applied. A "refit locked slots too" option,
  off by default, overrides this for one run.
- A refit that moves an accepted, unlocked slot clears its `review`.
- A set that is not fully accepted may be used for tracking, since tracking is needed to judge
  placements; the run is marked.
- Placements for a capture where the markers were attached again are a copy as a new set of that
  capture's subject, every row unlocked and not judged, to be calibrated or refitted there.

### 2.2 Relation to the dot-augmented skeleton

The skeleton the tracker reads is derived from a set: the base skeleton plus one `markers:` entry on
the dot track per row that is not `rejected` and is either measured (`source` other than `nominal`)
or `accepted`. For an object the dots of the base are replaced by the rows. The composer is the code
of `tools/build_dot_augmented_skeleton.py` moved to `posetrak/markers/skeleton.py`. It runs when the
set is written; the result is an ordinary content-addressed `skeletons` row with `parent_id` the
base. The tracker is unchanged.

"Use for tracking" sets the subject's default skeleton to the composed one; the previous value is
shown beside it so it can be put back. `capture_persons.default_skeleton_id` exists; the same column
is added to `capture_objects`. A pose run must use the set's base skeleton or one composed from it;
calibration and refit refuse another base, because offsets mean nothing in other bone frames.

### 2.3 Proposals

One proposal pass covers a set of subjects over a time range: a tracklet gets at most one slot among
the slots of all of them.

A proposal set is the group of rows of `dot_assignment_proposals` with one `proposal_set` id.
`dot_assignment_proposals.placement_set_id` names the placement set that predicted a row (NULL for
proposals made from a file). It is kept per row, not per set, because a set saved from a review holds
both refitted rows and rows copied from earlier sets, and a set extended over a further range may
use other placements there.

`dot_proposal_passes` has one row per execution of `markers propose`: `proposal_set`,
`detection_run_id`, `subject_id`, `placement_set_id`, `pose_run_id`, `time_start_s`, `time_end_s`,
`seg_quality_run_id`, `seg_revision`, `mask_label`, `skipped_cameras`, `max_cost_px`,
`sure_limit_px`, `created_at`. A set saved from a review has none; a pass over several subjects
(3.10) writes one row per subject.

`dot_assignment_proposals` has one row per tracklet, or per part of a split tracklet. `subject_id`
is the subject of the slot (NULL without a slot). New columns: `nearest_slot` and
`nearest_subject_id` (for a row without a slot; its distance is `cost_px`; NULL when no slot faced
the camera), `check_reason` (why a row with a slot is not `high`: `far`, `slot_taken`,
`may_switch`, `gap_switch`, `conflict`, `small_margin`; NULL otherwise), `switch_first_frame`,
`switch_last_frame` and `switch_slot` (the stretch and the nearer slot, with `may_switch`; with `gap_switch` the
missing frames of the gap and no slot), and
`unsettled_previous_slot` (in a set saved from a review: the proposal before a change of the refit
that nobody had decided about, empty for none; NULL without such a change).

`dot_tracklet_screens`: `proposal_set`, `camera_instance_id`, `tracklet_id`, `first_frame`,
`last_frame`, `outcome` (`too_short`, `off_mask`, `camera_skipped`, `far_from_all`),
`on_mask_fraction` (NULL if not tested). Every tracklet of the range is then in exactly one of the
two tables, which is what the timeline's mask filter and "why" need.

### 2.4 Confidence

The tag exists to direct review, so `high` means "probably not worth looking at first". A proposal is
`high` only if all of these hold:

- its distance from the slot is at most the subject's **sure limit** (default 30 px for a person and
  10 px for a rigid object on 4K footage; stored per subject in the proposal set and adjustable).
  Corroboration by another camera never lifts a tracklet over this limit: two cameras given the same
  wrong slot corroborate each other;
- no other slot is clearly nearer for a sustained stretch of the tracklet (nearer by the **switch
  margin**, itself within the **switch distance**, for 5 consecutive frames; 10 and 15 px for a
  person, 5 and 10 px for an object). The linker sometimes follows one dot and continues on its
  neighbour, and the median distance of such a tracklet can look excellent (one that changed dots
  after a third of its length had a median of 4 px);
- the dot does not jump across a short gap. The linker bridges up to a few missing frames, and when a
  second dot is close it may continue on that one without any slot being nearer. The **gap re-check**
  (`posetrak.markers.gaps`) takes each gap of at most 30 frames and compares the dot after it with the
  motion before it carried forward, and the dot before it with the motion after it carried back; the
  smaller of the two misses is the jump, and a jump over 20 px (4K footage) is `gap_switch` over the
  missing frames. It only flags: no assignment changes. Dot size and the nearest other tracklet were
  tried as further cues and did not separate changes from continuations, so they are not used;
- it has the margin over the next slot, or corroboration, and no conflict.

Assignment gives slots by tracklet-time: a short tracklet holding a slot must not push a long one
overlapping it to a second-best slot. A tracklet that still got other than its nearest visible slot
is not `high` (`slot_taken`).

Measured against hand decisions. The limits were chosen on these same decisions, and part of the
person's range had been used to fit the placements, so a score range has to confirm them:

| subject, proposed tracklets decided by hand | tag rule | `high`: wrong | not `high`: wrong |
|---|---|---|---|
| person, 835 | margin and corroboration only | 724: 34 (4.7 %) | 106: 38 |
| person, 835 | with sure limit and switch test | 637: 22 (3.5 %) | 198: 55 |
| rigid object with seven dots, 222 | margin and corroboration only | all tagged `high`, including the wrong ones | none |
| same | with sure limit and switch test | 208: none | 14: all 3 wrong and the 1 that changes dots |

The switch test alone flagged 4 of the object's tracklets, one of them the real change of dot, over
exactly the frames that had been given to the other dot by hand; on the person it flagged 51, of which 18 were wrong,
against 9 % wrong overall. Over the limit does not mean wrong (most such object proposals were
right); it means look.

### 2.5 Decisions, ranges and frozen truth

`dot_assignment_edits` stays the working state of a review, per trial and detection run, shared by
all subjects. `subject_id` is the subject of `slot_name` and is always written with a slot; NULL for
`reject` (not a marker) and `other` (a marker of something that is not a subject of this capture). A
marker of another tracked subject is assigned to that subject's slot. New:

- kind `split`: `first_frame` is where a further part of the tracklet begins. It carries no label and
  is not passed to the tracker. Parts are then decided like tracklets (ranged edits). A decision
  made before the split stays on both parts until changed. Removing the split joins the parts.
- `method`: `one` (decided on this tracklet), `bulk` (set on many at once without opening each) or
  `carried` (copied from another detection run).
- `carried_from_id`: the edit a carried one came from; NULL otherwise.

Undo and "clear" delete rows, as today.

`dot_review_ranges`: `id`, `trial_id`, `detection_run_id`, `name`, `time_start_s`, `time_end_s`,
`role` (`learn` or `score`), `shown_proposal_set` (for a score range: the proposal set on screen
inside it; NULL for a learn range), `created_at`. A score range overlaps no other range. Time outside
any range is learning footage.

The review lists every tracklet that any proposal set of the detection run lists, each with the
proposal of the newest such set, so that a pass over another time does not take reviewed ranges out
of view. A tracklet reaching into a score range keeps the pinned set's proposal (none if that set
does not list it). A score range is pinned when it is first shown and a set covers it, to the newest
such set; a range made on the command line before any pass over it stays unpinned until then.
Deleting a range and making it again pins anew. Tracking with proposals still takes one set (2.6).

`dot_truth_sets`: `id`, `trial_id`, `detection_run_id`, `range_id` (NULL for imported truth),
`name`, `description`, `time_start_s`, `time_end_s`, `proposal_set` (shown during the review; NULL
if none), `created_at`. `dot_truth_segments`: `truth_id`, `camera_instance_id`, `tracklet_id`,
`first_frame`, `last_frame`, `label_kind` (`slot`, `not_a_marker`, `other`), `subject_id`,
`slot_name` (both NULL unless `slot`), `method`.

Freezing copies the effective human decisions of every edited tracklet, clipped to the range. It
reads the edits themselves, not the tracklets of the newest proposal set, so a decision on a
tracklet without a proposal is kept. It reports how many tracklets in the range are undecided or
decided only in bulk. Undecided ones are not scored. Truth is bound to its detection run (tracklet
ids). `proposal_set` is the set pinned on a score range; for a learn range it is NULL, since what was
on screen is not recorded. A decision that names no subject is of the one subject whose placements
have a slot of that name, else of the subject given to the command, else of the only subject of the
capture with placements.

### 2.6 Tracking runs, scores and independence

`tracking_run_persons` gains `dot_rules_recorded` (1: `tracking_dot_rules` holds every rule the run
was given, possibly none; NULL: not recorded), `dot_detection_run_id`, `placement_set_id` and
`dot_edits_trial_id` (each NULL when not used).

`tracking_dot_rules`: `run_id`, `person_id`, `row_idx` (order; a later rule overrides), `camera_instance_id`,
`tracklet_id`, `first_frame`, `last_frame`, `kind` (`assign`, `suggest`, `forbid`, `reject`, `other`),
`slot_name`, `origin` (`proposal` or `edit`), `proposal_set` (of a proposal rule; a run may use
several). A copy of the rules the run was given, written by the runner, for failed runs too. The CSV
the tracker reads is a temporary file; later edits do not change what a run is known to have used.

Which proposals a run follows: with `--dot-proposals`, what the review of the trial shows, so that
each tracklet takes the newest set listing it and a tracklet reaching into a score range takes the
set pinned on that range (none if that set does not list it); with `--proposal-set`, which may be
repeated, each tracklet takes the newest of the named sets that lists it, and pins do not apply. A
newer pass therefore replaces older proposals over its own range only, also when it used older
placements.

**Explanation topics.** Tables that explain a run's decisions are large (the dot outcomes below are about
100 MB per minute of tracking and add 2.5 % to the run time), so a run writes them only for the topics
named in its tracker config: `tracker_configs.explain`, a comma list (`all` = every topic, NULL = none),
the TOML key `tracking.explain`, `posetrak track run|run-persons --explain TOPICS`, `posetrak config edit
--explain TOPICS` and the tracker's own `--explain`. An unknown topic is refused before tracking, with
the known topics listed. A topic is one registration: its name in `kExplainTopics`
(`cpp/include/posetrak/core/explain.hpp`) and in `TOPICS` (`posetrak.tracker.explain`), its table writer
in the tracker under `explain.has("<name>")`, and its reader, which says `not recorded; run with
--explain <name>` for a run with no rows rather than an empty result. The only topic now is `dots`.

`tracking_dot_outcomes`, written by the tracker for runs with dot slots and the `dots` topic, one row per dot candidate, camera and step: `run_id`, `tracker_step`, `camera_idx`,
`candidate_row`, `tracklet_id`, `video_frame`, `x`, `y` (undistorted px), `outcome`, `person_id`,
`marker_idx`, `mahal_cost`, `excluded_by`. The outcomes: `assigned` (won a slot); `slot_taken` (within
the gate of a slot that the solve gave to another candidate, or the candidate to another slot);
`outside_gate` (no slot that no modifier excluded was within its gate); `excluded` (a slot within the
gate was excluded by a cost modifier such as the mask gate, named in `excluded_by`); `no_slot` (the
camera had no slot to compare with; `marker_idx` and `mahal_cost` are NULL). `marker_idx` is the
assigned slot, else the cheapest one; `mahal_cost` is its cost after the modifiers. Slots of another
keypoint class and slots of subjects that do not own the candidate do not count as slots. A candidate
that several subjects of a joint run may claim is written once, to the run of the subject it was
assigned to, else of its cheapest slot. About 400 000 rows per minute of six-camera footage with 60
dots a step; the full per-slot trace stays opt-in. `posetrak.markers.dot_outcomes` reads it for the
"why" box.

`dot_scores`: `id`, `truth_id`, `subject_id`, `kind` (`tracking` or `proposals`), `run_id`,
`proposal_set` (the one that applies to `kind`), `placement_set_id`, `independence` (`independent`,
`not_independent` or `unknown`), `independence_reason` (NULL if independent), `shown_in_review`
(1 if the scored proposals were on screen during the review), `created_at`. `dot_score_counts`:
`score_id`, `truth_kind`, `truth_slot`, `got_slot` (empty string: none), `confidence` (proposals
only, else empty), `method`, `n`. Precision, recall, per-slot results, confusions,
high-confidence precision and "unassigned among placed slots" are queries on it. `n` counts
tracklet-frames (every third labelled frame for a tracking score). A labelled tracklet that has no
proposal counts as given no slot, not as absent. Figures leave out bulk decisions, which are listed
in a line of their own.

A score is **independent** of its truth range unless one of these holds; the first that does is the
recorded reason:

- the scored placement set, or an ancestor, has fit inputs or a calibration range inside the range;
- the pose run behind those placements or proposals followed decisions inside the range;
- the scored tracking run was given edit rules inside the range.

Rules count where they reach into the part of the range that the run tracked. The proposals a run was
given there bring in their placement sets and pose runs, which are judged the same way.

A score is **unknown** if none of these is found but the records leave a gap: a placement set in the
history that was imported without a statement of its footage, or that is no longer in the session;
proposals that do not name their placement set or pose run; a pose run or scored run with dot slots
that has no record of its rules (`dot_rules_recorded` NULL). A run whose skeleton has no dot slots
cannot have followed any.

Tracklets that reach across an end of a score range have their frames inside it kept out of every
fit; those of them with frames used in a fit are left out of the score. Independence from decisions
is all this guarantees: the videos, the detection settings and any threshold tuned after looking at a
score are shared.

## 3. Screens

Everything is in `PersonPanel` of the main viewer and the corresponding object view.
The dot view (`app/ui/dot_view.py`, data and dope sheet in `app/ui/dot_timeline.py`) is in them, behind the switch "Person tracks | Dots" above the crop grid.

### 3.1 Markers box in the sidebar [1.1]

A checklist in the order of the loop, each line with its state and one button. Lines that differ
between subjects (pose run, placements) have one entry per subject. A line that cannot run yet says
which line to do first. No wizard: the loop is repeated from different places.

| line | shows | button opens |
|---|---|---|
| Dots | detection run, candidates per camera per frame | detection dialog [3] |
| Masks | segmentation, revision, frames covered, one label per subject | segmentation panel; later "From tracked pose…" |
| Pose run | run used for prediction, per subject | selector |
| Placements | current set per subject, slots placed / accepted / locked | placements screen [5] |
| Proposals | set, share of tracklets with a slot | "Propose…" (range, subjects, set, mask) |
| Review | decided / left, per range | dot timeline [1.4] |
| Frozen truth | truth sets with ranges | "Freeze range…" [6] |
| Scores | latest per truth set and subject, with independence | score table [7] |

### 3.2 Cameras and time [1.2]

The review screen is the crop grid of the person view, which already shows all cameras with a time
scrubber, playback, a maximised single camera and zoom and pan. Required in the dot view:

- all cameras visible, with one focused large; the focused camera is switched by clicking another
  or with keys, and the time and the selected tracklet stay;
- scrubbing by dragging the ruler, single frame steps, and playing the selected tracklet's span in
  a loop;
- free zoom and pan in every camera (wheel and drag), kept while time changes; "follow selection" is
  a toggle, not the only mode; one action returns to the whole frame;
- dot rings labelled with subject and slot, click to select. The other cameras mark the tracklets
  that meet the selected one in 3D, as a help to look, without assigning anything.

An object seen without person tracks uses the same grid on full frames (`FrameService`).

### 3.3 Dot timeline [1.4]

A switch above the lower area: **Keypoints | Dots**. "Dots" replaces the keypoint timeline with the
dope sheet of the focused camera. A subject selector [1.3] chooses which subjects' slot rows are
shown; rows are grouped by subject, then body part. The slot list is the catalog (or the object's
skeleton) plus the placement set's slots, so a slot that is not placed yet can be assigned, which is
how it gets placed.

Reused from the former standalone review: `ReviewData` (extended), `DopeSheet` (moved to `app/ui/dot_timeline.py`),
the context menu, keys, duplicate-claim marking, undo. `posetrak.markers.review` stays the edit
store. Dropped: `FramePane`, `ReviewWindow`, the command line entry, and the "edit applies to"
selector, whose job splitting does visibly.

**Bars** [1.5] show who decided:

| bar | meaning |
|---|---|
| solid, white border | your decision on this tracklet |
| solid, dashed border | decided in bulk or carried from another detection run |
| outline, green | proposal, `high`: not verified |
| outline, amber with a letter | proposal to check; the letter is the reason |
| dot in a corner | proposal changed by the refit and not yet settled; the tooltip gives the old slot |
| solid purple, solid pink | slot of the tracking run, or of the truth set, chosen under "Showing" |
| thin magenta stripe | the chosen run or truth set and your decision differ |
| tick inside a bar | the tracklet may change dots here |
| empty outline on a slot row | the slot should be visible in this camera and no tracklet is there |

Tracklets of one slot that overlap in time are drawn on further rows of that slot, so that each can be
selected and the clash resolved.

Empty outlines show missed detections without searching for them; right-click gives "Why not
detected?" (3.7).

**Split** [1.6]: key S, or "Split here" in the menu, cuts the selected tracklet at the playhead. The
parts are separate bars: each is selected, assigned, forbidden or rejected on its own, and keys act
on the part under the playhead. A suspected change of dot offers "Split here and give that part to
<slot>" as one action, cutting at the ends of the suspect stretch. "Join parts" undoes a split. The parts of an undecided tracklet get a
proposal each.

**Assign** [1.7]: Space or right-click opens a list with the likely slots on top, numbered, so that
keys 1-8 assign without the list: the slots chosen before in place of the same proposal (mirrored
sides count; at most four, so that nearby slots are not pushed out), then the slots nearest on the
body or the object, the opposite side last. Below them a text box filters all slots of all subjects
by name, then come the groups by bone. Walking nested body-part menus is the slow path.

**Stepping** [1.8]:

| key | does |
|---|---|
| N | next undecided tracklet with a proposal on the slot row being walked, `high` ones included |
| M | first undecided one of the next slot row |
| C | like N, among those to check, or next flagged decision |
| A | accept the proposal; on a changed one: the change is right |
| R | revert a changed proposal |
| F | clear the flag |
| 1-8, Space | assign |
| S | split at the playhead |
| W | split off the suspect stretch and give it to the nearer slot |
| Del, O | not a marker; other marker |
| P | play the tracklet |
| Ctrl+Z | undo |

Deciding (A, 1-8, Space, the menu) keeps the selection and the playhead, since a decision is often
checked on the frames around it afterwards; moving on is N, C or M.

N and C walk a slot row of the focused camera (the proposed slot) in time order, then the next row
in the order of the timeline, then the next camera: decisions about one slot come in a series, which
is much easier than jumping between slots, above all where slot names say little. The row walked is
the one the tracklet was on when it was selected or reached; giving it another slot does not move
the walk there. "All cameras by time" is the other order, through all cameras and rows by start
time; M goes to the first undecided one of the next slot row in both orders, and N then goes on in
the chosen order from there. "Accept all high" works on one camera and range, writes
`method='bulk'`, and is disabled inside score ranges.

Where a stretch of a tracklet is suspected, the line under the view says what the proposal pass
found (which slot the dot is nearer than the proposed one, at which times and frames) and what W
will do about it.

**Ranges and progress** [1.9]: drag in the ruler to make a range and give it a role. The ruler shades
learn and score ranges differently. A table under the timeline gives, per range and camera, the
tracklets decided of those with a proposal (count and share of tracklet time), how many are left to
check, bulk decisions and flags. Clicking a cell goes to the first undecided one.

**Unassigned tracklets** [1.10] can be as many as the rest (an object beside the person holding it:
201 of 423 had no slot, 60 of those shorter than 15 frames). They are not decided one by one. Each
tracklet without a slot goes into the first of these groups that holds
(`posetrak.markers.unassigned`):

| group | rule | handling |
|---|---|---|
| possibly a missed marker | within the sure limit of a slot that is free at that time, or one of a cluster within 6 cm of such a slot | included in N and C, on the row of that slot; 1 assigns it |
| unplaced cluster | one of a cluster that is near no free slot | listed per cluster; "assign its cluster to a slot" |
| near a slot | within the furthest distance a pass proposes at, of a slot that is held or beyond the sure limit | collapsed; not stepped through, not marked in bulk |
| without a pose | the pose has no state at its frames | collapsed |
| far from everything | the rest, longest first | collapsed; never stepped through; "mark all as not a subject's marker" (bulk), per camera or per camera and learn range, one undo |
| on another subject | possibly missed, cluster or near, with the slot belonging to a subject that is not shown | shown under that subject's slot when it is selected |

A **cluster** is a marker no slot accounts for: tracklets of at least two cameras whose rays meet
(median 3 px, 90th percentile 6 px, joined as in `grouping.py`), at least 30 triangulated moments,
moving at least 5 cm in the world, staying within 3 cm of one place in a bone's frame and within
30 cm of some slot. Clusters of one bone within 3 cm are one. Slots without a place count at the
catalog's expected place.

"Near a slot" is a group of its own because a distance alone cannot tell such a dot from a marker
the placements are not yet good enough for. On a person's first proposal pass, judged by the places
the slots had after review, 17 of the 62 tracklets without a slot that were later decided as a
marker are in it; judged by the places before review, 28. It can be large: on a person and an object
together, 1158 of 1424. Taken without their proposals, none of 1019 hand-decided tracklets of a
person and none of 246 of a rigid object comes out as far from everything. Before a slot has been
placed at all, its markers can: 2 of 62 in the person's first pass, both of a slot known only from
the catalog.

False detections that still need a look, such as specular highlights along the edge of a person lit from
behind, are mostly not far from everything: of 207 tracklets one reviewer marked as not a marker on a person
and an object, two cameras holding nearly all, 151 carried a slot proposal in a pass without those decisions,
52 were near a slot and 2 far. They sit a few pixels inside the mask edge, where real markers also appear, so
the mask is no rule for them. They are marked one by one from the keyboard: U goes to the next undecided
tracklet without a slot of the camera, in order of start time, and Delete marks it. Many are marked at once
by dragging a box over their bars on the sheet (Ctrl+click adds or removes one) and Delete: the undecided
ones are marked as bulk decisions with one undo; decided ones and those in score ranges are left and counted.
The menu of a learn range marks what is left over after the real markers are accepted: every tracklet of the
camera wholly inside it with no part decided, except those proposed for a chosen subject, as one bulk action.

Assigning a cluster records the tracklet it was invoked on as decided by itself, so that it places
the slot (3.4), and the others as bulk decisions. Bulk marking and cluster assignment leave parts
with time in a score range. The groups follow the decisions: each refit pass recomputes them, and
with the refit switched off a pass computes only them.

A tracklet left alone stays undecided and is not scored; all that is lost is knowledge about false
detections. Screened-out tracklets (too short, off mask) are not listed: no pass records them yet
(`dot_tracklet_screens`, section 4).

**Source, mask, why** [1.11]: the "Showing" selector chooses "Proposals and decisions", "Tracking run <name>"
or "Truth set <name>", for every view at once, and each slot is marked with its origin (see
`docs/roadmap/features/subject-calibration/design.md` section 4); a mask filter shows all, on mask or off mask. One box explains the selected tracklet: screen outcome;
proposal with distance, margin, support and check reason, or the nearest slot and its distance; with
a run, the share of steps per outcome ("outside gate 64 %, nearest forehead, cost 31 against gate
9.2; excluded by mask 12 %"). Runs without outcome rows say they did not record them.

### 3.4 Refit while reviewing [2]

After a decision, placements are refitted in the background from the decisions so far, and the
proposals of **undecided** tracklets are recomputed.

- Input: decisions with `method` `one` or `carried`, outside score ranges, on top of the saved
  placement set. Never proposals or any other output of the program.
- Fit: for each slot with decisions, the median of the labelled dots triangulated in the bone frame;
  least squares on camera rays where there are fewer than 30 two-camera samples; a normal is dropped
  where more than 10 % of the labelled sightings lie behind it. Locked slots do not move. A slot
  fitted from one camera is marked unverified in the saved file.
- Effect: replaying the decision order of a hand review of 456 tracklets, the proposal on screen
  differed from the final decision 86 times with fixed proposals and 59 times with refitting
  (45 corrections avoided, 18 new ones caused); 65 times if the screen is one pass behind. Fitting
  one 10 s half of the range and proposing the other gives 92.8 % precision and 91.4 % recall,
  against 92.3 % and 81.4 % on the saved placements.
- What limits it. With the assignment taking the cheapest tracklet first, instead of long tracklets
  within the sure limit first, the same replay needs 54 corrections and the halves give 94.2 % and
  92.9 %: with refitted placements the distance says more than the length. A worn marker that the
  slot list lacks, beside one that it has, accounts for further corrections (59 against 52 with its
  14 tracklets removed).
- Correcting each bone's pose per window from the decided dots (`autolabel.refit_bones`) is not
  used: 57 corrections against 59, but 22 new ones caused against 18, and no difference with the
  screen one pass behind.
- Labels are **not** copied to other cameras that agree in 3D. In the same replay copying made things
  worse (112 or 87 corrections, depending on strictness), because 18-31 % of the copies were wrong,
  mostly neighbouring or mirrored slots: agreement of two cameras is too weak a test. The refit
  reaches the other cameras anyway, through their proposals.
- Cost, on 1430 tracklets of a person: 14 s for the first pass after opening, 1.3 s from a decision
  to the refitted screen, with the window blocked for about 0.25 s of it. A rigid object with 580
  tracklets: 2.5 s and 0.3 s. The pass runs in a worker thread; decisions made during a pass share
  the next one. The selected tracklet's proposal does not change under the cursor. A switch [2.1]
  turns the refit off.
- Changed proposals are marked, counted in the status line [2.2] and listed, since a refit can also
  make a right proposal wrong. An entry shows the proposal first seen and the present one, and stays,
  however often it is looked at, until its tracklet is decided: "right" decides the new proposal,
  "revert" the previous one. Where the new proposal is no slot, "right" refuses the previous slot;
  where there was none before, "revert" refuses the new one. Settled entries stay listed, marked,
  until they are cleared or the view is closed; undo reopens them. A later refit that changes an
  unsettled entry again keeps its previous proposal, and one that changes back to it removes the
  entry. Whether an entry is settled is read from the decisions, so every way of deciding settles it.
- Decisions are checked, never changed [2.3]. Flagged: the same slot on two dots of one camera at
  once; rays that do not meet the same slot's tracklets in other cameras; a dot far from its slot
  refitted without that tracklet; a decided tracklet that may change dots. A flag is a list entry
  with its evidence; the user changes the decision or clears the flag.
- Clearing a flag says that the decision stands. It changes no assignment, can be undone or restored,
  and is stored in the session (`dot_flag_dismissals`). The flag stays cleared while it says nothing
  materially new: the same kinds of reason naming the same other dots or slots, a suspected change of
  dot moreover on overlapping frames. Distances and frame counts are not material, nor is a reason
  that went away. A new kind of reason, another dot or slot, or a different decision shows it again.
- The result is held in memory and follows from the saved set and the decisions. "Save placements"
  writes it as a new set (`origin='review'`, with its fit inputs) and a proposal set, and closing the
  view with unsaved changes offers to save. A review starts from the newest set of its subject. The
  changed entries still unsettled at saving are stored with the proposals
  (`unsettled_previous_slot`) and listed again; settled ones are not. Freezing and tracking offer to
  save once the view starts them.

The pose run is not recalculated by this: the refit moves markers on a given skeleton motion. "Track
the learn ranges with these decisions" is an explicit, slower step that gives a better pose run to
propose from; it is given no rules inside a score range.

**Score ranges** [2.4]: inside one nothing updates. The view shows the proposal set pinned on the
range, no changed marks, no "accept all", and decisions there feed no fit. Making the range a score
range before reviewing it is what keeps its score honest; turning a range already used for learning
into a score range is allowed, and its scores come out as not independent. Proposals stay visible
there (question 1), which saves much labour and anchors the reviewer; the score says that they were
shown, and a comparison with another proposal set on the same range favours the one that was shown.

### 3.5 Freeze, refit, score [6, 7]

"Freeze range…": count of decided, bulk and undecided tracklets per camera and subject; the undecided
ones can be listed in the timeline before confirming.

"Refit from truth…": subject, parent set, truth set(s) of learn ranges, pose run, "add slots found in
the truth" (on), "refit locked slots too" (off). The same fit as 3.4. A slot with neither
triangulated samples nor rays keeps its parent row or stays missing, with the reason in the report. A
slot seen by a single camera is marked unverified. The result opens on the placements screen with the
move column.

Score table: one row per score: truth set, subject, what was scored, precision, recall,
high-confidence precision, unassigned share of placed slots, independence with its reason, "shown in
review". Expanding a row shows per slot results and confusions. A slot seen by fewer than two cameras
in the truth is shown as unverified.

### 3.6 Calibrate and placements [4, 5]

Calibrate dialog: subject, parent set (or "catalog only"), modules, dot run, mask, pose run, range
(from the timeline selection), "refit locked slots too" (off). Runs as a job with progress per window
and cancel. Ends on the placements screen with the new set.

Placements screen: a table of the set: slot, bone, source, state, lock, samples / windows / cameras,
spread, rms, confidence, move against the parent set, locked disagreement. Catalog slots without a
row are listed as "missing"; unplaced clusters below. Actions: Accept, Reject, Lock, Unlock, Edit…
(offset, normal, marker type, in numbers), Add slot from cluster…, Save as new version, Use for
tracking, Import…, Export…. Selecting a slot highlights its predicted position in the camera
pictures. Hand placement has three routes, in order of preference: assign the dot's tracklets in the
review and refit; take an unplaced cluster for the slot; type or import numbers (from the Blender
reference workflow). A 3D placement editor is not part of this design.

### 3.7 Detect dots [3]

A tool window on the shared shell (`app/ui/dot_detection_window.py`, `app/ui/tool_shell.py`), opened from a trial or
from the dot view. Per camera [3.1]: threshold, minimum blob size, veto fraction, highest saturation; for all cameras the
background (none, blacklist, subtract) and optionally a mask run whose subjects are kept out of the background. A live
check of the frame under the playhead shows what the settings accept and reject. The run is attached to the
person sequence that meets its range when it ends, unless that sequence is tracked or edited.

Visible markers are missed for different reasons on different cameras, so one setting for all does
not do. Of 2278 camera sightings of a person's markers that had no tracklet, although two other
cameras placed the marker and the camera faced it (occlusion ignored):

| share | cause | what helps |
|---|---|---|
| 30 % | faint spot far below the threshold, nearly all on one under-exposed camera | exposure at capture; a lower threshold on that camera |
| 17 % | bright pixels rejected for size or shape, mostly a camera where only a pixel or two of a small dot pass the threshold (minimum area 4 px) | minimum size and threshold per camera |
| 10 % | vetoed by the background filter | veto fraction; a background without the subject |
| 9 % | dot-shaped, below the threshold | threshold per camera (200 instead of 235 recovered over half of the misses of a related sample, at about a quarter more candidates) |
| 24 % | no spot with enough contrast, or no dot shape at any threshold | nothing in detection: hidden or too oblique |
| 10 % | detected, but screened out or not reviewed | review and screening |

On a swung object blurred dots add to these: 2-13 % of the frames where a dot faces the camera are
rejected by shape and 12-16 % leave only a faint streak, 2-6 % are vetoed by the background, and for
the dot beside the hands 40 % show nothing at all.

**Check on a frame** [3.2]: runs the detector on the frame at the time cursor with the dialog's
settings and draws the accepted candidates and, in other colours, the rejected blobs with their
reason. Where a range has decisions, "Compare" samples frames across it and reports per camera how
many labelled dots the settings keep, how many they lose, and how many new candidates appear on the
subjects' masks. The background is built once per camera and setting and cached.

**Why not detected?** [3.3]: click a point, or an empty outline in the timeline. Reported from the
run's recorded settings, in the order the pipeline applies them: peak brightness against the
threshold; blob area against minimum size; shape (compactness, streak width and length); saturation;
background brightness against the veto fraction; detected but outside the mask or in too short a
tracklet. The answer names the setting that would let the dot pass, if any. It is the detector's own
code path returning its reason for rejection, not a second implementation of the tests.

A background built without the masked subject keeps a standing person's own dots out of the
background, but then shows what is really behind them: a dot in front of a lamp or window is vetoed
by it when any bright background pixel vetoes. In one capture the mask-aware background recovered 393
of 990 missed sightings, all of foot and shin dots, and lost 91 of 197 head-dot sightings. The veto
therefore applies only where the frame still shows what is bright in the background: at least half of
the background pixels at or above the veto level near the candidate must be that bright in the frame.
The same capture then keeps all 393 and all 197, with 0.5 to 1.9 more candidates per frame and camera.

Requiring a dot-shaped blob in the background instead does not work: thresholded at the veto level a
lamp or window yields large irregular areas whose edges pass as dots in the frame but not in the
background, and the candidates grew up to six times, mostly at fixed places off the subject. A run's
settings record which veto it used; "why not detected" on a run without the record applies the veto on
any bright pixel, as that run did.

The dialog and the command build the run through one function (`posetrak.detection.dot_run.build_dot_pipeline`)
from the same option values, so equal settings give equal rows. The check of a frame and the reason of a missing dot
are one worker's answers (`app.pose.dot_detection.DotCheckWorker`), which holds the connection and the backgrounds of
the cameras it has looked at; reading video, building a background and detecting never run on the interface thread. The
run's settings, not the dialog's, apply to a reason asked in the dot view, so that it says why the run, not a new run,
lacks the dot. The run is stopped through the pipeline's stop event: the cameras end after the frame they are on and the
run is marked failed. Estimated time is frames times the measured seconds per frame (12.5 ms summed over the cameras,
16 ms with a background; 4K footage, cameras detected at once).

### 3.8 Redetection and decisions [3.4]

Detection runs are append-only, so new settings make a new run with new tracklet ids. "Carry over
decisions" matches by position: for each decided tracklet or part, the new run's candidates in the
same camera and video frame within 3 px, each candidate matched at most once.

A decision is a stretch of one tracklet part that one assign, reject or other edit decides, or that
one forbid edit covers; an edit overridden on all its frames decides nothing and is only counted.
Every decision gets exactly one result:

| result | what happens |
|---|---|
| carried | one new tracklet covers at least half of the decided frames: a ranged edit over the first to last matched frame, `method='carried'` |
| joined | one new tracklet receives two different labels: ranged edits with a split between them, flagged |
| divided | at least half is matched, on several new tracklets: each gets its part |
| lost | fewer than half of the decided frames have a match: listed with time and camera |

Frames of a longer new tracklet beyond what had been decided stay undecided: every undecided
stretch of a tracklet that received a decision is cut off by splits and shows up when stepping, if
it is at least 5 frames long (a shorter one would be a part nobody can judge, and stays with its
neighbour). Splits (where both sides are still on one tracklet) and forbid edits are carried, ranges
are copied without their pinned proposal sets, placements are unaffected. A run on which the trial
already has decisions is refused. Frozen
truth and scores stay with the old run; a range has to be frozen again on the new one, and scores of
the two runs are not comparable, because the candidates differ. The counts per camera are shown
before anything is stored.

### 3.9 Tracking [8]

Run tracker (`RunTrackerWidget`) takes the inputs of `track run` and `track run-persons`. Per subject, the
people table has a **Placements** column: the placement set of the markers calibration the subject uses,
else the newest set that composed its default skeleton (`posetrak.tracker.subjects.default_placement_set`);
choosing a set selects its skeleton and choosing another skeleton clears the set. The capture's objects
with a sequence in the trial are rows too, not included until ticked. A **Markers** group, shown while an
included subject has dot slots, holds what the commands take once per run: the dot detection run (those
the subjects' sequences hold their dots from), "follow my review decisions" of the trial (on when it has
some), proposals (none, as the review shows them, or one set), the mask and its saved revision (default:
the newest segmentation covering the trial) with each subject's label (default: the registry's; none:
no mask), and the strict mask with its settings. The strict mask box starts from the base configuration
and changes it only where it differs, as `--strict-mask` with its settings or `--no-strict-mask` do; the
other tracker settings are edited in the configuration tabs as for any run. A time range can be typed.

The dialog and both commands build each subject through `posetrak.tracker.subjects.subject_spec` (skeleton
of the set, mask label, dot rules, recorded placement set), pin the mask revision with `pin_segmentation`,
change the strict mask with `apply_strict_mask` and check a joint run with `joint_problem`, so the same
choices and base configuration give the same run record. When the followed decisions reach into a score
range or a frozen truth set within the tracked range, the group and the commands say that the run's
score there will not be independent (`independence_warnings`).

### 3.10 Person and object together

An object held by a person shares the pictures of their dots: reviewed one at a time, each review has
to mark the other's dots as foreign, and each subject's slots attract the other's dots. With both
selected:

- one dot detection run serves both; masks carry one label per subject, a tracklet passes the mask
  screen if it lies on any selected subject's mask, and the detection background keeps all of them
  out;
- one proposal pass assigns each tracklet among the slots of both;
- the timeline shows both slot groups; an assignment names subject and slot;
- truth is frozen once and scored per subject, with confusions across subjects counted;
- tracking runs both in one run, so that a candidate is used once.

Joint tracking of several subjects with a shared dot assignment already exists.
`posetrak track run-persons` (the tracker's `--person` mode) steps persons and objects together and
assigns the dots of all of them in one solve per camera, so a dot that the sequences of two subjects
share goes to at most one slot. A configuration may also couple subjects that come close with
cross-subject anchor observations (`cross_person_max_world_mm`; 0 turns it off).

Several subjects in the pass and the review:

- A slot is named by its marker name; where two subjects have a marker of that name, the review, the
  refit and `switch_slot` write `<subject name>/<marker>`. Stored decisions and proposals keep the
  marker name and the subject id.
- Distance limits (furthest proposal, `high` limit, switch distance) stay each subject's own within
  the one assignment.
- A subject without a mask label in the segmentation takes part with the tracklets that come near
  its slots; at least one subject needs a label when a segmentation is given. A tracklet taken only
  that way gets no slot of a subject that has a label, as a pass over that subject alone would not
  have listed it.
- The review (the dot view, which opens one subject's or all subjects' data by the proposals of the detection run) groups slot
  rows by subject and bone. The subject selector hides rows and keeps their proposals out of the
  walk, "accept all high" and the progress table. Digit keys offer likely slots of one subject.
- Saving a refit writes one placement set per subject that had fit inputs and one proposal set.
- A score is per subject; a dot of one given a slot of the other counts against both (it is a missed
  dot for one and not a slot of the other) and is listed as a confusion across subjects. What
  predicted the other subjects' slots in the scored pass enters the independence judgement.
- A tracking run of one subject receives the other's assignments and `high` proposals as `other`
  rules, and not its refusals.

A joint run takes the inputs of a single-subject run for each of its subjects:

| input | `track run-persons` | tracker with `--person` |
|---|---|---|
| review decisions and proposals | `--dot-detection-run` with `--dot-edits-trial`, `--dot-proposals` or `--proposal-set`; each subject gets its own rules, with the other subjects' dots as `other` | `--subject-assignments INDEX FILE`, one file per subject |
| segmentation mask, gating dots and used by the keypoint choice's mask filter and mask term | `--seg-run`, `--seg-revision`; labels from the subject registry, or `--seg-label NAME=LABEL` (0: no mask); `--strict-mask`/`--no-strict-mask` with its settings, in the one configuration | `--seg-run-id`, `--seg-revision`, `--subject-mask INDEX LABEL` |
| placement set | `--placement-set NAME=SET`, selecting that subject's skeleton | |
| trace of the assignment decisions | `--trace-steps FIRST LAST` | `--trace-assignment-start/-end`; each subject's entries go to its run |
| sequence, where a subject has several | `--sequence NAME=SEQUENCE` | in `--person` |

Each subject's run records its rules, detection run and placement set as a single-subject run does.
Options of the single-subject form (`--tracklet-assignments`, `--seg-mask-label` and the like) are
refused with `--person`, and the per-subject ones without it.

In the shared assignment a subject follows its own rules. In addition, a dot tracklet that one
subject's rules assign to a slot goes to no other subject whose rules do not assign it, so rules that
say nothing about another subject's dots cannot take them. A subject without a mask label is not held
against any mask.

The sequences of the dot-bearing subjects must hold a camera's dots from one detection run, the one
the rules name: only then is a dot one candidate. Their steps must start at one time with one step
length, and the settings of the joint solve must agree between their configurations, except dot noise,
gate and outlier limit, which each subject keeps. `run-persons` takes one configuration; per-kind
person and object dot settings of that configuration apply.

## 4. Command line

New group `posetrak markers`; it takes `--session` like the others, resolves ids by exact id, name,
then unique prefix, and `--json` on list and report commands. `--subject` is a person or object name
or id, repeatable where a command works on several.

| command | inputs | output |
|---|---|---|
| `markers import FILE.yaml` | `--subject`, `--base-skeleton`, `[--name]`, `[--parent SET]`, `[--drop SLOT]...`, `[--fitted-range START END --dot-run --pose-run]` | new set and composed skeleton; ids |
| `markers export SET` | `[--output FILE.yaml]` | attachment set YAML |
| `markers propose` | `--subject`... or `--set`..., `--dot-run`, `--pose-run`..., `[--seg-run] [--seg-revision] [--mask-label]...`, `--start`, `--end`, `[--skip-camera]...`, `[--max-cost]...`, `[--sure-limit]...`, `[--extend]`; repeated options are one for all subjects or one per subject | proposal set id; counts by tag and reason |
| `markers range` | `--trial`, `--dot-run`, `--name`, `--start`, `--end`, `--role` | range id |
| `markers progress` | `--trial`, `--dot-run` | decided, to check, bulk, flagged per range and camera |
| `markers freeze` | `--range` or `--from-json FILE`, `--name`, `[--description]`, `[--subject]` | truth set id; decided, bulk and undecided counts |
| `markers refit` | `--set`, `--truth` (repeatable), `--pose-run`, `[--no-add-slots]`, `[--include-locked]` | new set; per slot: method, samples, cameras, spread, move, or why not fitted |
| `markers score` | `--truth`, `--subject`, `--run RUN` (repeatable) or `--proposals SET` | stored score with independence |
| `track run` (existing) | plus `--placement-set` (instead of `--skeleton`), `--proposal-set`... (instead of what the review shows, 2.6) | run id; rules and inputs recorded |
| `markers calibrate` | `--subject`, `--dot-run`, `--pose-run`, `[--seg-run]`, `--start`, `--end`, `--module`..., `[--parent SET]`, `[--include-locked]` | new set; placed slots; unplaced clusters |
| `markers sets`, `markers show SET` | | versions of a subject; one set's rows |
| `markers edit SET` | `--accept/--reject/--lock/--unlock SLOT`, `--offset SLOT=x,y,z`, `--add SLOT=cluster:N` | new set |
| `markers use SET` | | the subject's default skeleton |
| `detect check` | `--capture`, `--sync`, `--camera...`, `--time...`, `[--start/--end \| --trial]`, dot settings as for `detect run`, `[--point x,y]`, `[--compare-run RUN]` (supplies settings, range, capture and sync), `[--dot-veto-unchanged/--dot-veto-any-bright]` | candidates and rejections with reasons; with `--point` why the dot is missed and which setting lets it pass; labelled dots kept and lost |
| `markers carry` | `--from-run`, `--to-run`, `--trial`, `[--max-px]`, `[--dry-run]` | carried, joined, divided, lost per camera; the joined and lost ones with time |
| `seg from-pose` | `--subject`..., `--pose-run`... (one per subject), `--start`, `--end`, `[--trial] [--name] [--seed-every S] [--skip-camera]...` | segmentation run seeded at the tracked poses: one label per subject (its registry label), each camera seeded by SAM2 clicks at the projected bones of a person and along the marker axis of an object, propagated by Cutie, reseeded every `--seed-every` s (default 5); run id |

Scoring a held-out range: make range B a score range before reviewing it; refit on learn ranges;
`propose` over A and B with the new set; review B; freeze B; track with `--proposal-set` and no
decisions in B; score. The independence stored with the score follows from the records.

`markers propose` takes the place of running the proposal module by hand.
`python -m posetrak.markers.evaluate_tracker` and the attachment-set arguments of `refit.py` are
replaced by these commands. A truth JSON written by
`evaluate.freeze` can be imported with `markers freeze --from-json FILE --subject`.

## 5. Implementation cards

In order. Each is small, leaves the application usable and is done when its test on a real capture
passes, run on a copy of the session. P = capture-025 trial 1 (person, wand timing, six cameras, with
a reviewed learn range A and score range B); O = capture-025 trial 2 (the two-edged object, with its
own reviewed ranges); F = the full-body capture with frozen truth.

**To merge or fix first:**

- Merge the marker branch `markers/bokken-review`. It contains `markers/grouping-static-filter`
  (residual-checked camera grouping, mask-aware detection background, collarbone reference places)
  and `markers/review-shortcuts` (likely slots), and adds proposals and likely slots for objects.
- The mask-aware background loses dots in front of bright background (3.7). It is opt-in on the
  command line and may be merged as it is, but stays off and out of the GUI until card 9.
- Mask-gated tracking and the mask history rule on wand timing must be known to work before card 8's
  test means anything.

Cards 1-5 reduce hand review. They are built on the review widgets that later move into the main
view, with the standalone tool as their host until card 12.

| # | card | content | test on a real capture |
|---|---|---|---|
| 1 | Confidence and assignment | 2.4: sure limit, switch test, check reasons, assignment by tracklet-time | P and O: against the stored decisions, the wrong share of `high` and the share of all wrong ones outside `high` are no worse than in 2.4; no `high` over the limit; O: the tracklet that changes dots is flagged over the frames of the other dot |
| 2 | Split, stepping, assign keys | `split` and `method` on decisions (migration), S, N, M, C, A, 1-8, P, capped history in the likely list | O: split the tracklet that changes dots and assign both parts; the exported rules and a tracking run follow them. P: N visits every undecided proposed tracklet of a camera once, slot row by slot row |
| 3 | Ranges and progress | `dot_review_ranges`, roles, ruler, progress table, no bulk accept in score ranges, `markers range/progress` | P: counts per range and camera equal the decisions in the database; ranges A and B entered as learn and score |
| 4 | Fit library and background refit | `posetrak.markers.fit` (3.4), worker, changed marks, flagged decisions | P: replaying the decision order of range A needs at most 52 corrections against 86 with fixed proposals; fitting one half of A and scoring the other reaches at least 93 % precision and 91 % recall; proposals inside range B do not change; the flags list the known slips |
| 5 | Unassigned tracklets | 3.3 groups, bulk marking | O: every unassigned tracklet is in one group; none of those decided by hand as a subject's marker falls in "far from everything"; the owner's time to finish a new range is recorded |
| 6 | Placement sets | migration for 2.1, composer (2.2), `markers import/export`, "Save placements" in the review | P: import the attachment set; the composed skeleton has the same markers as the script's; a 10 s track with each is identical |
| 7 | Truth and scores | 2.5, 2.6, `markers freeze/refit/score`, independence | P: freeze A and B; B scored with a set fitted on A is independent, with one fitted on A and B is not, with the reason; figures equal the evaluation module's. F: import the frozen JSON truth |
| 8 | Proposals and run record | 2.3, `tracking_run_persons` columns, `tracking_dot_rules`, `markers propose`, `track run` options | P: proposals from the imported set equal those from the same YAML; the rules rows equal the CSV |
| 9 | Detection settings and reasons | detector returns rejection reasons, minimum area per camera, veto only on unchanged bright background, `detect check` | P: reasons for labelled-but-missed sightings reproduce the causes of 3.7; with the new veto the head dots lost by the mask-aware background return and the recovered foot dots stay; without the mask-aware background and with default settings candidates change only as the veto rule explains |
| 10 | Carry decisions | 3.8, `markers carry` | P: carry the decisions to a run with a lower threshold; every decision is in exactly one result; 50 carried and all joined ones checked on pictures; carrying to an identical rerun loses none |
| 11 | Calibrate command | `markers calibrate`, unplaced clusters, `sets/show/edit/use` | P: reproduces the library calibration's slots and offsets with the same inputs |
| 12 | Dot view in the main app | 3.2, 3.3: grid, rings, timeline, subject selector, why, mask filter, empty outlines; remove `dot_review` | P and O: decisions made in the old tool show unchanged; all cameras, switching, scrubbing and zoom work as listed; a missed dot is found through its outline |
| 13 | Detection dialog | 3.7 in the GUI, check and "why" on click, carry offered after a run | P: GUI run rows byte-identical to the command's |
| 14 | Tracker outcomes | `tracking_dot_outcomes` (C++), tracker source and run "why" | P: assigned outcomes match the used dots of `tracking_obs_results`; run time within 5 % |
| 15 | Placements, refit and scores screens | 3.5, 3.6 | P: the cycle of card 7 done by clicking gives the same set and score |
| 16 | Tracking from the GUI | 3.9, `run-persons` inputs, objects' default skeleton | P and O: a GUI run and a command line run with the same inputs are identical |
| 17 | Several subjects in proposals and review | joint proposal pass, subject selector, truth and scores across subjects | O with the person: a joint pass over a range; each tracklet has at most one slot; reviewed and scored per subject. Needs a pose run of the person and a two-label mask of that trial |
| 18 | Several subjects in the tracker | decision file and mask per subject (C++) | O with the person, mask covering both: single-subject runs identical to before; a joint run follows the rules of both |
| 19 | Mask from the tracked pose, calibrate dialog | `seg from-pose`, 3.6 dialog | P: a mask run over a trial, inspected on sampled frames; dialog and command give the same set |
| 20 | Quality and clean-up | backface culling for person dot slots, detection memory limit, prototype ports worth keeping, delete replaced tools, user guide | P and F: scores before and after culling |

Migration numbers are taken at merge time.

## 6. Open questions

1. **Are proposals visible while a score range is reviewed?** Recommended: yes, the pinned set, with
   the score saying so. Hiding them removes the anchoring and multiplies the work of that range.
2. **Tracklets far from every slot: marked in bulk, or left undecided?** Recommended: left undecided
   unless the user asks for the bulk mark; scores list bulk decisions apart. Only a study of false
   detections needs them decided one by one.
3. **Does accepting a placement lock it?** Recommended: no. Only hand-edited and hand-added rows
   lock by themselves; locking on accept would freeze early, weak fits.
