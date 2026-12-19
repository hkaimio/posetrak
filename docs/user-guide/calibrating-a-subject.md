# Calibrating a subject

Tracking starts from a skeleton with default bone lengths. **Subject calibration** replaces them with the
person's own dimensions, measured from a short **calibration trial**. If the person wears reflective
marker dots, the calibration also finds where each dot sits on the body.

The body dimensions are normally calibrated once per person; a skeleton calibrated in an earlier session
can be reused. The marker dots must be calibrated again in every session, because they are seldom placed
in exactly the same positions.

## Recording the calibration trial

Record one continuous trial of 40-60 s with only the person to be calibrated in view. Perform the
required movements in this order:

| Movement | Time | Instructions |
|---|---|---|
| T-pose | 3 s | Stand with both arms stretched out to the sides and hold still |
| Slow full turn | 10 s | Turn slowly through a full circle with the arms slightly away from the body, so that every camera sees the person from every side |
| Squats | 8 s | Three slow squats with both knees bent below 120°. Make the last one a **full, deep squat** (thighs level or lower) |
| Arm circles and elbow bends | 6 s | Circle both arms and bend both elbows |
| **Large arm raises** | 6 s | Raise both arms **forward** and then **to the side**, each time **above the head** |
| Trunk bend and twist | 4 s | Bend forward and twist the trunk |

The times are approximate.

**Face at least two cameras during the arm raises.** The shoulder joint centres are found from how the
upper arms rotate relative to the chest, which requires the chest and the arms to be seen at the same
time. With marker dots this means the chest and both clavicle dots must be visible to at least two
cameras while the arms move.

The following movements are optional. They improve the calibration of the listed body parts but are not
required. The check lists the ones it finds in the trial.

| Movement | Time | Improves |
|---|---|---|
| Roll down and up, vertebra by vertebra | 6 s | Spine keypoints and pelvis tilt; with marker dots, the spine segment lengths |
| Head and upper-body turns, left and right | 4 s | Head, neck and shoulder keypoints |
| Kicks forward, back and to the side, each leg | 6 s | Hip keypoints; with marker dots, the hip joint centres and the pelvis width |
| Fists and spread fingers | 4 s | Finger lengths, when hands are tracked |

**Camera placement.** Each movement should be seen by several cameras, with the whole body in view. A
movement seen by only one camera adds little. Perform the trial where all cameras can see the person,
not at the edge of the capture area.

**Camera intrinsics.** Calibrate each camera's intrinsics in the same camera mode as the capture: the same
lens setting, stabilisation and resolution. A different mode can give a focal length several percent off,
and step 1 then reports the camera as "check this camera's calibration".

## Opening the Subject calibration window

Calibration is done in the **Subject calibration** window.

1. Run pose detection on the trial, as for any trial.
2. Mark the trial as a calibration trial: right-click it in the session tree and select **Subject
   calibration trial**, or select the role **Subject calibration** when you create the trial with **New
   trial…**.
3. Open the window in one of these ways:
   - Right-click the calibration trial and select **Calibrate subject…**.
   - Right-click a person's track and select **Calibrate subject…**.

At the top of the window, select the calibration trial and the person. One trial can be used to calibrate
several people; each person's calibration is done and accepted separately.

## The calibration steps

| Step | Purpose | When |
|---|---|---|
| 1 Check | Check that the trial contains the movements the calibration needs | Always |
| 2 Body | Measure the body dimensions, or reuse an earlier skeleton | Always |
| 3 Dots | Detect the marker dots in the trial, optionally with a mask | Only with reflective marker dots |
| 4 Markers | Fit the marker positions and resolve the uncertain ones | Only with reflective marker dots |
| 5 Use | Make the result the person's skeleton in this session | Only with reflective marker dots; without dots this is asked at the end of step 2 |

The step list on the left shows the state of each step, for example "missing: turn", "accepted",
"16 unsure" or "out of date". Any step can be repeated; repeating a step marks the later steps out of
date.

## Step 1: Check

The check runs automatically and takes a few seconds. It lists each movement of the protocol with the
measured value and the requirement. If a required movement is not found, it is shown in red with the
reason, for example "no turn: the person faced one way for 77 % of the trial". Optional movements are
shown as found or not found.

The camera table below shows, for each camera, the share of frames in which the whole person is detected,
and the **keypoint error**: the median distance between the detected limb keypoints and the projections of
the triangulated points. A camera whose error is more than twice that of the others is highlighted and
named below the table. In the example below one camera has an error of 88 px against about 10 px for the
others, which means its calibration is wrong, typically because of a focal length from a different camera
mode or because the camera was moved after calibration. Correct the camera calibration if possible, or
clear **Use** to leave the camera out of the subject calibration.

![Step 1: the check](images/calibration-step1-check.png)

A failed check does not prevent you from continuing. Select **Go on with a warning** to continue; values
that depend on a missing movement keep their defaults. Recording the trial again gives a better result.

The check does not yet test the depth of the squat, whether the arms are raised above the head, or whether
the chest faces the cameras during the raises. Follow the protocol for these regardless.

## Step 2: Measure body dimensions

**Measure** takes about 10 s for a 40 s trial and computes the median of each body dimension over the
trial. The table shows for each dimension the length, its spread, how certain the median is, the
difference between left and right, the default value and the change from it. A summary below the table
names the keypoints whose position depends most on the viewing direction.

Select a row to show the dimension over time, and click the chart to show the camera views at that time.
**Show camera views** draws the fitted skeleton over the camera images. If the skeleton's joints do not
stay on the person's joints in some poses, the bone between them is too long or too short.

If the person already has a calibrated skeleton from this or an earlier session, a button **Use
<skeleton> (session, calibration date)** is shown for each. It takes that skeleton as it is, with its
keypoint model, and compares its dimensions with those measured from this trial, so that a change in the
person or a wrong choice is visible. Use this for a person who has been calibrated before; a short trial
is then enough.

![Step 2: the body](images/calibration-step2-body.png)

The result is not saved until you select **Accept**. You are then asked "Use this skeleton for <person> in
this session?". **Yes** (the default) makes it the person's skeleton for the session.

**Without marker dots the calibration ends here.**

## Step 3: Dots

This step requires an accepted body calibration and a **calibration pose**, which is the calibrated
skeleton fitted to every frame of the trial. To create it, select **Show camera views** and then **Make the
calibration pose**.

The page shows whether a dot detection covers the whole trial and whether a mask exists.

- **Detect dots…** opens the dot detection window for the trial.
- **Make a mask from the calibration pose…** creates a mask of the person. The mask is optional; without
  it, the dots near a marker position are assumed to belong to the person.

Then select **Continue to Markers**.

## Step 4: Markers

**Fit markers** finds the position of each marker slot of the skeleton on its bone, refits the positions
from the confident proposals, and scores the result by cross-validation: parts of the trial are left out in
turn and predicted from the rest. The first fit of a 60 s trial takes about a minute.

The table lists only the **unsure** slots, each with a reason; select **All slots** to see all of them. The
line above the table gives the score: the distance in pixels between each slot and its dots in the
left-out parts, and how often the nearest slot was the correct one.

![Step 4: the markers](images/calibration-step4-markers.png)

| Reason | Meaning | Action |
|---|---|---|
| two slots fit | The best slot and the second best fit its dots about equally well | Decide its tracklets in the dot view |
| one camera only | The slot is placed from one camera only, so its depth is uncertain | Decide a dot of the slot in another camera that sees it, or leave it |
| disagrees with its neighbours | At least a tenth of its decided tracklets lie where the neighbouring slots do not allow | Look for a swapped label in the dot view |
| held-out error out of line | Its error in the left-out parts is more than twice the overall error and over 10 px higher | Check its tracklets in the dot view for a wrong label |
| no dots found (shown as "(not placed)" in the dot view) | No dots were found for the slot | Assign the slot to its dot in the dot view if the dot is visible; otherwise leave it |
| too few decisions to place it | Some of its tracklets are decided, but not enough to place it | Decide more of its tracklets, in more than one camera |

**Open in the dot view** opens the trial's dots with **Showing: Calibration**. Each tracklet is labelled
with the slot the fit assigns to it, and your own decisions take precedence. Decide tracklets as described
in [Dot assignment](dot-assignment.md): **Accept**, select another slot, or **Not a marker**. The window
detects new decisions within a few seconds, **refits in the background** in a few seconds, and updates the
table and the score. Start with the unsure slots; one decision often resolves several of them.

When the score and the list of unsure slots are acceptable, select **Accept**. You are asked whether to use
the skeleton with its marker positions for the person.

## Step 5: Use

**Use it** makes the skeleton with its marker positions the person's skeleton in this session. It is needed
only if you answered **No** in step 4 or want to switch back to this result. **Run tracker** on any other
trial of the session then offers this skeleton for the person before the default one; you can still select
another skeleton there.

## Tracking with marker dots

**Run tracker** tracks a person with the dots when the person's skeleton has marker positions. The
**Placements** column of the people table shows the placement set of the calibration in use. Selecting
another set also selects its skeleton; selecting another skeleton clears the set. With **(none)** and a
skeleton without marker positions, the person is tracked from the keypoints alone, and the **Markers**
group is not shown.

The **Markers** group applies to every subject in the run that has marker positions:

| Setting | Default | Effect |
|---|---|---|
| Dot detection run | The run whose dots the person's observations hold | The run that the decisions and proposals refer to |
| Follow my review decisions | On when the trial has decisions | The tracker follows the decisions made in the [dot view](dot-assignment.md): assigned, refused and foreign tracklets, each subject its own |
| Proposals | No | **As the review shows them**, or one proposal set. A sure proposal is followed like a decision, any other makes its slot cheaper; a decision overrides a proposal |
| Mask, revision | The newest segmentation covering the trial, its newest saved revision | Each subject's dots are held against its own mask |
| Mask labels | The label from the subject registry | **none** holds a subject against no mask |
| Use a dot only if its tracklet lies on the subject's mask | The setting of the tracker configuration | Optional settings: the share of recent steps, the number of steps, the tracklet share (for a thin object, about 0.33) |

Type a **Time range** under **Run** to track part of the trial.

If the followed decisions reach into a score range or a frozen truth set within the tracked range, the
group shows how many do. A score of the run on that range is then not independent; see
[Why there are learn ranges and score ranges](dot-assignment.md#why-there-are-learn-ranges-and-score-ranges).

The capture's objects that have observations in the trial are listed below the persons, cleared. Select an
object to track it together with the persons. The dots are then assigned jointly, so each dot is used by
one subject at most. An object whose only markers are dots needs a starting position, which only the
command line accepts (`track run-persons --object NAME@X,Y,Z`).

The same run from the command line: `posetrak track run` for one subject, `posetrak track run-persons` for
several. The options are `--placement-set`, `--dot-detection-run`, `--dot-edits-trial`, `--dot-proposals` or
`--proposal-set`, `--seg-run`, `--seg-revision`, `--seg-label`, and `--strict-mask` or `--no-strict-mask`
with `--mask-min-fraction`, `--mask-window` and `--mask-tracklet-share`. With the same settings and the
same base configuration, the two give the same run.

## Troubleshooting

| Problem | Action |
|---|---|
| Step 1 reports a missing movement | Record the trial again, use another trial, or continue; the affected values keep their defaults |
| A camera is highlighted with a high keypoint error | Correct its calibration; meanwhile clear **Use** to leave it out |
| A camera detects the person in few frames | Clear **Use** for it, or continue |
| A dimension is marked "unstable" (median uncertain by more than 15 mm, or left and right differ by more than 3 %) | Accept it, or measure again with a better trial |
| Step 4 reports "needs an accepted body" | Accept step 2 first |
| A slot is unsure with "one camera only" | See the table in step 4; the slot keeps its catalogue position |
| Step 4 is "out of date (body changed)" | The body was measured again after the markers were fitted; fit the markers again |

## Durations

On a 60 s trial with six cameras: the check takes a few seconds, **Measure** about 10 s, the first **Fit
markers** about a minute, and a refit after a decision a few seconds. The window remains usable while a fit
runs in the background, but its buttons are disabled until the fit ends.
