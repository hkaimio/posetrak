# Calibrating a subject

A person's skeleton has default bone lengths. **Subject calibration** measures the real ones from a short
**calibration trial** of the person, and, if they wear reflective dots, finds where each dot sits on the
body. Tracking then starts from a skeleton that fits the person. You do it once per person and session
(a skeleton calibrated in an earlier session can be reused).

The steps live in one window, **Subject calibration**, opened from the trial in the main viewer:

| Step | What it does | Needed for |
|---|---|---|
| 1 Check | Says whether the trial contains what the fits need | everyone |
| 2 Body | Measures bone lengths and the pose model's keypoint offsets, or reuses an earlier skeleton | everyone |
| 3 Dots | Dot detection on the trial, optional mask | dots only |
| 4 Markers | Fits the dot slots, lists the unsure ones, refits as you decide | dots only |
| 5 Use | Makes the result the person's skeleton in this session | dots only; without dots "Use" is asked at the end of step 2 |

## Recording the calibration trial

Record one continuous trial of 40-60 s with the person alone in view. Do the **required** parts in this
order:

| Part | Time | What to do |
|---|---|---|
| T-pose | 3 s | Stand with both arms out to the sides. Hold still |
| Slow full turn | 10 s | Turn slowly through a full circle, arms a little out, so every camera sees every side |
| Squats | 8 s | Three slow squats, both knees bent below 120°. Make the last one a **full, deep squat** (thighs level or lower) |
| Arm circles and elbow bends | 6 s | Circle both arms, bend both elbows |
| **Large arm raises** | 6 s | Raise both arms **forward** and then **to the side**, each time up **above the head** |
| Trunk bend and twist | 4 s | Bend forward and twist |

**During the arm raises keep your chest facing at least two cameras.** The shoulder centre is found from
how the upper arm swings around it, measured against a frame made of the chest and both clavicle dots, and
those three dots must be seen at the same moment. On one 60 s trial where the chest faced the cameras for
only about 3 s, one side had 54 of the 60 moments it needs, no shoulder centre was found, and the shoulder
width stayed at what step 2 measured from keypoints.

**Optional parts** add detail and are never required. The check lists the ones it finds.

| Part | Time | Improves |
|---|---|---|
| Roll down and up, vertebra by vertebra | 6 s | spine keypoints, pelvis tilt; with dots the spine segment lengths |
| Head and upper-body turns, left and right | 4 s | head, neck and shoulder keypoints |
| Kicks forward, back and to the side, each leg | 6 s | hip keypoints; with dots the hip centres and the pelvis width |
| Fists and spread fingers | 4 s | finger lengths, when hands are tracked |

**Cameras.** Every part should be seen by several cameras, and the whole body should be in view. A part seen
by one camera is of little use. Stand where all cameras see you, not at the edge of the room.

**Intrinsics.** Shoot each camera's intrinsics calibration in the same camera mode as the capture:
the same lens, stabilisation and resolution. A mismatch can give a focal length several percent off.
Step 1 then flags that camera as "check this camera's calibration" (see below).

## Marking the trial and opening the window

1. Run pose detection on the trial, as on any trial.
2. Mark it as a calibration trial: right-click the trial in the tree and tick **Subject calibration
   trial**, or choose the role **Subject calibration** when you make it with **New trial…**.
3. Right-click the trial and choose **Calibrate subject…** (the same entry is on a person's track).
   The window lists your session's calibration trials; choose the trial and the person at the top. One
   trial can serve several people: each person's steps are done and accepted separately.

The step list on the left shows each step's state ("missing: turn", "accepted", "16 unsure",
"out of date"). Any step can be redone; a redone step marks the later ones out of date.

## Step 1: Check

The check runs by itself in a few seconds. It lists each part of the trial with what was measured and
what is needed. A part in red is missing, with the reason in words, for example "no turn: the person faced
one way for 77 % of the trial". Optional parts show "found" or "not found". Below is a table of the
cameras: the share of frames where the whole person is detected, and the **Keypoint error**, the median
distance of the limb keypoints from where the triangulated points project. A camera whose error is over
twice the others' is shaded and named underneath, as here, where one camera reprojects at 88 px and the
rest at about 10 px: that camera's calibration is wrong (often a focal length from another camera mode, or
a camera that was moved). Fix the camera's calibration if you can. **Untick Use** on a camera to leave it out of the
calibration.

![Step 1: the check](images/calibration-step1-check.png)

A failing check does not stop you: **Go on with a warning** keeps going, and what a missing part would have
fitted keeps its default value. Record again if you can.

The check does not yet test the full squat's depth, the raises reaching above the head or the chest facing
the cameras; follow the protocol above regardless.

## Step 2: Body

**Measure** (about 10 s for a 40 s trial) takes the median bone lengths over the trial. The table shows each
dimension's length, its spread, how uncertain the median is, the difference between left and right, the
default and the change; a summary below it names the keypoints that move most with the view direction.
Click a row to see the dimension over time and click the chart to see the camera views at that time.
**Show camera views** shows the fitted skeleton over the cameras. A bone that slips off the body at some
poses is too long or short.

If the person already has a calibrated skeleton, from this or an earlier session, there is a button **Use
<skeleton> (session, calibrated date)** for each. It takes the skeleton as it is, with its keypoint
model, and shows its lengths against what this trial measures, so a changed person or a wrong choice
stands out. Use this on a short trial of a person you calibrated before.

![Step 2: the body](images/calibration-step2-body.png)

Neither result is saved until you press **Accept**. You are then asked "Use this skeleton for <person> in
this session?"; Yes (the default) makes it that person's skeleton for the session.

**A person without dots stops here.** Steps 1, 2 and the "Use this skeleton" question are all there is.

## Step 3: Dots

Needs an accepted body and a **calibration pose** (the skeleton fitted to the trial; **Show camera views**,
then **Make the calibration pose**). The page says whether a dot detection covers the whole trial and
whether there is a mask. **Detect dots…** opens the dot detection window on the trial. **Make a mask from the
calibration pose…** makes an optional mask; without one the dots near a slot are taken as the person's.
Then **Continue to Markers**.

## Step 4: Markers

**Fit markers** finds, for each dot slot of the skeleton, where it sits on its bone, refits using the
sure proposals, and scores the result by leaving parts of the trial out in turn. The first fit of a 60 s
trial takes about a minute. The page lists only the slots that are **unsure**, each with a reason; tick **All
slots** to see all of them. The sentence above the table gives the score: the distance in pixels from the
slot to its dots in the parts left out, and how often the nearest slot was the right one.

![Step 4: the markers](images/calibration-step4-markers.png)

What the reasons mean, and what to do:

| Reason | Meaning | What to do |
|---|---|---|
| two slots fit | The best slot and the next one were about equally good for its dots | Decide its tracklets in the dot view |
| one camera only | The slot is placed from one camera, so its depth is uncertain | Decide a dot of the slot in another camera that sees it, or leave it |
| disagrees with its neighbours | At least a tenth of its decided tracklets sit where the neighbouring slots say they should not | Look for a swapped label in the dot view |
| held-out error out of line | Its error in the parts left out is over twice the overall one, and over 10 px more | Look at its tracklets in the dot view for a wrong label |
| no dots found (shown as "(not placed)" in the dot view) | No dots were found for the slot | Assign the slot to its dot in the dot view, if the dot is visible; leave it if the dot is hidden |
| too few decisions to place it | You decided some tracklets but not enough to place it | Decide more of its tracklets, in more than one camera |

**Open in the dot view** opens the trial's dots with **Showing: Calibration**: each tracklet is labelled
with the slot the fit gives it, and your decisions are on top. Decide a tracklet as in
[Dot assignment](dot-assignment.md) (**Accept**, or pick another slot; **Not a marker**). The window notices
decisions within a few seconds and **refits in the background**, which takes a few seconds, and updates the
list and the score. Decisions to the unsure slots first: one decision often settles several slots.

When the score and the unsure list look right, press **Accept**; you are asked whether to use the skeleton
with its dot slots for the person.

## Step 5: Use

**Use it** makes the skeleton with its dot slots the person's skeleton in this session, if you answered No
above or want to change it back. **Run tracker** on any other trial of the session then offers it for that
person ahead of the default skeleton; you can still pick another one there.

## When it goes wrong

| What you see | What to do |
|---|---|
| Step 1 shows a part missing | Record again, mark another trial, or go on: the affected values keep their defaults |
| A camera in amber with a high keypoint error | Fix its calibration; untick **Use** to leave it out meanwhile |
| A camera sees the person in few frames | Untick **Use** for it, or go on |
| A dimension is flagged "unstable" (median uncertain by over 15 mm, or left and right differ over 3 %) | Accept it, or measure again with a better trial |
| Step 4 says "needs an accepted body" | Accept step 2 first |
| A slot is unsure with "one camera only" | See the table above; the slot keeps its catalogue place |
| Step 4 is "out of date (body changed)" | The body was measured again after the markers: fit them again |

## How long it takes

On a 60 s trial with six cameras: the check a few seconds, **Measure** about 10 s, the first **Fit markers**
about a minute, and a refit after each decision a few seconds. The window stays usable while the fit runs
in the background; the buttons are disabled until it ends.
