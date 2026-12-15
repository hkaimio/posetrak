<!--
SPDX-FileCopyrightText: 2026 Harri Kaimio

SPDX-License-Identifier: Apache-2.0
-->

# Keypoint measurement model learned from marker runs

How the tracker weighs a detected keypoint, and how that weight and the keypoints' places on the skeleton are
learned from a trial in which the subject also wears reflective dots.

## 1. The problem

The default noise of a keypoint observation is

    sigma = (pose_noise_std * crop_scale + calib_noise_std) / max(confidence, 0.1)   [px]

the same for every keypoint, inversely proportional to the detector's confidence, unbiased and white. Measured
against poses that the dots alone determine (SOMA-77 body model, six cameras, about 4 minutes of motion):

- **Confidence predicts outliers far more steeply than 1/conf.** Body keypoints at confidence >= 4.5 (87 % of
  detections) have 0.1 % outliers (> 15 cm); at 2-3 25-31 %; below 1 86-96 %. 1/conf makes the noise only 2-3
  times larger over that range, so low-confidence detections still pull the pose.
- **Keypoints differ.** At the same confidence the spread differs by a factor of about 0.55 (feet) to 1.35
  (shoulder, chest).
- **The error is mostly bias.** Trunk keypoints sit 4-5 cm behind the modelled ones, hips 2-3 cm low and back,
  clavicles 2 cm toward the midline, hand-crop finger bases 2 cm out along the hand; about 90 % of the error
  variance is slower than 4 Hz.
- **The crop-scale term has the right shape.** The error is constant in centimetres, so in pixels it grows with
  the crop; a constant part remains at small crops.
- **hand21 confidence carries little information**: error 4.5 cm at confidence 0.2-0.8 against 3.3 cm at >= 1.7.

## 2. The table (tracker config `keypoint_noise_model`)

A JSON object in `tracker_configs.keypoint_noise_model` (TOML: `[tracking] keypoint_noise_model = '<json>'`),
read into `KeypointNoiseModel` (`cpp/include/posetrak/core/keypoint_noise.hpp`):

```json
{"classes": {"soma77": {"confidence_edges": [2.9, 3.6, 4.3],
                        "sigma_scale_px": [null, 3.1, 2.4, 1.6],
                        "sigma_const_px": [0, 4.0, 3.0, 2.5],
                        "min_confidence": 2.9}},
 "keypoints": {"soma77:Chest": {"class": "soma77", "factor": 1.3}},
 "fitted_from": {"reference_run": "...", "trial": {"id": "...", "name": "calib"}, "time_range_s": [...]}}
```

    sigma = factor * (sigma_scale_px[bin] * crop_scale + sigma_const_px[bin])   [px]

- **Classes** group keypoints that share one confidence scale: the body model's body keypoints, its hand
  keypoints, the hand crop's keypoints. Each has its own confidence bins, so a scale that runs to 5 (SOMA-77) and
  one that runs to 2 (hand21) each get bins where their outliers are.
- **Both a per-scale and a constant part per bin**, like the default formula's `pose_noise_std` and
  `calib_noise_std`. Fitted to the data the constant part is not negligible at small crops (section 4).
- **A per-keypoint factor**, measured in units of its class's sigma.
- **Minimum confidence per class.** A bin whose `sigma_scale_px` is null (mostly outliers) is not used either.
- **Keypoints are named by model-qualified landmark** (`Marker::landmark`), so one table serves every skeleton
  and subject tracked with that detector. A keypoint the table does not name keeps the default formula, and so
  does a keypoint edited by hand (its `edited_kp_noise_std` wins). Without a table every observation is read as
  before; a regression test checks that a table naming no marker gives identical observations.
- **Pair differences** (`use_relative_observations`) of a table keypoint take the pose part of the larger of
  their two points' noise, sqrt(2) times: `sqrt(2) * max(sigma_child, sigma_parent) * pose / (pose + calib)` with
  `pose = pose_noise_std * crop_scale`. With the default formula for both points this is exactly the default pair
  noise `pose_noise_std * sqrt(2) * crop_scale / min(conf)`.
- `fitted_from` records the reference run, sequence, trial and time range the table was fitted on; the tracker
  does not read it, `posetrak config show` prints it.

The table is applied where the session reader builds the observation: the noise goes into
`Observation::noise_std_override` (scaled by the confidence, as every override is), so the outlier gate,
the forced-inlier noise search and velocity mode treat it like any other observation's noise.

### Where it lives, and the skeleton's `confidence_threshold`

The noise and the floor describe the detector's confidence scale and its keypoints, not a subject's body: they
belong beside the other measurement settings in the tracker config. A skeleton is per subject and is rewritten
by every calibration; keeping the detector model there would copy it into every subject and lose it on each
recalibration. The skeleton markers' `confidence_threshold` stays what it already is, an input of body
calibration (which keypoints it triangulates); the tracker does not read it.

## 3. Fitting: `posetrak subject fit-keypoints`

Input: a **reference** run, which uses the dots but no keypoint (a tracker config whose
`confidence_threshold_marker_names` lists every keypoint marker with `confidence_threshold_override` 99). Its
first seconds are left out: without keypoints the run starts from the rest pose. Code:
`python/posetrak/subject/keypoint_errors.py`.

1. **Which keypoints.** Those whose position the dots fix: on a joint of the skeleton's main group, or at the
   origin of a joint attached to one (a finger's first joint). A reference without hand keypoints leaves finger
   joints in their rest pose (the run stores only the main group's state), so keypoints further out cannot be
   judged and keep the default noise.
2. **Bias.** Each keypoint is triangulated at the reference steps from detections of the confidence bins with at
   most 5 % outliers (at least three cameras, the worst dropped above 25 px). The median of its offset from the
   skeleton's marker, in the parent joint frame (offsets under 10 cm), is the bias. `--base` skeletons get a copy
   with their keypoint markers moved by it.
3. **Noise table**, from the image errors against the bias-corrected keypoints. Bin edges at the 0.5, 1, 2, 4,
   8, 15, 30 and 60 % quantiles of the class's confidences (fine where the outliers are). Per bin: outlier
   share; spread of the inliers in five crop-scale groups; `sigma_scale_px`, `sigma_const_px` by non-negative
   least squares. Bins with more than 30 % outliers are dropped, and with them every bin below; the lowest kept
   edge is the class's minimum confidence. Per keypoint (at least 200 inliers): the robust spread of its errors
   in units of the class's sigma.
4. With `--config`, a derived tracker config carries the table and `fitted_from`.

## 4. Measured effect

One capture, six cameras, SOMA-77 body model with hand crops (hand21). Two trials: a calibration routine
(178 s) and martial-arts moves (70 s). Each trial's table and biases were fitted on the other trial and the
tracker run keypoints only; the joint centres (trunk, arms, wrists, legs; 22 joints) are compared with the
keypoint-free dot-driven run of the same trial. RTS-smoothed states.

| keypoints only | moves, two 12 s windows p50 / p90 cm | moves whole | calibration whole |
|---|---|---|---|
| default formula, skeleton as calibrated | 2.2 / 4.2, 2.2 / 4.2 | 2.4 / 4.7 | 2.0 / 4.0 |
| bias-corrected skeleton | 1.9 / 4.0, 2.1 / 4.3 | 2.1 / 4.3 | 1.9 / 4.0 |
| bias-corrected skeleton and table | **1.7 / 3.5, 1.9 / 3.8** | **1.9 / 4.0** | **1.8 / 3.8** |

- **The biases transfer between trials**: fitted on either trial, the large ones agree within 3-4 mm (chest and
  upper spine 34-41 mm forward-back); the smaller ones (hips, hand-crop finger bases about 20 mm out along the
  hand) within about 1 cm. They help the trunk most (2.3 to 1.9 cm median on the moves).
- **The table helps the wrists most** (2.8 to 1.8 cm median, 5.4 to 3.9 cm p90 on the moves; 2.7 to 2.1 cm on
  the calibration routine): it drops the low-confidence bins of the body model's hand keypoints, which are
  30-70 % outliers, about 4 % of all keypoint detections.
- **The fitted spread is about a third of the default formula's** for confident body keypoints
  (about 1 px per unit crop scale plus 1-3 px, against (13 * crop_scale + 25) / 4.8). The filter then follows the
  keypoints more closely: joint jitter rises from 2.1 to 2.3-2.6 mm. The error is mostly slow (section 1), so this
  spread understates how little 120 correlated detections a second add; a correlated-noise model is the
  remedy (section 5), not a larger white sigma.
- **With dots and keypoints** (moves) the table and biases take the joint centres from 1.7 / 3.9 to 1.7 / 3.6 cm,
  the trunk from 2.0 to 1.7 cm median.
- **hand21**: the body wrist's confidence in the same camera frame predicts hand-crop outliers far better than
  the crop's own confidence (dropping the 20 % of detections with the lowest wrist confidence removes 79-86 % of
  the outliers; by the crop's own confidence 32-45 %). That gate already exists as the tracker config's
  `hand_wrist_min_confidence`; it is not part of the table. hand21 keypoints drive only the hand groups, so the
  gate leaves the joint centres above unchanged; its effect on the fingers cannot be measured without dots on
  the fingers.

## 5. Not covered

- **Correlated (slow) error.** Each detection's spread is modelled, not the fact that 120 detections a second
  carry only a few independent samples. Inflating the table or a bias state per keypoint region is the next step.
- **hand21 bins by the wrist's confidence.** The table bins hand21 by its own confidence; the wrist's confidence
  is used only as the gate `hand_wrist_min_confidence` (section 4). Binning by it needs the merged body row at
  the place where the table is applied; worth it once finger errors can be measured.
- **Per-step keypoint candidates.** Candidates read for each step (`SessionReader::read_keypoint_candidates`)
  build their noise elsewhere and do not use the table. The windowed keypoint choice reads its chosen
  detections through the same observation reader, so the table applies there.
