# Physics-based process model — feasibility

## Where the current model stands

The process model is constant velocity per degree of freedom. The state holds the root pose, the
joint angles and their velocities. Each predict step advances the pose with its velocity, damps
the velocities with a half-life, and adds a diagonal covariance `Q * dt`: `process_noise_std²`
for positions and angles, `process_noise_vel_std²` for velocities. Optional mechanisms scale that
noise with velocity, with the recent fit quality (NIS feedback) and with the distance to a joint
limit (see [adaptive-process-noise](../adaptive-process-noise/status.md)).

The model knows nothing about the body. A finger and the trunk get the same uncertainty, nothing
couples the joints, and nothing says that a foot cannot sink into the floor or that a hand holds a
sword. The cost is visible as soon as the detections are unreliable: with a position noise of 0.3
(about 27 mm for the root and 1.6° per joint per 120 Hz step) every step is close to a fresh fit
to that step's detections, and jumps of the hand pass go straight into the motion. A hand's second
difference was about 30 mm/step² against about 6 with a noise of 0.03; the hips went from 7 to 3.
One global value is a compromise between calm and fast motion, and a physical model is the principled
way to make it depend on what a body part can actually do.

## Stages

1. **Acceleration-level noise.** Express the uncertainty as an allowed acceleration (rad/s², m/s²)
   per joint, so it no longer depends on the frame rate and the units mean something. This needs
   no new state: the state already holds velocities, and a velocity that diffuses with a given
   intensity is the standard white-noise-acceleration model. Only the structure of `Q` changes,
   from independent diagonal terms to the coupled position-velocity block
   `q * [[dt³/3, dt²/2], [dt²/2, dt]]`. That model implies a much smaller position noise than the
   independent diagonal one now used. A constant-acceleration (Singer) model with acceleration as a
   state would add a third block to the state and is a later option, not part of this stage.
2. **Mass and inertia.** Anthropometric tables (segment mass fraction, centre of mass, radius of
   gyration) scaled by the subject's height and mass give each segment its inertia. Two levels:
   - *Per joint, from the distal chain.* The inertia a joint axis sees is that of everything beyond
     it, not of its own segment: the shoulder carries the arm, the hand and a held object (the
     object's mass is known). The composite inertia depends on the pose and follows from the
     kinematics (a composite-rigid-body computation, available in Pinocchio). With a strength bound
     it gives each joint axis a maximum angular acceleration and the noise follows: fingers and
     forearms may move quickly, the trunk may not. Evaluated once per step at the current estimate
     it is cheap.
   - *Whole body.* The centre of mass, the centroidal momentum and an inertia tensor per major
     sub-hierarchy (trunk, each limb with its load) make the prediction physically plausible as a
     whole: momentum is conserved in a flight phase, the centre of mass stays over the support
     while standing, and a rolling fall turns about a plausible centre. This is more accurate and
     needs the contact forces of stage 3 to mean anything. If it is carried through the sigma points
     instead of being evaluated at the mean, the cost is multiplied by their number (over a hundred
     for this state size).

   Absolute mass is not observable from video, so the tables are priors and only their ratios matter.
3. **Constraints as pseudo-measurements** (the mechanism the soft joint limits and the pose
   regularisation already use):
   - *Grip*: while a hand holds an object, the hand's pose relative to the object is constant (all
     six degrees of freedom for a firm grip, fewer for a loose one). The object is tracked, so the
     contact is known by design.
   - *Ground*: no penetration of the floor plane, and a contact point that does not move while it
     carries weight. The world frame and floor come from the calibration.
   - *Body to body*: shared contact points and non-penetration between two subjects (throws, locks,
     pins), and self-contact.
4. **Dynamics.** Newton–Euler dynamics in the predict step with contact forces, or muscle models.
   Not recommended: the parameters cannot be observed, and the gain over stages 1-3 is doubtful.

## The hard part: contacts change

The contact state is discrete and hidden. A constraint applied where there is no contact biases
the pose, and a missed one loses the benefit. In a rolling fall the pivot moves from the foot to the
hand, shoulder, back and hip; in a pair technique the contact can be between any parts of two
bodies and also moves the centre of rotation. Joints alone are not enough: contact needs a surface
model (capsules or hulls from the skeleton and the subject's shape) and evidence from segmentation
masks, proximity in several cameras and, where present, markers at the contact site.

Approaches, in order of cost:

- **Soft pseudo-measurements with activation weights** from kinematic evidence (proximity, low
  relative velocity, mask overlap), robustified with the gating and fading the tracker already has.
- **An offline contact-schedule pass**: infer the contact state of each candidate pair over time
  from the smoothed kinematics (a hidden Markov model or dynamic programming), then run the tracker
  again with that schedule. It fits the existing two-pass structure of filter plus smoother.
- **A switching (multiple-model) filter**, real time, which multiplies the cost of an
  already heavy filter.
- **Trajectory optimisation over the whole take** with contact complementarity: the most accurate
  and by far the heaviest.

## Feasibility and risks

- The UKF structure takes stages 1-3 without change: the first two alter `Q` (at the first level of stage 2), the third is more of
  the pseudo-measurements already in use. Stage 4 needs a dynamics library; Pinocchio is already
  used for kinematics and provides the algorithms.
- Cost: negligible for stage 1 and for stage 2 evaluated at the estimate, which adds no dimension to the
  state; whole-body dynamics through the sigma points is expensive. Small per constraint for stage 3. The tracker already runs at
  a few steps per second with six cameras, so the real-time variants are the risk.
- Model error: explosive techniques exceed any torque bound. Bounds must scale uncertainty, never
  clip, and every mass or strength figure is a prior.
- There is no force ground truth. Judge each change by self-consistency against the current model: jitter at
  an equal or better fit (second difference), lag on fast motion, residuals against detections that
  were held out of the run, foot sliding, penetration depth, grip slip, and stability across takes.
  A low-pass filter also removes jitter but cannot tell the stages apart: the comparison must include lag.

## Recommended order

1. Acceleration-level noise with per-joint scaling from the distal chain's inertia (stages 1 and 2, first level). Small and testable.
2. The grip constraint between a subject and a held object, in the joint tracking of subject and
   object.
3. Ground contact with the floor plane.
4. Body-to-body contacts with an offline contact-schedule pass.

Each step is gated on the metrics above against the current model, and stopped if it is not better.

## Open questions

- Where the subject shape comes from (segmentation masks and bone lengths to capsules).
- How good contact evidence is under the occlusion of a pair technique.
- Whether anthropometric tables with a height and mass are enough, or per-subject input is needed.
- Whether the target is real time or offline only.
