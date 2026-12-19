# Subject dimensions file (`posetrak.subject-dimensions/1`)

A JSON file describing a calibrated person, for tools that build or fit a character. It is written from
an accepted body calibration by `posetrak subject export-dimensions <calibration id | person name> -o
FILE` and by "Export dimensions..." on the Body step of the subject calibration window. Readers ignore
unknown keys. A change that breaks readers changes the number after the slash in `schema`.

All lengths and positions are in metres.

| Field | Meaning |
|---|---|
| `schema` | `posetrak.subject-dimensions/1` |
| `posetrak_version` | version of the Posetrak package that wrote the file |
| `created` | UTC time the file was written, ISO 8601 |
| `units` | `m` |
| `subject.label` | the person's name in the session; the only personal data in the file |
| `subject.calibration_id` | the body calibration result (`subject_calibrations.id`) |
| `subject.source` | `keypoints`: measured from detected keypoints |
| `subject.trial_s` | start and end of the calibration trial, seconds of capture time |
| `skeleton.topology` | declared topology name of the skeleton, else the name of the base skeleton it was scaled from |
| `skeleton.topology_hash` | SHA-256 of joint names, parents, types and bone directions |
| `skeleton.rest_pose` | `T`: the joint positions are those of the T-pose (all joint angles zero) |
| `skeleton.up`, `skeleton.forward` | `+Y`, `+Z`: axes of the joint positions; the person's left is +X |
| `joints[]` | every joint of the calibrated skeleton |
| `joints[].name` | joint name |
| `joints[].parent` | parent joint name; `null` for the root |
| `joints[].position` | `[x, y, z]` in the rest pose, in the skeleton's own frame (the root at its offset) |
| `joints[].aliases.cc` | Character Creator bone name (`CC_Base_*`); `aliases` is empty for an unmapped joint |
| `dimensions[]` | one entry per dimension of the calibration |
| `dimensions[].name` | `femur`, `shin`, `upper_arm`, `forearm`, `shoulder_width`, `hip_width`, `torso` or `neck_head` |
| `dimensions[].side` | `L`, `R`, or `null` for a dimension without sides |
| `dimensions[].ends` | the two ends; each is a joint name, or a list of joint names meaning their midpoint |
| `dimensions[].value` | distance between the ends in the calibrated skeleton's rest pose |
| `dimensions[].uncertainty` | 95 % half-width of the measurement; `null` if unknown (not zero) |
| `dimensions[].left_right` | this side's length minus the other's; `null` without sides |
| `dimensions[].unstable` | the calibration flagged the measurement as unreliable |
| `dimensions[].measured` | `true`; dimensions that were not measured are not listed |
| `not_measured` | parts the calibration does not measure; their sizes in the skeleton are the base skeleton's |

The joints of unmeasured parts (head size, hands, feet, the split of the spine) carry the base skeleton's
values, so a reader should take sizes from `dimensions` and treat other joint distances as defaults. The
accuracy of the values against an independent reference is not known; the uncertainties describe
repeatability within the calibration trial.

A calibration that reuses a skeleton calibrated in another session has no measurement of its own and is
exported from that session.
