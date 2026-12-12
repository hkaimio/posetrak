# Fit a Character Creator 5 character to a subject

`posetrak_cc_fit.py` sets the body shaping sliders of a Character Creator 5 (CC5) character so that its
bones are as long as the subject's. A matched character can then take the subject's motion with little
retargeting error.

## Run it

1. Export the subject's dimensions from Posetrak (`posetrak.subject-dimensions/1`, a
   `*.subject-dimensions.json` file).
2. In CC5 open a project with one character in the scene, and save it.
3. **Script > Load Python**, pick `posetrak_cc_fit.py`, then pick the JSON file in the dialog.
4. A message box shows the result. The same text, preceded by a line for every slider read or write,
   is in `Documents/posetrak-cc5-tests/fit_<label>.txt`. CC5 has no console, so if the script stops,
   the last line of that file says where.

The script changes slider weights only. It does not save the character and does not move its feet to
the floor.

Settings at the top of the script:

| Setting | Meaning |
|---|---|
| `DIMENSIONS_FILE` | Path of the JSON file; empty asks with a file dialog |
| `MODE` | `"all"` fits lengths and widths; `"lengths"` leaves Shoulder Width A and Hip Width A alone |
| `MAX_WEIGHT` | Slider weights stay within plus and minus this; 2.0 shows as 200 in the Morphs panel |

## What it fits

| Dimension | Slider |
|---|---|
| thigh (`femur`) | Thigh Length |
| shin | Lower Leg Length |
| upper arm | Upper Arm Length |
| forearm | Forearm Length |
| shoulder width | Shoulder Width A |
| hip width | Hip Width A |
| torso | Chest Height and Hip Length A |
| neck and head | none of its own: partly through Chest Height |

Each target is the distance between two joint positions of the file, measured on the character between
the pivots of the same `CC_Base_*` skin bones. The script measures what every slider does on the open
character, including its side effects on other dimensions, and solves all sliders together, counting
each error against the dimension's uncertainty. Every dimension that some slider in use moves by more
than 0.5 mm per unit weight takes part; in `"lengths"` mode the two widths do not.

The report lists per dimension the target, the length before and after, the residual and the
uncertainty, all in cm. `posetrak` is Posetrak's own value of the dimension; for torso and neck it is
measured along the vertical and can differ from the target. It then lists the slider values as the Morphs
panel shows them (weight x 100), so they can also be typed in by hand.

## Limits

- **Base bodies:** the sliders and their effects were verified on HD Neutral M only. Another base body
  may lack a slider or react differently; check the residuals.
- **Symmetric only:** CC5's sliders change both sides alike, so left and right are averaged.
- **No neck slider:** neck and head length change only with Chest Height, which also sets the torso. The
  torso places the shoulders and so the hands, so neck and head count with three times their uncertainty
  and take only what Hip Length A can cheaply give back to the torso; a difference can remain. Head,
  hands, feet and girth are not touched.
- **Reach:** a dimension whose slider is `(at the limit)` may stay short of its target.
- **Skin bones, not motion bones:** the lengths are those of the skin skeleton. CC5's HumanIK motion
  bones (`RL_*`) keep the default lengths whatever the sliders say.

## Finishing by hand

A remaining difference can be taken out in **Modify > Proportion > Body**: select the bone, for example
`L_Upperarm`, and scale it along its length. Clothing follows the scaled bone. The value typed is a
scale, not a length: the new length over the current one.
