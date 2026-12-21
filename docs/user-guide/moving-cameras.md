# Moving cameras between computers

The registry (`~/.posetrak/registry.db`) holds your camera models, modes, cameras and lens
calibrations, and the marker geometry of your props. Each has an id, and everything recorded or tracked refers to a camera by that id.
If you capture on one computer and process on another, both should know a camera by the **same
id**. Do not register the camera again on the second computer: that gives it a second id. Copy it.

## Copy cameras and calibrations

On the computer that has them:

```
posetrak registry export cameras.json
```

On the other computer:

```
posetrak registry import cameras.json --dry-run
posetrak registry import cameras.json
```

- Without options every camera, mode, lens calibration and prop (marker body) is written. `--model ID`,
  `--mode ID`, `--camera ID`, `--lens ID` and `--marker-body ID` pick what to write, with what it depends on. For one calibration:
  `posetrak registry export lens.json --lens ID` (`posetrak calib list` shows the ids).
- Import adds what the registry lacks and never changes a row it has.
- Camera passwords and network logins are not in the file; set those up on each computer.
- Prefer this over a camera TOML file for your own calibrations. A TOML file gives the
  calibration a new id and leaves out the calibration error and the matrix of the raw image.

A capture folder brings its cameras too: `posetrak capture import FOLDER --to-registry` adds the
cameras in its `capture.json` to the registry with their ids.

## "Probably the same as"

Posetrak warns when a camera, model or mode that you add or import looks like one the registry
has under another id: the same serial number, the same manufacturer and model name, or the same
resolution and frame rate of the same model. If they are the same, use the existing one, or merge
the two as below. If they are different, for example two lenses of a phone, give the modes
different names and ignore the warning.

## Merge cameras registered on both computers

Decide which computer's ids to keep, normally the one that records. Take an export from it, or
the `capture.json` of a capture it recorded, to the other computer:

```
posetrak registry merge --from cameras.json
```

This only prints. It shows the matches it proposes, every change, and the full command that
applies them. **Check each camera match**: a camera without a serial number is matched by its label
only, so make sure that the label means the same physical camera on both computers. Then:

1. Close Posetrak and copy `registry.db` somewhere safe. The merge cannot be undone.
2. Run the printed command. It names each match (`--camera OLD=KEEP`) and ends in `--apply`.
   Replace a wrong match with `--separate OLD_ID`. Either everything is written or nothing.

To merge two rows that are both in the registry, name them: `posetrak registry merge --camera
OLD=KEEP`, and likewise `--model`, `--mode` and `--lens`.

What happens to the replaced rows:

- They disappear from the camera lists. Their modes, calibrations, readout time and control
  settings go to the kept rows, unless the kept row has its own.
- Their ids still work wherever you give an id. `posetrak registry superseded` lists them.
- **Sessions are not changed.** An older session shows its camera under the old id, marked
  "[replaced id]" where you choose a camera, and stays valid.
- Copies of one lens calibration become one. The most complete copy is kept; to keep the other,
  swap the two ids of `--lens`. Different calibrations of a mode are all kept, and the default
  calibration of the kept mode stays if it has one.
