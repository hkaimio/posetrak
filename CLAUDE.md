# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Posetrak is an application suite for video based multi-camera motion capture. Its main applications include

* *posetrak* is the actual motion tacking application. It uses Unscented Kalman Filter based algorithm to predict skeleton pose and joint angles from body keypoints detected from videos. Command line applicatio written in C++, see docs/cpp-architecture-overview.md for overview of architecture

* Posetrak setup provides GUI for setting up and managing motion capture projects. Python, PySide 6. See docs/pipeline-ui-requirements.md and docs/pose-extraction-app-design.md

## Build System

This project uses **Meson** with wrap-based dependency management. All dependencies download automatically on first setup.

```bash
# Initial setup (downloads all dependencies via wraps)
meson setup builddir

# Build
meson compile -C builddir

# Reconfigure (e.g. after meson.build changes)
meson setup --wipe builddir
```

**Pinocchio** is installed system-wide at `/opt/openrobots/` and used header-only (no linking required). See `docs/pinocchio-header-only-analysis.md` for rationale.

## Running Tests

**Important**: If conda is active, use `run_tests.sh` to avoid `GLIBCXX` version conflicts:

```bash
# Preferred: avoids conda library conflicts
./run_tests.sh

# With arguments passed through to meson test
./run_tests.sh -v
./run_tests.sh --test-args="[skeleton]"   # Run tests matching a tag

# Direct (only if conda is not active)
meson test -C builddir
meson test -C builddir -v
meson test -C builddir --test-args="[skeleton]"
```

All tests are compiled into a single executable `builddir/cpp/tests/test_posetrak` using **Catch2**. To run a single test by name:

```bash
./run_tests.sh --test-args="test_name_here"
```

### Python tests

```bash
# The full suite, in parallel, with its time logged
uv run python scripts/run_python_tests.py --log /path/to/test-times.csv

# One directory or test, serially
uv run pytest python/tests/db
```

Use `scripts/run_python_tests.py` for every full run. It appends one record to
the log given by `--log` or `$POSETRAK_TEST_LOG` (time, commit, machine,
workers, passed/failed/skipped, wall seconds, slowest tests) and warns when the
run takes more than 20 % longer than the recent runs of the same machine, or a
test not slow in them takes more than 10 s. `--workers 0` runs serially;
arguments after `--` go to pytest and such a run is not logged. The default 8
workers need about 20 GiB of free memory; use fewer on a smaller machine. A log
belongs to a machine's local setup, outside the repository.

Tests run in several processes at once: a test must not depend on another test
having run, and must write only under its `tmp_path`.

## Test Coverage

```bash
./scripts/run_coverage.sh
# Report at: builddir/coverage_html/index.html
```

## Architecture Overview

PoseTrack is a C++20 motion capture tracker that estimates skeletal pose from multi-camera 2D marker observations using an **Unscented Kalman Filter (UKF) in joint space**.

### Data Flow

```
YAML skeleton + TOML cameras + OpenPose JSON observations
    → SkeletonLoader / CameraLoader / ObservationLoader
    → Triangulator (DLT multi-view) + InverseKinematics (damped least-squares)
    → Tracker::initialize()  [initial pose]
    → per-frame: Tracker::track_frame()
        → UKF::predict() [constant-velocity process model]
        → UKF::update() [project sigma points through FK → camera, Mahalanobis outlier rejection]
    → TrackingExporter → CSV files (state_vectors, joint_angles, root_pose, etc.)
```

### Core Abstractions

**`Skeleton`** (`cpp/include/posetrak/core/skeleton.hpp`) — kinematic tree of `Joint` objects (REVOLUTE, SPHERICAL, FIXED, PRISMATIC) with attached `Marker` points. Loaded from YAML via `SkeletonLoader`.

**`SkeletonLayout`** (`cpp/include/posetrak/core/skeleton_layout.hpp`) — immutable, precomputed DOF index table derived from a `Skeleton`. Shared via `shared_ptr<const SkeletonLayout>` between UKF, process model, and sigma point generator. **All DOF index arithmetic must go through this class.** Two factory functions: `from_full_skeleton()` and `from_groups()` (for child filters).

**`State`** (`cpp/include/posetrak/core/state.hpp`) — root pose (position + quaternion) + joint angles + velocities. Uses **error-state formulation**: orientation updates happen on the quaternion manifold via axis-angle perturbations.

**`UnscentedKalmanFilter`** (`cpp/include/posetrak/filters/ukf.hpp`) — error-state UKF. Sigma points are generated in tangent space, propagated through the constant-velocity process model, and measurement-updated via FK + camera projection. Uses **Joseph form** covariance update for numerical stability.

**`ForwardKinematics`** (`cpp/include/posetrak/kinematics/forward_kinematics.hpp`) — wraps Pinocchio. Converts `State` → Pinocchio config vector → computes joint transforms → extracts marker world positions. Critical: must call both `forwardKinematics()` and `updateFramePlacements()`. Pinocchio quaternion convention is `[x,y,z,w]` (not `[w,x,y,z]`).

**`Tracker`** (`cpp/include/posetrak/tracking/tracker.hpp`) — orchestrates initialization (triangulation → IK) and the per-frame predict/update cycle. Owns the UKF, FK, triangulator, IK solver, and Pinocchio model/data. Supports optional **RTS smoothing** (enable before tracking, call `smooth()` after).

### Key Design Decisions

- **Error-state UKF on manifold**: Sigma points live in tangent space (axis-angle for orientations), applied via retraction `State::apply_error_update()`.
- **UKF alpha must be ~0.5**: For a ~58-dimensional state, alpha=0.001 causes negative covariance weights. Alpha ≥ 0.5 is required for positive-definite weights.
- **SPHERICAL joints always occupy 3 state slots**, even if some DOFs are locked by equal limits. Active/locked distinction is handled at the layout level.
- **`SkeletonLayout` is the single source of truth** for all joint-to-state-vector index mapping. Do not recompute indices ad hoc.
- **Pinocchio header-only mode**: `PINOCCHIO_ENABLE_TEMPLATE_INSTANTIATION` is not defined, so no `libpinocchio_default.so` is linked.

### Config File Format

The CLI accepts a **TOML** config file. Example at `cpp/tests/regress.toml`. Key sections: `[data]`, `[tracking]`, `[tracking.initialization]`, `[tracking.ukf]`, `[output]`, `[processing]`, and optionally `[hierarchical]`.

Skeleton files use **YAML** format (see `docs/skeleton-format.md`). Camera calibration uses **Pose2Sim TOML** format.

### CLI

```bash
# Run tracker
builddir/cpp/cli/posetrak-tracker track config.toml

# Post-process bone-length calibration run
builddir/cpp/cli/posetrak-tracker scale config.toml

# Git commit and build time of a binary
builddir/cpp/cli/posetrak-tracker --version
```

The Python CLI, GUI and MCP server choose the tracker binary in this order: an explicit choice (`--binary`, the dialog's "Tracker binary" field), `$POSETRAK_TRACKER`, the repository's `optbuild/cpp/cli/posetrak-tracker`, the installed `~/.posetrak/posetrak-tracker`. The GUI's Run tracker offers `$POSETRAK_TRACKER` where set, else the binary built last among the one it last ran, the repository's, the installed one and those the session's runs name. A binary too old to read a sequence's dot or keypoint-candidate rows, or lacking an option the run passes, is refused before it starts. Each run's binary (version, build time, path) is in `tracking_runs.posetrak_version`. Session DB ids given to the tracker or the CLI resolve as: exact id, else exact name, else unique id prefix. A capture given to the CLI as a pure number of up to 7 digits is always the capture number, never an id prefix.

Performacne between debug & optimized builds is big; therefore before executing actual tracking tests with posetrak CLI create another meson build environmnet to `optbuild/` directory and use it. For unit testing and debugging it is ok to use the debug build in `builddir/`.

### Output Files

The tracker writes CSV files to `output_dir/`: `state_vectors.csv`, `joint_angles.csv`, `root_pose.csv`, `marker_projections.csv`, `observations.csv`, `tracking_stats.csv`, `predicted_observations.csv`, `tracking_results.csv`.

### MCP Diagnostic Server

`python/app/mcp/` contains a read-only MCP server for diagnosing tracking runs. It is intended to be used with Claude Code (or any MCP-compatible client) when investigating tracking anomalies — the tools give structured access to filter statistics, camera coverage, and observation data without requiring manual SQL queries.

**Running the server:**

```bash
# Install the mcp dependency group first (one-time)
uv sync --group mcp-server

# Start the server against a session database
uv run posetrak-mcp --db-path /path/to/session.db
```

**Wiring it into Claude Code** — add to `.mcp.json` in the project root:

```json
{
  "mcpServers": {
    "posetrak": {
      "command": "uv",
      "args": ["run", "posetrak-mcp", "--db-path", "/path/to/session.db"]
    }
  }
}
```

**Available tools and recommended workflow:**

1. `list_tracking_runs` — see all runs in the DB with time ranges
2. `get_run_info` — tracker config (flags large `measurement_noise_std`), camera list, marker list
3. `get_filter_stats(run_id, start_s, end_s)` — per-step NIS/DOF and covariance condition number; anomaly summary at top
4. `get_camera_coverage(run_id, start_s, end_s, markers)` — inlier/outlier/absent grid showing which cameras see which markers
5. `get_observation_gaps(run_id, start_s, end_s, markers)` — actual vs predicted pixel positions; gaps ≥ 30 px flagged
6. `get_camera_geometry(run_id)` — 3-D camera positions and pairwise parallax with GOOD/MODERATE/POOR depth quality labels
7. `get_edit_coverage(run_id)` — which HALPE keypoints are edited per camera; flags key body landmarks left unedited

**Key schema notes for server development:**

- `tracking_runs.active_camera_ids` — JSON array of camera **labels** (e.g. `"gopro-11_mini_01"`), not UUIDs. `get_run_cameras()` in `db.py` resolves these to `camera_instances.id` UUIDs so they match `extrinsic_entries` and `pose_observation_edits`.
- `tracking_obs_results.obs_blob` — `float32[n_cam, n_mrk, 8]`: fields are `[actual_x, actual_y, pred_x, pred_y, mahal_dist, used (1=inlier), is_outlier, mode]`. NaN actual_x means no observation for that camera/marker slot. `mode` (0=POSITION, 1=VELOCITY, 2=PAIR_DIFF, matching `MeasurementMode`) says what `actual_x/y` and `pred_x/y` actually are: only `mode==0` (POSITION) means they're absolute undistorted pixels — VELOCITY means a frame-to-frame pixel delta, PAIR_DIFF a child-minus-parent offset. Always check `mode` before treating `actual_x/y` as a position; see `docs/roadmap/features/observation-results-semantics.md` for the real bugs this ambiguity has caused twice.
- Always open session DBs read-only: `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`.

### Python Package

The `python/` directory contains the installable `posetrak` Python package:

- `python/posetrak/db/` — SQLite DB layer (install with `pip install -e .`)
- `python/app/analysis/` — Marimo analysis scripts (formerly `notebooks/`)
- `python/tools/` — standalone utility scripts. Marker-mocap scripts are grouped by role:
  `prototypes/` (exploratory; index says what absorbed each), `prototypes/superseded/`
  (deleted when the replacing workstream lands), `gt/` (ground-truth labeling and metric
  harness), `blender/` (Blender scene and 2D-track scripts). Scripts import each other as
  `tools.<module>` with `python/` on `sys.path`, so a moved script needs its imports and
  `sys.path` depth updated. Capture-specific results (calibrated attachment sets,
  dot-augmented skeletons) live beside the session DB, not in `catalog/`.
- `python/tests/` — pytest suite; run with `pytest python/tests/`
- `python/pipeline/` — capture pipeline tools (calibration, pose extraction)

### Python GUI applications — two separate entry points

There are **two distinct GUI applications** in `python/app/`. Do not confuse them:

**`python/app/pose/main.py`** — *Detection pipeline tool* (`PoseExtractionWindow`).
Used to run YOLO+RTMPose on captured video, assign tracks to persons, and finalise
pose observation sequences.  This window does **not** show tracking results and is
not the place to add editing or analysis UI.

**`python/app/ui/main_window.py`** — *Main posetrak viewer/editor* (`MainWindow`).
Shows a tree view of sessions, captures, persons, and tracking runs on the right.
Selecting a person opens `PersonPanel` (in `content_panels.py`), which contains
`PersonCropGridWidget` — the multi-camera crop grid with keypoint overlays,
time scrubber, and (as of the keypoint-editing feature) edit mode.  Any UI that
lets a user inspect or correct motion capture data belongs here.

When adding new UI features, always check which application context the feature
belongs to before creating new widgets.

Capture data (session databases, videos) lives outside the repo on a large data
drive; the exact path is machine-specific — check the current machine's local
setup notes rather than assuming a fixed path.

### Data model invariants

See `docs/data-model-and-storage.md` §3 ("Key Design Decisions Embedded in the
Model") for the full list. The one most likely to bite an assistant working on
the pose/detection pipeline:

- **Detection runs are append-only.** Every real entry point creates a brand-new
  `detection_runs` row per invocation. Never retroactively mutate an old run's
  `detection_keypoints`, and never call `finalise_to_db` a second time against a
  run whose sequences already have `tracking_runs` or `pose_observation_edits`
  (it now refuses with `RuntimeError` rather than corrupting data). To test a new
  pipeline stage against existing session data, create a fresh `detection_runs`
  row and copy the old run's rows onto it via `INSERT...SELECT` instead of
  mutating the original in place.

- **Segmentation masks are append-only by revision.** `seg_masks` rows belong to a revision
  (`seg_mask_revisions`; one open revision per segmentation run, written by the segmentation panel).
  Never `INSERT OR REPLACE` into a closed revision. Readers that show or count the masks as they are
  read the `seg_masks_latest` view; a job whose result must be reproducible (detection from masks, the
  tracker's mask gate) resolves `posetrak.db.seg_revisions.newest_closed_revision` once at its start,
  reads through `mask_at` / `masks_at` (C++: `SessionReader::load_seg_mask_blob` with a revision) and
  records the revision (`detection_runs.seg_revision`, `tracking_run_persons.seg_revision`).

**Objects and marker detection.** A tracked rigid prop is a `capture_objects` row
(`marker_body_definition_id` names its geometry), the counterpart of `capture_persons`.
`detection_runs.detector_type` is `'pose'` (default; every pre-existing row) or `'aruco'`
(marker runs; reflective-dot detection currently rides in an `'aruco'` run, with its
parameters under `dot_detection` in `config_json`). `detection_runs.capture_object_id` is
NULL for person runs. `tracking_run_persons.capture_object_id` is set when a subject of a
tracking run is an object; `person_id` is a subject index either way. Every new sequence
carries a `pose_sequence_keypoints` manifest per observation source (`obs_source`, `keypoint_idx`,
`name` = model-qualified landmark such as `soma77:LeftHand`, `source`; the pose models are in
`posetrak/detection/pose_models.py`); a source with no manifest rows (older sequences) keeps the
COCO-133 layout implied by `pose_model`. `SessionReader` binds a source by its own manifest only,
matching manifest `name` against `Marker::landmark`. Default skeletons are composed from layers
(`posetrak skeleton compose`, `python -m posetrak.skeleton.compose` regenerates them).
See `docs/data-model-and-storage.md` §3 and
`docs/roadmap/features/marker-based-mocap/productization-architecture-and-plan.md`.

### Database schema documentation

The SQL schema files (`python/posetrak/db/sql/session_schema.sql`,
`registry_schema.sql`) are the reference for what every column means, and the
schema is complex enough that it must be readable from there alone.

**Whenever you create or modify a table, document every column of that
table**, not just the ones you touched. Give each column a comment on its own
line (`-- ...`) or on the comment line directly above it saying what it holds:
the unit or coordinate frame, what `NULL` means, and which table and column an
id refers to. Legacy or unused columns say so and what replaced them. A table
comment above the `CREATE TABLE` explains what a row is and who writes it.

Enforcement is a ratchet: `python/tests/db/test_schema_documentation.py` lists
the fully documented tables (`DOCUMENTED_TABLES`) and fails if any of their
columns loses its comment. Add the table to that list in the same change that
documents it; never remove one. A migration file is a historical record and is
not edited to add comments; document the table in the schema file.

### Design principle: automation vs. prior human edits

When a new automated write-path can conflict with a prior human edit (e.g. an
auto-redetect feature overwriting a manual keypoint edit), and the "correct"
precedence seems to depend on timing/context that isn't cheaply available in the
data model (recency isn't tracked, or tracking it would require a schema/merge
rewrite touching every existing row) — don't reach for a global precedence
reorder or a timestamp-tracking schema change. Instead scope the resolution to
*the moment of the automated write* (clear only what that write's own premise
says is stale) plus an explicit user-facing mode toggle for whether the
automation should run at all. Confirm with the user which category of prior
edit the automation is allowed to override before assuming. See the "Auto-detect
vs keep existing state" toggle in
`docs/roadmap/features/hand-detection-refinement/hand-detection-refinement-design.md`
for a worked example of both the failed first approach and why it failed.

## Code Style

C++20, enforced via clang-format (pre-commit hook). All linear algebra uses Eigen. All string formatting uses `fmt`. Use `std::optional`, concepts, and ranges where natural.

Python docstrings are Google style (summary, `Args:`, `Returns:`, `Raises:` where they apply), required
for every new or changed function (not on click commands, whose docstring is the `--help` text, or tests).

### Comments and design documents

Source files and design documents must stay self-descriptive when read years
from now by someone who does not know, or care, how the feature was developed.
A comment explains the implementation and justifies a choice where the reason
is not obvious. It does not narrate how the code got that way.

- No dates, people's names, planning phase or step IDs, or references to a chat
  or review discussion ("found that…", "the first version did…", "used to…",
  "after a sweep against…") in application code or its tests. Development
  history belongs in commit messages and status documents.
- Do not point at `status.md` from source: many files share that name and they
  will eventually be archived. Put the information in a design document under
  `docs/roadmap/features/` or in the comment itself.
- Findings and learnings are worth keeping, expressed generically: the failure
  mode, the relevant numbers, and why the design follows from them.
- Prototype scripts under `python/tools/prototypes/` are exempt.

## Git conventions

The project uses pre-commit hooks to ensure consistency of Git commit. Always make sure that pre-commit is isntalled before creating commit in new workarea.

Commit changes in sel-contained, cohesive commits. If there are unrelated changes in the workarea, create separate commits for those.

Do not blindly use `git commit -a` or other commands that might add unintended files to the commit.

Before commit, make sure that unit tests pass.

Commit messages:

* Start commit message with title in format "comp: short description". Comp indicates area affected by change, it canb e make of the dource file directory or doc, test, ci.
* Follow with description of the change
* Do not use ephermal planning step names like step 1, phase 3a etc. often used in plan documents created for individual tasks. Commit messages record project history and terms used in them must be understandable without additional context after many years. DO refer to Github issue IDs if the change is related to a open issue.
* Do not icnlude Co-authored-by: tag to commit messages.
