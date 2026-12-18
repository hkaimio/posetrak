# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""runner.py — subprocess wrapper for the posetrak-tracker binary.

Pure Python, no Qt. Both the CLI and the UI use this module; the UI runs it
inside a QThread so the event loop stays responsive.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from posetrak.db.db import resolve_id_prefix
from posetrak.markers.review import Rule, write_rules

#: Environment variable naming the tracker binary to use.
TRACKER_ENV = "POSETRAK_TRACKER"

# Observation sources that older binaries misread, each with a ``track`` option that
# entered the binary after its reader of that source did: a binary whose help lacks the
# option predates the reader. Such a binary either fails while decoding the rows or
# tracks on them as if they were keypoints.
_SOURCE_NEEDS_OPTION = {
    "dots": "--tracklet-assignments",
    "kp_candidates": "--kp-choice-model",
}

def _tracker_binary_name(platform: str = sys.platform) -> str:
    """posetrak-tracker's executable filename for *platform* -- Windows
    builds produce a ``.exe``, everything else doesn't."""
    return "posetrak-tracker.exe" if platform == "win32" else "posetrak-tracker"


# Development build fallback: optbuild relative to repo root. cpp/cli, not
# cli -- stale since the C++ source tree moved under cpp/ (2026-08-18); never
# caught because every test mocks default_binary_path() out entirely rather
# than exercising this fallback path's actual value (2026-08-23 packaging
# prototype work, building a bootstrap folder against ~/.posetrak/ surfaced
# it by comparison).
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEVBUILD_BINARY = _REPO_ROOT / "optbuild" / "cpp" / "cli" / _tracker_binary_name()


@dataclass
class TrackerResult:
    exit_code: int
    run_id: str | None  # parsed from "tracking_run_id: UUID\n" in output


@dataclass
class MultiPersonResult:
    exit_code: int
    # run_ids[i] is person i's tracking_run_id (None if the binary exited
    # before emitting it for that person), in the same order as the `persons`
    # list passed to run_multi_person_tracker().
    run_ids: list[str | None]


def _installed_binary() -> Path:
    return Path.home() / ".posetrak" / _tracker_binary_name()


def default_binary_path() -> Path:
    """Return the tracker binary to use when none is given explicitly.

    The first of: ``$POSETRAK_TRACKER`` (returned even if no such file exists, so that a
    wrong setting is reported and not replaced), the repository's optimized build
    ``optbuild/cpp/cli/posetrak-tracker``, the installed
    ``~/.posetrak/posetrak-tracker``. With none present the repository build path is
    returned. An explicit ``--binary`` option or ``binary_path=`` argument overrides all
    of them. The repository build comes before the installed copy because rebuilding
    does not update that copy, which can be older than the code and the session data.
    """
    if configured := os.environ.get(TRACKER_ENV):
        return Path(configured)
    if not _DEVBUILD_BINARY.exists() and _installed_binary().exists():
        return _installed_binary()
    return _DEVBUILD_BINARY


def _output_of(binary: Path, *args: str) -> str | None:
    """Standard output of ``binary args``, or None when it cannot be run or exits with an error."""
    try:
        done = subprocess.run([str(binary), *args], capture_output=True, text=True,
                              errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def binary_version(binary: Path) -> str | None:
    """What ``binary --version`` reports (git commit and build time), or None."""
    return (_output_of(binary, "--version") or "").strip() or None


def describe_version(binary: Path) -> str:
    """The binary's version, or its file time when it cannot report one."""
    if version := binary_version(binary):
        return f"version {version}"
    modified = datetime.fromtimestamp(binary.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"reports no version, file time {modified}"


def newest_binary(candidates: Sequence[Path | str | None]) -> Path:
    """The binary to offer among *candidates*, those known on this machine.

    ``$POSETRAK_TRACKER`` where set. Else the one built last of those that report their version;
    where none does, the first that exists; with none existing, :func:`default_binary_path`.
    """
    if os.environ.get(TRACKER_ENV):
        return default_binary_path()
    found = list(dict.fromkeys(Path(c) for c in candidates if c and Path(c).is_file()))
    built = {}
    for binary in found:
        if when := re.search(r"built (\S+)", binary_version(binary) or ""):
            built[binary] = when.group(1)          # ISO 8601 UTC: sorts as text
    if built:
        return max(built, key=built.get)
    return found[0] if found else default_binary_path()


def known_binaries(session_path: Path | None) -> list[Path]:
    """The repository build, the installed copy, and the binaries the session's runs name."""
    out = [_DEVBUILD_BINARY, _installed_binary()]
    if session_path is not None and session_path.is_file():
        with closing(sqlite3.connect(session_path)) as conn:
            try:
                versions = [r[0] or "" for r in conn.execute("SELECT DISTINCT posetrak_version FROM tracking_runs")]
            except sqlite3.Error:
                versions = []
        out += [Path(m.group(1)) for v in versions if (m := re.search(r" from (.+?)(?: \(|$)", v))]
    return out


def binary_problem(binary: Path, session_path: Path, sequence_ids: Sequence[str],
                   options: Sequence[str] = ()) -> str | None:
    """Why *binary* cannot do a run on *sequence_ids* that passes *options* to ``track``, or None.

    A binary whose help cannot be obtained passes: launching it reports its own error.
    """
    if not binary.is_file() or not session_path.is_file():
        return None
    present: list[str] = []
    with closing(sqlite3.connect(session_path)) as conn:
        for source in _SOURCE_NEEDS_OPTION:
            for sequence_id in sequence_ids:
                try:
                    full_id = resolve_id_prefix(conn, "pose_observation_sequences", sequence_id)
                    found = conn.execute(
                        "SELECT 1 FROM pose_observations WHERE sequence_id = ? AND source = ? LIMIT 1",
                        (full_id, source)).fetchone()
                except (ValueError, sqlite3.Error):
                    continue  # no such sequence or not a session: the binary reports that
                if found:
                    present.append(source)
                    break
    if not present and not options:
        return None
    usage = _output_of(binary, "track", "--help")
    if usage is None:
        return None
    if lacking := [option for option in options if option not in usage]:
        return (
            f"Tracker binary {binary} ({describe_version(binary)}) is too old for this run: "
            f"it has no {', '.join(lacking)}. Choose a current tracker build."
        )
    unread = [source for source in present if _SOURCE_NEEDS_OPTION[source] not in usage]
    if not unread:
        return None
    return (
        f"Tracker binary {binary} ({describe_version(binary)}) is too old for this session: "
        f"it cannot read the '{', '.join(unread)}' observation rows. Build the repository's "
        f"tracker (meson compile -C optbuild) or name a current one with --binary or ${TRACKER_ENV}."
    )


def _check_binary(binary: Path, session_path: Path, sequence_ids: Sequence[str],
                  on_progress: Callable[[str], None] | None, options: Sequence[str] = ()) -> bool:
    """Report which binary is about to run; False (reported too) when it cannot do the run."""
    if not binary.is_file():
        return True
    if problem := binary_problem(binary, session_path, sequence_ids, options):
        if on_progress is None:
            print(f"Error: {problem}", file=sys.stderr)
        else:
            on_progress(f"Error: {problem}")
        return False
    if on_progress is not None:
        on_progress(f"Tracker binary: {binary} ({describe_version(binary)})")
    return True


def _record_unversioned_binary(binary: Path, session_path: Path, run_ids: Sequence[str | None]) -> None:
    """Add the binary's path and file time to the runs of a binary that does not record them.

    A binary with ``--version`` writes its own path into ``tracking_runs.posetrak_version``.
    """
    ids = [run_id for run_id in run_ids if run_id]
    if not ids or not binary.is_file() or not session_path.is_file() or binary_version(binary):
        return
    note = f" from {binary} ({describe_version(binary)})"
    with closing(sqlite3.connect(session_path)) as conn, conn:
        conn.executemany("UPDATE tracking_runs SET posetrak_version = posetrak_version || ? WHERE id = ?",
                         [(note, run_id) for run_id in ids])


def _record_trial(session_path: Path, run_ids: Sequence[str | None]) -> None:
    """Set ``tracking_runs.trial_id`` of new runs to the trial of the detection run behind their sequence.

    The tracker binary does not know the trial; a sequence from a detection run outside a trial leaves it NULL.

    Args:
        session_path: The session database the runs were written to.
        run_ids: ``tracking_runs.id`` of the runs; None entries are skipped.
    """
    ids = [run_id for run_id in run_ids if run_id]
    if not ids or not session_path.is_file():
        return
    with closing(sqlite3.connect(session_path, timeout=30)) as conn, conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'detection_runs'").fetchone():
            return  # not a full session
        conn.executemany(
            "UPDATE tracking_runs SET trial_id = (SELECT dr.trial_id FROM pose_observation_sequences pos"
            " JOIN detection_runs dr ON dr.id = pos.detection_run_id WHERE pos.id = observation_sequence_id)"
            " WHERE id = ? AND trial_id IS NULL", [(run_id,) for run_id in ids])


def binary_build_type(binary: Path) -> tuple[str, str] | None:
    """(meson buildtype, optimization level) of the build directory holding *binary*, or None
    when no meson information is found above it (an installed or copied binary)."""
    for folder in binary.resolve().parents:
        options = folder / "meson-info" / "intro-buildoptions.json"
        if options.is_file():
            try:
                values = {o["name"]: o["value"] for o in json.loads(options.read_text(encoding="utf-8"))}
                return str(values["buildtype"]), str(values["optimization"])
            except (OSError, ValueError, KeyError, TypeError):
                return None
    return None


def is_debug_build(build: tuple[str, str] | None) -> bool:
    """Whether a ``binary_build_type`` result is known to be unoptimized."""
    return build is not None and build[1] in ("0", "g", "plain")


@dataclass(frozen=True)
class DotInputs:
    """What a run is given for its dots beyond the sequence and the skeleton; recorded with the run."""

    detection_run_id: str | None = None        # whose tracklet ids the rules refer to
    edits_trial_id: str | None = None          # whose review decisions are among the rules
    rules: tuple[Rule, ...] = ()
    placement_set_id: str | None = None        # the placement set the run's skeleton was asked for by


@dataclass
class PersonRunSpec:
    """One person's (sequence, skeleton, tracker_config, person_id) tuple for
    a ``--person`` multi-person tracking run -- see
    ``run_multi_person_tracker()``."""

    sequence_id: str
    skeleton_id: str
    config_id: str
    person_id: int
    # Initial root position (x, y, z in metres). Required for a subject that has
    # only anonymous-dot markers, which cannot initialise from observations.
    seed_position: tuple[float, float, float] | None = None
    # This subject's label in the masks of the run's segmentation; None holds it against no mask.
    seg_mask_label: int | None = None
    # This subject's dot rules and the placement set behind its skeleton.
    dot: DotInputs = DotInputs()


def _runs_of(session_path: Path, sequence_id: str, config_id: str, person_id: int) -> set[str]:
    """The tracking runs of a subject of a sequence with a configuration; empty if the session cannot be read."""
    if not session_path.is_file():
        return set()
    with closing(sqlite3.connect(session_path)) as conn:
        try:
            full = resolve_id_prefix(conn, "pose_observation_sequences", sequence_id)
            config = resolve_id_prefix(conn, "tracker_configs", config_id)
            return {r[0] for r in conn.execute(
                "SELECT t.id FROM tracking_runs t JOIN tracking_run_persons p ON p.run_id = t.id"
                " WHERE t.observation_sequence_id = ? AND t.tracker_config_id = ? AND p.person_id = ?",
                (full, config, person_id))}
        except (ValueError, sqlite3.Error):
            return set()


def record_dot_inputs(session_path: Path, run_id: str, person_id: int, dot: DotInputs) -> None:
    """Store what subject *person_id* of a run was given for its dots."""
    if not session_path.is_file():
        return
    with closing(sqlite3.connect(session_path, timeout=30)) as conn, conn:
        if "dot_rules_recorded" not in {r[1] for r in conn.execute("PRAGMA table_info(tracking_run_persons)")}:
            return  # not a session of the current schema
        conn.execute(
            "UPDATE tracking_run_persons SET dot_rules_recorded = 1, dot_detection_run_id = ?,"
            " dot_edits_trial_id = ?, placement_set_id = ? WHERE run_id = ? AND person_id = ?",
            (dot.detection_run_id, dot.edits_trial_id, dot.placement_set_id, run_id, person_id))
        conn.executemany(
            "INSERT INTO tracking_dot_rules (run_id, person_id, row_idx, camera_instance_id, tracklet_id,"
            " first_frame, last_frame, kind, slot_name, origin, proposal_set) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(run_id, person_id, i, r.camera_id, r.tracklet_id, r.first_frame, r.last_frame, r.kind, r.slot,
              r.origin, r.proposal_set) for i, r in enumerate(dot.rules)])


def _rules_file(session_path: Path, dot: DotInputs, path: Path) -> Path:
    """The file the tracker reads one subject's rules from."""
    with closing(sqlite3.connect(session_path)) as conn:
        write_rules(conn, list(dot.rules), path)
    return path


def run_tracker(
    session_path: Path,
    sequence_id: str,
    skeleton_id: str,
    config_id: str,
    output_dir: Path,
    *,
    sync_config_id: str | None = None,
    binary_path: Path | None = None,
    person_id: int = 0,
    start_time: float | None = None,
    end_time: float | None = None,
    smooth: bool = True,
    seg_run_id: str | None = None,
    seg_mask_label: int | None = None,
    seg_revision: int | None = None,
    dot: DotInputs = DotInputs(),
    kp_choice_model_path: Path | None = None,
    kp_confidence_scale: float | None = None,
    kp_choice_dump_path: Path | None = None,
    trace_assignment_steps: tuple[int, int] | None = None,
    on_progress: Callable[[str], None] | None = None,
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> TrackerResult:
    """Run the posetrak-tracker binary as a subprocess.

    Blocks until the binary exits. Each output line (split on both ``\\n`` and
    ``\\r``) is forwarded to ``on_progress`` if provided. The binary emits a
    ``tracking_run_id: <UUID>`` line on success; this is parsed and returned in
    ``TrackerResult.run_id``.

    Parameters
    ----------
    session_path:
        Path to the session .db file.
    sequence_id:
        pose_observation_sequences.id to track.
    skeleton_id:
        skeletons.id to use.
    config_id:
        tracker_configs.id row already written to the session DB.
    output_dir:
        Directory where the tracker writes its CSV output files.
    binary_path:
        Explicit path to the tracker binary. Defaults to
        ``default_binary_path()``.
    person_id:
        Person index within the sequence (0 for single-person sessions).
    start_time:
        Optional start time in seconds (passed to binary as ``--start-time``).
    end_time:
        Optional end time in seconds (passed to binary as ``--end-time``).
    smooth:
        Whether to enable RTS smoothing (``--smooth`` flag). Default True.
    seg_run_id:
        Optional ``seg_quality_runs.id`` gating the shared dot-assignment
        phase's trust in a candidate's tracklet (SegmentationMaskModifier) --
        see segmentation-mask-dot-assignment-design.md. Requires
        ``seg_mask_label`` too; the tracker config's own
        ``dot_seg_mask_enabled`` must also be set for this to have any
        effect. ``posetrak.db.manage_person.resolve_seg_mask_label()``
        resolves the label a subject's own name maps to within this
        segmentation.
    seg_mask_label:
        This subject's own label (1..N) within *seg_run_id*'s masks.
    seg_revision:
        Mask revision every mask of the run is read at (``--seg-revision``). None lets the binary
        pin the newest closed revision at its start; callers that want to know it resolve it
        themselves (``posetrak.db.seg_revisions.newest_closed_revision``) and pass it. The binary
        records it in ``tracking_run_persons.seg_revision``.
    dot:
        Dot rules and the placement set behind the skeleton. The rules reach the tracker in a
        temporary file; they and the ids are stored with the run (``tracking_run_persons``,
        ``tracking_dot_rules``), also when the tracker fails after creating it.
    kp_choice_model_path:
        Choice model file (``posetrak.detection.kp_choice_model``) for the windowed choice of keypoint candidates:
        the pose model's neighbour limits and keypoint classes (``--kp-choice-model``).
    kp_confidence_scale:
        The pose model's confidence scale (``--kp-confidence-scale``); the binary assumes 5.0 (SOMA-77) without it.
    kp_choice_dump_path:
        CSV file the binary writes every keypoint candidate of the windowed choice to, with its consensus flag and
        whether it was picked (``--kp-choice-dump``, diagnostics).
    on_progress:
        Callback invoked for each non-empty output line. Called from whichever
        thread calls ``run_tracker()``.
    on_start:
        Callback given the started process, so that a caller can kill it.

    Returns
    -------
    TrackerResult
        Exit code and parsed run_id (None if the binary failed before emitting
        it).
    """
    binary = binary_path or default_binary_path()
    options = [flag for flag, value in (("--sync-config", sync_config_id), ("--seg-run-id", seg_run_id)) if value]
    if not _check_binary(binary, session_path, [sequence_id], on_progress, options):
        return TrackerResult(exit_code=2, run_id=None)

    args = [
        str(binary), "track",
        "--session-db", str(session_path),
        "--sequence", sequence_id,
        "--skeleton", skeleton_id,
        "--tracker-config", config_id,
        "--person-id", str(person_id),
        "--output-dir", str(output_dir),
    ]
    if sync_config_id is not None:
        args += ["--sync-config", sync_config_id]
    if start_time is not None:
        args += ["--start-time", str(start_time)]
    if end_time is not None:
        args += ["--end-time", str(end_time)]
    if smooth:
        args.append("--smooth")
    if seg_run_id is not None and seg_mask_label is not None:
        args += ["--seg-run-id", seg_run_id, "--seg-mask-label", str(seg_mask_label)]
        if seg_revision is not None:
            args += ["--seg-revision", str(seg_revision)]
    if kp_choice_model_path is not None:
        args += ["--kp-choice-model", str(kp_choice_model_path)]
    if kp_confidence_scale is not None:
        args += ["--kp-confidence-scale", str(kp_confidence_scale)]
    if kp_choice_dump_path is not None:
        args += ["--kp-choice-dump", str(kp_choice_dump_path)]
    if trace_assignment_steps is not None:
        args += [
            "--trace-assignment-start", str(trace_assignment_steps[0]),
            "--trace-assignment-end", str(trace_assignment_steps[1]),
        ]

    run_id: str | None = None
    before = _runs_of(session_path, sequence_id, config_id, person_id)

    with tempfile.TemporaryDirectory() as scratch:
        if dot.rules:
            args += ["--tracklet-assignments", str(_rules_file(session_path, dot, Path(scratch) / "rules.csv"))]

        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # line-buffered
        )
        assert proc.stdout is not None
        try:
            if on_start is not None:
                on_start(proc)

            for raw_line in proc.stdout:
                # The binary uses \r for in-place progress updates; split on both so
                # each update reaches on_progress as a distinct line.
                for line in raw_line.split("\r"):
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r"tracking_run_id:\s*(\S+)", line)
                    if m:
                        run_id = m.group(1)
                    if on_progress is not None:
                        on_progress(line)
        finally:
            proc.wait()
            # A tracker that stopped early has not named its run: it is the one that appeared.
            created = {run_id} if run_id else _runs_of(session_path, sequence_id, config_id, person_id) - before
            if len(created) == 1:
                record_dot_inputs(session_path, created.pop(), person_id, dot)

    _record_unversioned_binary(binary, session_path, [run_id])
    _record_trial(session_path, [run_id])
    return TrackerResult(exit_code=proc.returncode, run_id=run_id)


def _build_multi_person_args(
    binary: Path,
    session_path: Path,
    persons: list[PersonRunSpec],
    output_dir: Path,
    *,
    start_time: float | None,
    end_time: float | None,
    smooth: bool,
    joint_groups: list[str] | None = None,
    sync_config_id: str | None = None,
    seg_run_id: str | None = None,
    seg_revision: int | None = None,
    trace_assignment_steps: tuple[int, int] | None = None,
    rules_files: dict[int, Path] | None = None,
) -> list[str]:
    """Build the CLI argument list for a ``--person``-mode multi-person run.

    Pulled out of run_multi_person_tracker() as a pure function so the
    argument shape (repeated 4-value ``--person`` groups, per
    cli/track.cpp's ``->expected(4)->take_all()`` option) is unit-testable
    without spawning a subprocess.
    """
    args = [
        str(binary), "track",
        "--session-db", str(session_path),
        "--output-dir", str(output_dir),
    ]
    if sync_config_id is not None:
        args += ["--sync-config", sync_config_id]
    for p in persons:
        args += ["--person", p.sequence_id, p.skeleton_id, p.config_id, str(p.person_id)]
    for index, p in enumerate(persons):
        if p.seed_position is not None:
            args += ["--subject-seed", str(index), *[str(v) for v in p.seed_position]]
    if seg_run_id is not None:
        args += ["--seg-run-id", seg_run_id]
        if seg_revision is not None:
            args += ["--seg-revision", str(seg_revision)]
        for index, p in enumerate(persons):
            if p.seg_mask_label is not None:
                args += ["--subject-mask", str(index), str(p.seg_mask_label)]
    for index, path in (rules_files or {}).items():
        args += ["--subject-assignments", str(index), str(path)]
    if trace_assignment_steps is not None:
        args += ["--trace-assignment-start", str(trace_assignment_steps[0]),
                 "--trace-assignment-end", str(trace_assignment_steps[1])]
    if start_time is not None:
        args += ["--start-time", str(start_time)]
    if end_time is not None:
        args += ["--end-time", str(end_time)]
    if joint_groups:
        args += ["--joint-groups", *joint_groups]
    if smooth:
        args.append("--smooth")
    return args


def run_multi_person_tracker(
    session_path: Path,
    persons: list[PersonRunSpec],
    output_dir: Path,
    *,
    binary_path: Path | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    smooth: bool = True,
    joint_groups: list[str] | None = None,
    sync_config_id: str | None = None,
    seg_run_id: str | None = None,
    seg_revision: int | None = None,
    trace_assignment_steps: tuple[int, int] | None = None,
    on_progress: Callable[[str], None] | None = None,
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> MultiPersonResult:
    """Run the posetrak-tracker binary in ``--person`` multi-person mode.

    Tracks every person in *persons* through the same session DB in one
    process, interleaved frame-by-frame (Stage 1 of the cross-person
    relative observations plan -- see
    docs/roadmap/features/error-improvements/phase5-cross-person-plan.md).
    Each person's output lands in ``<output_dir>/person_<index>/`` (index
    matching *persons*' order).

    Parameters
    ----------
    session_path:
        Path to the session .db file.
    persons:
        One ``PersonRunSpec`` per person to track together. At least 2 is the
        point of this mode; a single entry works too (equivalent to
        ``run_tracker()`` but through the multi-person code path).
    output_dir:
        Parent directory; each person's CSVs land in
        ``output_dir/person_<index>/``.
    binary_path:
        Explicit path to the tracker binary. Defaults to
        ``default_binary_path()``.
    start_time, end_time:
        Optional sequence time-range override, applied to every person.
    smooth:
        Whether to enable RTS smoothing (``--smooth`` flag). Default True.
    joint_groups:
        Restrict the main (parent) stage to these joint groups of the skeleton
        (``--joint-groups``), for every person; a hierarchical run's child stages
        keep their own groups. None leaves the groups to the tracker configuration.
    seg_run_id, seg_revision:
        Segmentation the subjects with a ``PersonRunSpec.seg_mask_label`` are held against, as in
        ``run_tracker()``.
    trace_assignment_steps:
        First and last tracker step to record the dot-assignment decision trace for, each
        subject's slots with its own run.
    on_progress:
        Callback invoked for each non-empty output line.
    on_start:
        Callback given the started process, so that a caller can kill it.

    Returns
    -------
    MultiPersonResult
        Exit code and each person's parsed run_id (in *persons* order).
    """
    binary = binary_path or default_binary_path()
    options = [flag for flag, value in (("--sync-config", sync_config_id), ("--seg-run-id", seg_run_id)) if value]
    if not _check_binary(binary, session_path, [p.sequence_id for p in persons], on_progress, options):
        return MultiPersonResult(exit_code=2, run_ids=[None] * len(persons))
    per_subject = seg_run_id is not None or trace_assignment_steps is not None or any(p.dot.rules for p in persons)
    # A binary without the per-subject options ignores a trace range given with --person.
    if per_subject and "--subject-assignments" not in (_output_of(binary, "track", "--help") or "--subject-assignments"):
        message = (f"Error: tracker binary {binary} ({describe_version(binary)}) takes no rules, masks or trace for"
                   " several subjects. Build a current tracker or name one with --binary.")
        (on_progress or (lambda line: print(line, file=sys.stderr)))(message)
        return MultiPersonResult(exit_code=2, run_ids=[None] * len(persons))

    before = [_runs_of(session_path, p.sequence_id, p.config_id, p.person_id) for p in persons]
    run_ids: list[str | None] = [None] * len(persons)
    next_person_idx = 0

    with tempfile.TemporaryDirectory() as scratch:
        rules_files = {i: _rules_file(session_path, p.dot, Path(scratch) / f"rules_{i}.csv")
                       for i, p in enumerate(persons) if p.dot.rules}
        args = _build_multi_person_args(
            binary, session_path, persons, output_dir,
            start_time=start_time, end_time=end_time, smooth=smooth,
            joint_groups=joint_groups,
            sync_config_id=sync_config_id,
            seg_run_id=seg_run_id, seg_revision=seg_revision,
            trace_assignment_steps=trace_assignment_steps,
            rules_files=rules_files,
        )
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,  # line-buffered
        )
        assert proc.stdout is not None
        try:
            if on_start is not None:
                on_start(proc)

            for raw_line in proc.stdout:
                for line in raw_line.split("\r"):
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r"tracking_run_id:\s*(\S+)", line)
                    if m and next_person_idx < len(run_ids):
                        # finalize_person_context() prints one "tracking_run_id:" line
                        # per person, in the same order MultiPersonTracker::run()
                        # finalizes them -- i.e. `persons` order.
                        run_ids[next_person_idx] = m.group(1)
                        next_person_idx += 1
                    if on_progress is not None:
                        on_progress(line)
        finally:
            proc.wait()
            for i, p in enumerate(persons):
                # A tracker that stopped early has not named its runs: they are the ones that appeared.
                created = ({run_ids[i]} if run_ids[i]
                           else _runs_of(session_path, p.sequence_id, p.config_id, p.person_id) - before[i])
                if len(created) == 1:
                    record_dot_inputs(session_path, created.pop(), p.person_id, p.dot)

    _record_unversioned_binary(binary, session_path, run_ids)
    _record_trial(session_path, run_ids)
    return MultiPersonResult(exit_code=proc.returncode, run_ids=run_ids)
