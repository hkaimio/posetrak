# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the pure argument-building helper behind run_multi_person_tracker().

The subprocess/progress-callback plumbing itself follows the project's usual
manual-validation convention (see test_run_tracker.py's docstring); this
covers only the part that's meaningful to unit-test: the CLI argument shape.
"""
from __future__ import annotations

from pathlib import Path
import io

from posetrak.tracker.runner import (
    PersonRunSpec,
    _build_multi_person_args,
    _DEVBUILD_BINARY,
    _REPO_ROOT,
    _tracker_binary_name,
    run_tracker,
)


def test_build_multi_person_args_repeats_person_flag_with_four_values_each():
    persons = [
        PersonRunSpec(sequence_id="seq1", skeleton_id="skelA", config_id="cfg1", person_id=0),
        PersonRunSpec(sequence_id="seq1", skeleton_id="skelB", config_id="cfg1", person_id=1),
    ]
    args = _build_multi_person_args(
        Path("posetrak-tracker"),
        Path("session.db"),
        persons,
        Path("out"),
        start_time=None,
        end_time=None,
        smooth=False,
    )

    assert args == [
        "posetrak-tracker", "track",
        "--session-db", "session.db",
        "--output-dir", "out",
        "--person", "seq1", "skelA", "cfg1", "0",
        "--person", "seq1", "skelB", "cfg1", "1",
    ]


def test_build_multi_person_args_appends_optional_flags():
    persons = [PersonRunSpec(sequence_id="s", skeleton_id="k", config_id="c", person_id=0)]
    args = _build_multi_person_args(
        Path("posetrak-tracker"),
        Path("session.db"),
        persons,
        Path("out"),
        start_time=1.5,
        end_time=9.0,
        smooth=True,
    )

    assert "--start-time" in args
    assert args[args.index("--start-time") + 1] == "1.5"
    assert "--end-time" in args
    assert args[args.index("--end-time") + 1] == "9.0"
    assert args[-1] == "--smooth"


def test_build_multi_person_args_pins_sync_config():
    persons = [PersonRunSpec(sequence_id="s", skeleton_id="k", config_id="c", person_id=0)]
    args = _build_multi_person_args(
        Path("posetrak-tracker"), Path("session.db"), persons, Path("out"),
        start_time=None, end_time=None, smooth=False, sync_config_id="sync-v2",
    )
    assert args[args.index("--sync-config") + 1] == "sync-v2"


def test_run_tracker_passes_the_pinned_sync_config(monkeypatch):
    import posetrak.tracker.runner as runner

    observed = {}

    class Process:
        stdout = io.StringIO("tracking_run_id: run-id\n")
        returncode = 0

        def wait(self):
            return None

    def popen(args, **kwargs):
        observed["args"] = args
        return Process()

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    result = run_tracker(
        Path("session.db"), "sequence", "skeleton", "tracker-config", Path("out"),
        binary_path=Path("tracker"), sync_config_id="sync-v2", smooth=False,
    )
    assert result.run_id == "run-id"
    assert observed["args"][observed["args"].index("--sync-config") + 1] == "sync-v2"


def test_build_multi_person_args_passes_parent_joint_groups():
    persons = [PersonRunSpec(sequence_id="s", skeleton_id="k", config_id="c", person_id=0)]
    args = _build_multi_person_args(
        Path("posetrak-tracker"), Path("session.db"), persons, Path("out"),
        start_time=None, end_time=None, smooth=False, joint_groups=["main"],
    )

    assert args[args.index("--joint-groups") + 1:] == ["main"]


def test_tracker_binary_name_adds_exe_suffix_on_windows():
    assert _tracker_binary_name("win32") == "posetrak-tracker.exe"


def test_tracker_binary_name_no_suffix_elsewhere():
    assert _tracker_binary_name("linux") == "posetrak-tracker"
    assert _tracker_binary_name("darwin") == "posetrak-tracker"


def test_devbuild_binary_path_matches_cpp_reorg_layout():
    """Regression test: this fallback path went stale (still 'optbuild/cli'
    instead of 'optbuild/cpp/cli') after the C++ source tree moved under
    cpp/ -- every caller mocks default_binary_path() out entirely, so
    nothing exercised this path's actual value and it went unnoticed until
    building a packaging prototype surfaced it by comparison against the
    real build output location."""
    assert _DEVBUILD_BINARY == _REPO_ROOT / "optbuild" / "cpp" / "cli" / _tracker_binary_name()
    assert _REPO_ROOT == Path(__file__).resolve().parents[3]


def test_build_multi_person_args_gives_each_seeded_subject_its_own_seed():
    persons = [
        PersonRunSpec(sequence_id="s0", skeleton_id="k", config_id="c", person_id=0),
        PersonRunSpec(sequence_id="s1", skeleton_id="k", config_id="c", person_id=0,
                      seed_position=(0.5, -1.0, 1.25)),
        PersonRunSpec(sequence_id="s2", skeleton_id="k", config_id="c", person_id=0,
                      seed_position=(2.0, 3.0, 4.0)),
    ]
    args = _build_multi_person_args(
        Path("posetrak-tracker"), Path("session.db"), persons, Path("out"),
        start_time=None, end_time=None, smooth=True,
    )

    seeds = [args[i + 1:i + 5] for i, a in enumerate(args) if a == "--subject-seed"]
    assert seeds == [["1", "0.5", "-1.0", "1.25"], ["2", "2.0", "3.0", "4.0"]]
    assert args[-1] == "--smooth"


def test_build_multi_person_args_omits_seed_when_no_subject_has_one():
    persons = [PersonRunSpec(sequence_id="s", skeleton_id="k", config_id="c", person_id=0)]
    args = _build_multi_person_args(
        Path("posetrak-tracker"), Path("session.db"), persons, Path("out"),
        start_time=None, end_time=None, smooth=False,
    )
    assert "--subject-seed" not in args
