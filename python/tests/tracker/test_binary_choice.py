# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Which tracker binary runs, and the refusal of one too old for the session's rows."""
from __future__ import annotations

import io
import sqlite3
import subprocess
from pathlib import Path

import pytest

import posetrak.tracker.runner as runner


@pytest.mark.parametrize("env,repo,installed,expected", [
    (True, True, True, "env"),
    (False, True, True, "repo"),
    (False, False, True, "installed"),
    (False, False, False, "repo"),
])
def test_default_binary_order(monkeypatch, tmp_path, env, repo, installed, expected):
    paths = {name: tmp_path / name for name in ("env", "repo", "installed")}
    for name, present in (("repo", repo), ("installed", installed)):
        if present:
            paths[name].touch()
    monkeypatch.setattr(runner, "_DEVBUILD_BINARY", paths["repo"])
    monkeypatch.setattr(runner, "_installed_binary", lambda: paths["installed"])
    if env:
        monkeypatch.setenv(runner.TRACKER_ENV, str(paths["env"]))  # absent file: still chosen
    else:
        monkeypatch.delenv(runner.TRACKER_ENV, raising=False)
    assert runner.default_binary_path() == paths[expected]


def _session_with_rows(tmp_path: Path, *sources: str) -> Path:
    path = tmp_path / "session.db"
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("CREATE TABLE pose_observation_sequences (id TEXT PRIMARY KEY)")
        conn.execute("CREATE TABLE pose_observations (sequence_id TEXT, source TEXT)")
        conn.execute("CREATE TABLE tracking_runs (id TEXT, posetrak_version TEXT)")
        conn.execute("INSERT INTO pose_observation_sequences VALUES ('sequence')")
        conn.execute("INSERT INTO tracking_runs VALUES ('run-id', 'abc built T')")
        conn.executemany("INSERT INTO pose_observations VALUES ('sequence', ?)", [(s,) for s in sources])
    conn.close()
    return path


def _fake_binary(monkeypatch, tmp_path: Path, *, usage: str, version: str | None) -> Path:
    binary = tmp_path / "posetrak-tracker"
    binary.touch()

    def run(args, **kwargs):
        output = version if args[1] == "--version" else usage
        return subprocess.CompletedProcess(args, 0 if output else 106, output or "", "")

    monkeypatch.setattr(runner.subprocess, "run", run)
    return binary


def test_a_binary_without_the_dot_reader_is_not_started_on_dot_rows(monkeypatch, tmp_path):
    session = _session_with_rows(tmp_path, "body", "dots")
    binary = _fake_binary(monkeypatch, tmp_path, usage="--session-db --person", version=None)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: pytest.fail("binary was started"))
    lines: list[str] = []
    result = runner.run_tracker(session, "sequence", "skeleton", "config", tmp_path,
                                binary_path=binary, on_progress=lines.append)
    assert result.exit_code == 2 and result.run_id is None
    assert str(binary) in lines[0] and "'dots'" in lines[0] and "reports no version, file time" in lines[0]
    several = runner.run_multi_person_tracker(
        session, [runner.PersonRunSpec("sequence", "k", "c", 0)], tmp_path,
        binary_path=binary, on_progress=lines.append)
    assert several.exit_code == 2 and several.run_ids == [None]


@pytest.mark.parametrize("sources,usage", [
    (("body",), "--session-db"),
    (("body", "dots"), "--session-db --tracklet-assignments"),
])
def test_a_binary_that_can_read_the_rows_passes(monkeypatch, tmp_path, sources, usage):
    session = _session_with_rows(tmp_path, *sources)
    binary = _fake_binary(monkeypatch, tmp_path, usage=usage, version=None)
    assert runner.binary_problem(binary, session, ["seq"]) is None  # a prefix resolves too


@pytest.mark.parametrize("version", [None, "abc built T"])
def test_the_run_names_its_binary_and_an_unversioned_one_is_recorded(monkeypatch, tmp_path, version):
    session = _session_with_rows(tmp_path, "body")
    binary = _fake_binary(monkeypatch, tmp_path, usage="", version=version)

    class Process:
        stdout = io.StringIO("tracking_run_id: run-id\n")
        returncode = 0

        def wait(self):
            return None

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: Process())
    lines: list[str] = []
    runner.run_tracker(session, "sequence", "skeleton", "config", tmp_path,
                       binary_path=binary, on_progress=lines.append)
    assert str(binary) in lines[0]
    conn = sqlite3.connect(session)
    recorded = conn.execute("SELECT posetrak_version FROM tracking_runs").fetchone()[0]
    conn.close()
    if version:
        assert recorded == "abc built T"  # such a binary writes its own path
    else:
        assert str(binary) in recorded and "file time" in recorded


def test_a_binary_without_an_option_of_the_run_is_refused(monkeypatch, tmp_path):
    session = _session_with_rows(tmp_path, "body")
    binary = _fake_binary(monkeypatch, tmp_path, usage="--session-db --person", version=None)
    assert runner.binary_problem(binary, session, ["sequence"]) is None
    problem = runner.binary_problem(binary, session, ["sequence"], ("--sync-config",))
    assert "no --sync-config" in problem and str(binary) in problem


def test_the_offered_binary_is_the_one_built_last(monkeypatch, tmp_path):
    monkeypatch.delenv(runner.TRACKER_ENV, raising=False)
    old, new, silent = (tmp_path / name for name in ("old", "new", "silent"))
    for binary in (old, new, silent):
        binary.touch()
    built = {str(old): "a built 2026-01-01T00:00:00Z", str(new): "b built 2026-02-01T00:00:00Z"}
    monkeypatch.setattr(runner, "binary_version", lambda b: built.get(str(b)))
    assert runner.newest_binary([silent, old, "", tmp_path / "gone", new]) == new
    assert runner.newest_binary([silent]) == silent
    monkeypatch.setenv(runner.TRACKER_ENV, str(old))
    assert runner.newest_binary([new]) == old


def test_the_sessions_runs_name_known_binaries(tmp_path):
    session = _session_with_rows(tmp_path)
    conn = sqlite3.connect(session)
    with conn:
        conn.execute("UPDATE tracking_runs SET posetrak_version = 'abc built T from D:\\b\\tracker.exe'")
    conn.close()
    assert Path("D:\\b\\tracker.exe") in runner.known_binaries(session)
