# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The heavy-job lock of scripts/worktree_suite.sh, run against a temporary directory."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "worktree_suite.sh"


def _bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    # "bash" on a Windows PATH may be the WSL launcher; take Git's own.
    git = shutil.which("git")
    if git is None:
        return None
    for root in Path(git).parents:
        if (root / "bin" / "bash.exe").is_file():
            return str(root / "bin" / "bash.exe")
    return None


BASH = _bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="no bash")


class Suite:
    """The script with stand-ins for the build, the interpreter and the lock's parent."""

    def __init__(self, tmp_path: Path) -> None:
        self.lock = tmp_path / "heavy.lock"
        self.log = tmp_path / "heavy.log"
        self.log.write_text("")
        self.seen = tmp_path / "seen"
        build = tmp_path / "build" / "cpp"
        for name in ("cli/posetrak-tracker", "cli/boost_serialization.dll",
                     "tests/transfer-reader", "tests/marker-pipeline-reader",
                     "tests/time-map-conformance", "tests/time-map-consumer",
                     "tests/wand-stored-query"):
            (build / name).parent.mkdir(parents=True, exist_ok=True)
            (build / name).touch()
        # Stands in for the interpreter: records the lock owner during the run.
        python = tmp_path / "python.sh"
        python.write_text(
            "#!/bin/sh\n"
            f'cat "{self.lock.as_posix()}/owner" > "{self.seen.as_posix()}" 2>/dev/null\n'
            'eval "$FAKE_RUN"\n', newline="\n")
        python.chmod(0o755)
        self.command = [BASH, SCRIPT.as_posix(), build.parent.as_posix()]
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("HEAVY_", "POSETRAK_", "SYNC_DEVICE_"))}
        self.env.update(HEAVY_LOCK_DIR=self.lock.as_posix(), HEAVY_LOG=self.log.as_posix(),
                        POSETRAK_PYTHON=python.as_posix(),
                        HEAVY_WHO="test/me", HEAVY_POLL="0.2")

    def start(self, **env: str) -> subprocess.Popen:
        return subprocess.Popen(self.command, env={**self.env, **env})

    def run(self, **env: str) -> int:
        return self.start(**env).wait(timeout=60)

    def hold(self, owner: str) -> None:
        self.lock.mkdir()
        (self.lock / "owner").write_text(owner + "\n")


@pytest.fixture
def suite(tmp_path: Path) -> Suite:
    return Suite(tmp_path)


@pytest.mark.parametrize(("command", "status"),
                         [("exit 0", 0), ("exit 3", 3), ("kill -TERM $PPID", 143)])
def test_lock_held_for_the_run_and_released(suite: Suite, command: str, status: int) -> None:
    assert suite.run(FAKE_RUN=command) == status
    assert suite.seen.read_text().strip() == "test/me"
    assert not suite.lock.exists()
    start, end = suite.log.read_text().splitlines()
    assert "test/me  HEAVY start" in start
    assert f"test/me  HEAVY end  done (exit {status})" in end


def test_waits_for_another_holder(suite: Suite) -> None:
    suite.hold("other/job")
    process = suite.start()
    try:
        time.sleep(3)
        assert process.poll() is None
        assert not suite.seen.exists()
        shutil.rmtree(suite.lock)
        assert process.wait(timeout=60) == 0
    finally:
        process.kill()
    assert suite.seen.read_text().strip() == "test/me"


def test_runs_under_the_callers_lock(suite: Suite) -> None:
    suite.hold("caller/job")
    assert suite.run(HEAVY_LOCK_HOLDER="caller/job") == 0
    assert (suite.lock / "owner").read_text().strip() == "caller/job"
    assert suite.log.read_text() == ""


def test_no_lock_without_a_lock_directory(suite: Suite) -> None:
    assert suite.run(HEAVY_LOCK_DIR="") == 0
    assert not suite.lock.exists()
    assert suite.seen.read_text() == ""
    assert suite.log.read_text() == ""


def test_missing_dll_is_reported_not_copied(suite: Suite, tmp_path: Path) -> None:
    dll = tmp_path / "build" / "cpp" / "cli" / "boost_serialization.dll"
    dll.unlink()
    result = subprocess.run(suite.command, env=suite.env, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0
    assert "POSETRAK_DLL_DIR is unset" in result.stderr
    assert not dll.exists()
