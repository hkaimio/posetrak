# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The build version header names the commit of the sources, not of the build directory."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def test_commit_is_the_source_repositorys_when_run_inside_another_repository(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.invalid",
        "commit", "-q", "--allow-empty", "--no-verify", "-m", "other")
    header = tmp_path / "version.hpp"

    subprocess.run([sys.executable, str(REPO / "scripts/gen_version.py"), str(header)], cwd=tmp_path, check=True)

    text = header.read_text(encoding="utf-8", errors="replace")
    assert f'"{git(REPO, "rev-parse", "--short", "HEAD")}' in text
    assert git(tmp_path, "rev-parse", "--short", "HEAD") not in text
