# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Run the whole Python test suite in parallel and keep a log of how long it takes.

Each full run appends one CSV record to the log named by ``--log`` or
``$POSETRAK_TEST_LOG`` and is compared with the recent records of the same
machine.  A slowdown or a newly slow test is reported as a warning; the exit
status is pytest's own.  Arguments after ``--`` go to pytest; such a run may
cover only part of the suite, so it is not logged.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKERS = 8   # each needs about 2.5 GiB of memory at the peak of a run
# One BLAS and OpenMP thread per worker: a pool per core in every worker adds
# about 10 GiB of committed memory in eight workers and does not shorten the run.
ONE_THREAD = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
RECENT = 5            # records of this machine a run is compared with
SLOWER = 1.2          # warn above this multiple of their median wall time
SLOW_TEST_S = 10.0    # warn when a test not this slow in those records takes longer
SLOWEST = 10
FIELDS = ["time", "commit", "machine", "workers", "passed", "failed", "skipped",
          "wall_s", "slowest"]


def read_junit(path: Path) -> tuple[int, int, int, list[tuple[float, str]]]:
    """Passed, failed and skipped counts, and (seconds, test id) slowest first."""
    passed = failed = skipped = 0
    times = []
    for case in ET.parse(path).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            failed += 1
        elif "skipped" in tags:  # includes expected failures
            skipped += 1
        else:
            passed += 1
        name = f"{case.get('classname')}::{case.get('name')}"
        times.append((float(case.get("time", 0)), name))
    times.sort(reverse=True)
    return passed, failed, skipped, times


def format_slowest(times: list[tuple[float, str]]) -> str:
    """The slowest tests, and every other test over the limit, as one CSV field."""
    keep = [t for i, t in enumerate(times) if i < SLOWEST or t[0] > SLOW_TEST_S]
    return "\n".join(f"{seconds:.1f} {name}" for seconds, name in keep)


def parse_slowest(field: str) -> dict[str, float]:
    pairs = (line.split(" ", 1) for line in field.splitlines())
    return {name: float(seconds) for seconds, name in pairs}


def warnings(record: dict, earlier: list[dict]) -> list[str]:
    recent = [r for r in earlier if r["machine"] == record["machine"]][-RECENT:]
    if not recent:
        return []
    out = []
    median = statistics.median(float(r["wall_s"]) for r in recent)
    if float(record["wall_s"]) > SLOWER * median:
        out.append(f"the run took {float(record['wall_s']):.0f} s, "
                   f"{float(record['wall_s']) / median - 1:.0%} longer than the median "
                   f"{median:.0f} s of the last {len(recent)} runs on this machine")
    known = {name for r in recent for name, s in parse_slowest(r["slowest"]).items()
             if s > SLOW_TEST_S}
    for name, seconds in parse_slowest(record["slowest"]).items():
        if seconds > SLOW_TEST_S and name not in known:
            out.append(f"new test over {SLOW_TEST_S:.0f} s: {name} ({seconds:.1f} s)")
    return out


def log_record(path: Path, record: dict) -> list[str]:
    """Append *record* to the log and return the warnings against earlier ones."""
    earlier = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            earlier = list(csv.DictReader(f))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(record)
    return warnings(record, earlier)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        argv, extra = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", "--workers", type=int, default=DEFAULT_WORKERS,
                        help="parallel worker processes, 0 for a serial run (default %(default)s)")
    parser.add_argument("--log", default=os.environ.get("POSETRAK_TEST_LOG"),
                        help="CSV log to append to (default $POSETRAK_TEST_LOG)")
    args = parser.parse_args(argv)
    workers = min(args.workers, os.cpu_count() or 1)

    with tempfile.TemporaryDirectory(prefix="posetrak-test-run-") as tmp:
        junit = Path(tmp) / "junit.xml"
        command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                   f"--junitxml={junit}", "--durations=25"]
        env = dict(os.environ)
        if workers:
            command += ["-n", str(workers), "--dist", "worksteal"]
            env = {**dict.fromkeys(ONE_THREAD, "1"), **env}
        started = time.monotonic()
        status = subprocess.run(command + extra, cwd=ROOT, env=env).returncode
        wall = time.monotonic() - started
        # Only passed or failed tests make a complete run; anything else was cut short.
        if status not in (0, 1) or not junit.exists():
            print(f"pytest did not complete (exit {status}); nothing logged")
            return status
        passed, failed, skipped, times = read_junit(junit)

    print(f"\n{passed} passed, {failed} failed, {skipped} skipped in {wall:.0f} s "
          f"with {workers} workers")
    if extra or not args.log:
        print("not logged: " + ("pytest arguments were given" if extra
                                else "no --log or POSETRAK_TEST_LOG"))
        return status
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12",
                             "--exclude=*"], cwd=ROOT, capture_output=True, text=True)
    record = dict(zip(FIELDS, [
        datetime.now().astimezone().isoformat(timespec="seconds"), commit.stdout.strip(),
        platform.node(), workers, passed, failed, skipped, f"{wall:.0f}",
        format_slowest(times)]))
    found = log_record(Path(args.log), record)
    print(f"logged to {args.log}")
    for warning in found:
        print(f"WARNING: {warning}")
    return status


if __name__ == "__main__":
    sys.exit(main())
