# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The test-run log of scripts/run_python_tests.py."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "run_python_tests.py"
_SPEC = importlib.util.spec_from_file_location("run_python_tests", _PATH)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)

_JUNIT = """<testsuites><testsuite>
<testcase classname="m" name="ok" time="1.5"/>
<testcase classname="m" name="bad" time="12.0"><failure/></testcase>
<testcase classname="m" name="broken" time="0.1"><error/></testcase>
<testcase classname="m" name="skip" time="0.0"><skipped/></testcase>
</testsuite></testsuites>"""


def _record(wall, slowest=(), machine="here"):
    return dict(zip(runner.FIELDS, ["t", "c", machine, 8, 1, 0, 0, str(wall),
                                    runner.format_slowest(list(slowest))]))


def test_junit_counts_and_order(tmp_path):
    (tmp_path / "j.xml").write_text(_JUNIT)
    passed, failed, skipped, times = runner.read_junit(tmp_path / "j.xml")
    assert (passed, failed, skipped) == (1, 2, 1)
    assert times[0] == (12.0, "m::bad")


def test_slowest_field_keeps_every_test_over_the_limit():
    times = [(20.0, f"m::t{i}[a b]") for i in range(12)] + [(1.0, "m::quick")]
    assert len(runner.parse_slowest(runner.format_slowest(times))) == 12


def test_warns_against_this_machines_records_only(tmp_path):
    log = tmp_path / "log.csv"
    assert runner.log_record(log, _record(100, [(11.0, "m::known")])) == []
    assert runner.log_record(log, _record(10, machine="other")) == []
    assert runner.log_record(log, _record(119, [(30.0, "m::known")])) == []
    found = runner.log_record(log, _record(200, [(11.0, "m::new"), (9.0, "m::fine")]))
    assert len(found) == 2
    assert "longer than the median 110 s" in found[0]
    assert "m::new" in found[1]
