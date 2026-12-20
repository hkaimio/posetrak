# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Capture plans: immutable rows from YAML, shipped plans, one plan per capture and done-ness per capture."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import capture_plans
from posetrak.db.capture_control import add_bookmark, update_bookmark
from posetrak.db.db import (
    REGISTRY_SCHEMA_VERSION, SESSION_SCHEMA_VERSION, create_capture, create_mocap_session, create_registry,
    create_session, get_schema_version, open_registry, open_session,
)

PAIRS = """\
# a comment does not change the plan
name: Aikido pairs
kind: shot_list
topics:
  - {id: katate-dori, label: Katate-dori release, hint: 4 per side}
  - {id: kote-gaeshi, label: Kote-gaeshi}
  - {id: free-grips, label: Free grip changes, optional: true}
"""
PRESSED = "2026-12-20T10:00:01.000+00:00"


def test_a_yaml_plan_is_normalized_and_its_id_is_its_content() -> None:
    plan = capture_plans.parse_yaml(PAIRS)
    assert plan["topics"][0] == {"id": "katate-dori", "label": "Katate-dori release", "hint": "4 per side"}
    assert plan["topics"][2] == {"id": "free-grips", "label": "Free grip changes", "optional": True}
    respaced = capture_plans.parse_yaml(
        "kind: shot_list\nname: Aikido pairs\ntopics:\n"
        "- id: katate-dori\n  hint: 4 per side\n  label: Katate-dori release\n"
        "- {id: kote-gaeshi, label: Kote-gaeshi, optional: false}\n"
        "- {id: free-grips, label: Free grip changes, optional: true}\n")
    assert capture_plans.plan_id(respaced) == capture_plans.plan_id(plan)
    edited = capture_plans.parse_yaml(PAIRS.replace("4 per side", "3 per side"))
    assert capture_plans.plan_id(edited) != capture_plans.plan_id(plan)


@pytest.mark.parametrize("text, problem", [
    ("name: x\nkind: shot_list\ntopics: []\n", "no topics"),
    ("name: x\nkind: wishlist\ntopics: [{id: a, label: A}]\n", "kind must be"),
    ("kind: shot_list\ntopics: [{id: a, label: A}]\n", "no name"),
    ("name: x\nkind: shot_list\ntopics: [{id: a, label: A}, {id: a, label: B}]\n", "used twice"),
    ("name: x\nkind: shot_list\ntopics: [{id: Big Id, label: A}]\n", "slug"),
    ("name: x\nkind: shot_list\ntopics: [{id: a, label: A, hnit: typo}]\n", "unknown fields hnit"),
    ("name: x\nkind: shot_list\ntopics: [{id: a}]\n", "no label"),
    ("name: x\nkind: shot_list\ntarget: 3\ntopics: [{id: a, label: A}]\n", "unknown plan fields"),
    ("name: [unclosed\n", "not YAML"),
])
def test_an_invalid_plan_is_refused(text: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        capture_plans.parse_yaml(text)


def test_registry_rows_are_immutable_and_import_is_idempotent(tmp_path: Path) -> None:
    registry = create_registry(tmp_path / "r.db")
    path = tmp_path / "pairs.yaml"
    path.write_text(PAIRS, encoding="utf-8")
    first = capture_plans.import_plan_file(registry, path)
    assert capture_plans.import_plan_file(registry, path) == first
    path.write_text(PAIRS.replace("Kote-gaeshi}", "Kote-gaeshi, hint: both sides}"), encoding="utf-8")
    second = capture_plans.import_plan_file(registry, path, derived_from=first)
    with pytest.raises(ValueError, match="no plan"):
        capture_plans.import_plan_file(registry, path, derived_from="0" * 64)
    plans = {p["id"]: p for p in capture_plans.list_plans(registry)}
    assert set(plans) == {first, second}
    assert plans[second]["derived_from"] == first and plans[first]["topics"][1] == {"id": "kote-gaeshi", "label": "Kote-gaeshi"}


def test_the_shipped_plans() -> None:
    plans = {p["name"]: p for p in capture_plans.shipped_plans()}
    assert set(plans) == {"Person calibration", "Wand extrinsics (lit T-wand)", "Wand extrinsics (beacon)"}
    roles = {n: [(t["role"], bool(t.get("optional"))) for t in p["topics"]] for n, p in plans.items()}
    assert roles["Wand extrinsics (lit T-wand)"] == [
        ("extrinsics:floor_origin", False), ("extrinsics:floor_secondary", True), ("extrinsics:timing_hold", True)]
    # A static beacon gives the timing and readouts are fixed per mode: no timing hold.
    assert roles["Wand extrinsics (beacon)"] == [("extrinsics:floor_origin", False), ("extrinsics:floor_secondary", True)]
    assert [r for r, _ in roles["Person calibration"]][:6] == [
        "person_cal:t_pose", "person_cal:turn", "person_cal:squats", "person_cal:arms", "person_cal:trunk",
        "person_cal:hands"]
    assert all(p["kind"] in capture_plans.KINDS for p in plans.values())
    assert not any(t["role"].startswith(("extrinsics:volume", "extrinsics:edge")) for p in plans.values() for t in p["topics"])


def test_done_ness_counts_per_capture_under_the_capture_s_plan(tmp_path: Path) -> None:
    conn = create_session(tmp_path / "s.db")
    sid = create_mocap_session(conn)
    first, second = create_capture(conn, sid), create_capture(conn, sid)
    plan = {"id": capture_plans.plan_id(capture_plans.parse_yaml(PAIRS)), **capture_plans.parse_yaml(PAIRS)}
    assert capture_plans.capture_plan(conn, first) is None  # a capture has no plan until one is chosen
    for capture in (first, second):
        capture_plans.set_capture_plan(conn, capture, plan)
    conn.commit()
    assert capture_plans.capture_plan(conn, first)["id"] == plan["id"]
    assert len(capture_plans.list_plans(conn)) == 1  # one session copy for both captures

    def press(capture: str, topic: str | None, plan_id: str | None = plan["id"]) -> dict:
        return add_bookmark(conn, capture, PRESSED, plan_id=plan_id if topic else None, topic_id=topic)

    press(first, "katate-dori")
    press(first, "katate-dori")  # pressed again: still one done topic
    undone = press(first, "kote-gaeshi")
    update_bookmark(conn, undone["id"], delete=True)
    press(first, None)
    press(second, "free-grips")
    assert capture_plans.topics_done(conn, first) == {"katate-dori"}
    assert capture_plans.topics_done(conn, second) == {"free-grips"}

    # Another plan for the first capture: presses made under the old one no longer count.
    beacon = next(p for p in capture_plans.shipped_plans() if p["name"] == "Wand extrinsics (beacon)")
    capture_plans.set_capture_plan(conn, first, beacon)
    assert capture_plans.topics_done(conn, first) == set()
    capture_plans.set_capture_plan(conn, first, None)
    assert capture_plans.capture_plan(conn, first) is None
    with pytest.raises(KeyError):
        capture_plans.set_capture_plan(conn, "no-such-capture", plan)
    with pytest.raises(ValueError, match="does not match"):
        capture_plans.copy_plan({**plan, "name": "renamed"}, conn)
    conn.close()


def test_older_databases_gain_the_plan_tables_and_columns(tmp_path: Path) -> None:
    session = create_session(tmp_path / "s105.db")
    session.executescript(
        "DROP TABLE capture_plans; ALTER TABLE captures DROP COLUMN plan_id; "
        "ALTER TABLE capture_bookmarks DROP COLUMN plan_id; ALTER TABLE capture_bookmarks DROP COLUMN topic_id; "
        "PRAGMA user_version = 105;")
    session.close()
    session = open_session(tmp_path / "s105.db")
    assert get_schema_version(session) == SESSION_SCHEMA_VERSION
    assert {"plan_id"} <= {r[1] for r in session.execute("PRAGMA table_info(captures)")}
    assert {"plan_id", "topic_id"} <= {r[1] for r in session.execute("PRAGMA table_info(capture_bookmarks)")}
    assert session.execute("SELECT COUNT(*) FROM capture_plans").fetchone()[0] == 0
    session.close()

    registry = create_registry(tmp_path / "r30.db")
    registry.executescript("DROP TABLE capture_plans; PRAGMA user_version = 30;")
    registry.close()
    registry = open_registry(tmp_path / "r30.db")
    assert get_schema_version(registry) == REGISTRY_SCHEMA_VERSION
    assert registry.execute("SELECT COUNT(*) FROM capture_plans").fetchone()[0] == 0
    registry.close()


def test_plan_cli_imports_lists_and_chooses(tmp_path: Path) -> None:
    create_registry(tmp_path / "r.db").close()
    conn = create_session(tmp_path / "s.db")
    capture = create_capture(conn, create_mocap_session(conn))
    conn.close()
    (tmp_path / "pairs.yaml").write_text(PAIRS, encoding="utf-8")
    runner = CliRunner()

    def run(*args: str):
        return runner.invoke(main, ["--registry", str(tmp_path / "r.db"), *args], catch_exceptions=False)

    imported = run("plan", "import", str(tmp_path / "pairs.yaml"))
    assert imported.exit_code == 0, imported.output
    pid = imported.output.split("plan_id: ")[1].strip()
    listed = run("plan", "list")
    assert "Aikido pairs" in listed.output and "Person calibration" in listed.output  # shipped ones added on first use
    shown = run("plan", "show", "Aikido pairs")
    assert "katate-dori" in shown.output and "4 per side" in shown.output
    session = ["--session", str(tmp_path / "s.db")]
    chosen = run(*session, "plan", "choose", capture[:8], pid[:10])
    assert chosen.exit_code == 0 and "plan Aikido pairs" in chosen.output
    assert "Aikido pairs" in run(*session, "plan", "list").output
    shipped = run(*session, "plan", "choose", capture, "Wand extrinsics (beacon)")
    assert shipped.exit_code == 0, shipped.output
    conn = open_session(tmp_path / "s.db")
    assert capture_plans.capture_plan(conn, capture)["name"] == "Wand extrinsics (beacon)"
    conn.close()
    assert "no plan" in run(*session, "plan", "choose", capture, "none").output
    assert run(*session, "plan", "choose", capture, "nothing-like-it").exit_code != 0
    (tmp_path / "bad.yaml").write_text("name: x\nkind: shot_list\ntopics: []\n", encoding="utf-8")
    bad = run("plan", "import", str(tmp_path / "bad.yaml"))
    assert bad.exit_code != 0 and "no topics" in bad.output
