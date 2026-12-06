# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Marker placement sets: the composed skeleton, import and export, and saving from a dot review."""

import json

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session
from posetrak.db.manage_skeleton import import_skeleton_str
from posetrak.markers import fit, placements
from posetrak.markers.autolabel import SlotPlacement
from posetrak.markers.review import Proposal, load_proposals
from tests.db.deletion_session import row
from tests.markers.test_refit import TRUE, Data, edits, refitter
from tools.build_dot_augmented_skeleton import build_dot_augmented_skeleton

BASE = yaml.safe_dump({
    "name": "base",
    "joints": [{"name": "bone", "type": "root", "parent": None, "offset": [0, 0, 0]}],
    "input_tracks": [{"id": "pose", "type": "labeled_points"}],
    "markers": [{"name": "nose", "parent": "bone", "offset": [0, 0, 1], "track": "pose"}],
}, sort_keys=False)

OBJECT = yaml.safe_dump({
    "name": "stick",
    "joints": [{"name": "bone", "type": "root", "parent": None, "offset": [0, 0, 0]}],
    "input_tracks": [{"id": "prop_dots", "type": "unlabeled_points"}],
    "markers": [{"name": "p", "parent": "bone", "offset": [0, 0, 1], "track": "prop_dots"}],
}, sort_keys=False)

FILE = {
    "module": "worn", "requires_joints": ["bone"], "calibration": {},
    "markers": [
        {"name": "p", "parent_joint": "bone", "offset": [0.1, 0.05, 0.0], "normal": [1.0, 0.0, 0.0],
         "confidence": "high", "n_samples": 700, "spread_mm": 4.5, "runner_up": "q"},
        {"name": "q", "parent_joint": "bone", "offset": [-0.1, 0.0, 0.35], "locked": True},
        {"name": "guess", "parent_joint": "bone", "offset": [0.0, 0.2, 0.0], "confidence": "nominal"},
        {"name": "bad", "parent_joint": "bone", "offset": [0.0, 0.3, 0.0], "review": "rejected"},
    ],
}


@pytest.fixture
def session(tmp_path):
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")                # the rows below name only what the tests read
    row(conn, "mocap_sessions", id="s", recorded_at="2026-01-01")
    row(conn, "captures", id="capture", session_id="s", capture_number=1)
    row(conn, "capture_persons", id="person", capture_id="capture", name="Ann")
    row(conn, "marker_body_definitions", id="body", name="stick")
    row(conn, "capture_objects", id="thing", capture_id="capture", name="stick", marker_body_definition_id="body")
    conn.commit()
    base = import_skeleton_str(conn, BASE, name="base")
    yield conn, base, tmp_path / "session.db"
    conn.close()


def markers_of(conn, skeleton_id):
    text = conn.execute("SELECT yaml_content FROM skeletons WHERE id=?", (skeleton_id,)).fetchone()[0]
    return yaml.safe_load(text)["markers"]


def test_an_imported_set_composes_the_skeleton_of_its_usable_rows(session):
    conn, base, _ = session
    set_id = placements.import_attachment(conn, yaml.safe_dump(FILE), "person", base)
    head, rows = placements.load_set(conn, set_id)
    assert (head.origin, head.name, head.base_skeleton_id) == ("import", "worn", base)
    assert [(r.marker_name, r.source, r.locked) for r in rows] == [
        ("p", "imported", False), ("q", "imported", True), ("guess", "nominal", False), ("bad", "imported", False)]
    usable = {**FILE, "markers": FILE["markers"][:2]}
    assert markers_of(conn, head.skeleton_id) == yaml.safe_load(build_dot_augmented_skeleton(BASE, usable))["markers"]
    assert placements.base_of(conn, head.skeleton_id, "person") == base
    assert placements.same_bones(conn, head.skeleton_id, base) and placements.newest_set(conn, "person") == set_id

    again = placements.import_attachment(conn, placements.export_attachment(conn, set_id), "person", base,
                                         parent_id=set_id)
    assert placements.load_set(conn, again)[1] == rows
    assert placements.load_set(conn, again)[0].skeleton_id == head.skeleton_id
    assert placements.newest_set(conn, "person") == again


def test_the_dots_of_an_object_are_replaced_by_its_rows(session):
    conn, _, _ = session
    base = import_skeleton_str(conn, OBJECT, name="stick")
    set_id = placements.import_attachment(conn, yaml.safe_dump(FILE), "thing", base, drop=("q",))
    found = markers_of(conn, placements.load_set(conn, set_id)[0].skeleton_id)
    assert [(m["name"], m["offset"], m["track"]) for m in found] == [("p", [0.1, 0.05, 0.0], "prop_dots")]
    with pytest.raises(ValueError, match="already has a marker named 'p'"):
        placements.import_attachment(conn, yaml.safe_dump(FILE), "person", base)


def test_import_and_export_from_the_command_line(session, tmp_path):
    conn, base, path = session
    conn.close()
    file = tmp_path / "worn.yaml"
    file.write_text(yaml.safe_dump(FILE), encoding="utf-8")
    run = lambda *args: CliRunner().invoke(main, ["--session", str(path), "--json", "markers", *args],
                                           catch_exceptions=False)
    made = run("import", str(file), "--subject", "Ann", "--base-skeleton", "base", "--name", "first", "--drop", "bad")
    assert made.exit_code == 0, made.output
    record = json.loads(made.output)
    assert (record["markers"], record["in_skeleton"]) == (3, 2)
    out = run("export", "first")
    assert out.exit_code == 0 and [m["name"] for m in yaml.safe_load(out.output)["markers"]] == ["p", "q", "guess"]


def test_rows_after_a_refit_keep_judgements_and_say_how_far_a_locked_slot_is_off():
    before = {"p": placements.Row("p", "bone", tuple(TRUE["p"] + 0.01), review="accepted", marker_type="flat"),
              "q": placements.Row("q", "bone", tuple(TRUE["q"]), review="rejected"),
              "z": placements.Row("z", "bone", (0.0, 0.0, 0.0))}
    saved = {"p": SlotPlacement("p", "bone", TRUE["p"] + 0.01, None)}
    decided = edits(("a", 1, "p"), ("b", 1, "p"), ("a", 2, "q"), ("b", 2, "q"))
    p, q, z = fit.rows_after(refitter(saved=saved).run(decided), before, ["p", "q", "z"])
    assert (p.source, p.review, p.marker_type) == ("fitted", None, "flat") and np.allclose(p.offset, TRUE["p"])
    assert (q.source, q.review) == ("fitted", "rejected") and z == before["z"]
    p = fit.rows_after(refitter(saved=saved, locked=frozenset("p")).run(decided), before, ["p"])[0]
    assert p.offset == before["p"].offset and p.review == "accepted"
    assert p.locked_disagreement_m == pytest.approx(0.01 * np.sqrt(3), abs=1e-6)


def test_saving_from_a_review_writes_a_set_and_keeps_what_is_unsettled(session):
    conn, base, _ = session
    row(conn, "tracking_runs", id="pose", skeleton_id=base, status="complete")
    row(conn, "tracking_run_persons", run_id="pose", person_id=0, skeleton_id=base, subject_id="person")
    conn.commit()
    data = Data()
    data.conn, data.subject_id, data.rows = conn, "person", {}
    data._placements = lambda: ({"p": "bone", "q": "bone"}, {}, frozenset())
    data.pose_run = lambda: "pose"
    result = refitter().run(edits(("a", 1, "p"), ("b", 1, "p")))
    result.proposals = {("a", i): Proposal("a", i, 0, 99, "q", 1.0, 1.0, "alone", "high") for i in (1, 2)}
    data.apply_refit(result, held=("a", 2))

    set_id, proposal_set = data.save_refit(("a", 2))

    head, rows = placements.load_set(conn, set_id)
    assert (head.origin, head.subject_id, head.pose_run_id, head.base_skeleton_id) == ("review", "person", "pose", base)
    assert [(r.marker_name, r.source) for r in rows] == [("p", "fitted")]
    assert [m["name"] for m in markers_of(conn, head.skeleton_id)] == ["nose", "p"]
    assert conn.execute("SELECT count(*) FROM marker_fit_inputs WHERE set_id=?", (set_id,)).fetchone()[0] == 2
    stored = {(p.camera_id, p.tracklet_id): p for p in load_proposals(conn, "d", proposal_set)}
    assert [(p.slot, p.unsettled_previous_slot) for p in stored.values()] == [("q", "p"), ("q", "p")]

    opened = Data()                                          # a review opened on what was saved
    opened.stored, opened.in_score_range = stored, lambda t, part: False
    for key, p in stored.items():
        opened.tracklets["a"][key[1]].proposal = p
    opened.changed = opened._saved_changes()
    assert [(k[1], c.previous, c.new, s) for k, c, s in opened.changes()] == [(1, "p", "q", None), (2, "p", "q", None)]
    opened.drop_refit()
    assert len(opened.changes()) == 2
    assert opened.revert(opened.tracklets["a"][1], (0, 99))
    assert [s for _, _, s in opened.changes()] == ["reverted", None]


def _fitted_set(conn, base):
    rows = [placements.Row("p", "bone", (0.1, 0.0, 0.0), source="fitted", fit_method="window"),
            placements.Row("q", "bone", (0.0, 0.1, 0.0), source="fitted", fit_method="window")]
    set_id = placements.write_set(conn, "person", "calibrate", base, rows, name="cal")
    conn.execute("INSERT INTO marker_unplaced_clusters VALUES (?,?,?,?,?,?,?,?)", (set_id, 0, "bone", 0.0, 0.0, 0.2, 90, 2))
    conn.commit()
    return set_id


def test_an_edit_writes_a_new_set_and_never_changes_the_old_one(session):
    conn, base, _ = session
    first = _fitted_set(conn, base)
    second = placements.edit_set(conn, first, accept=("p",), reject=("q",), offsets={"p": (0.2, 0.0, 0.0)},
                                 add={"r": 0})
    head, rows = placements.load_set(conn, second)
    by_name = {r.marker_name: r for r in rows}
    assert (head.origin, head.parent_id) == ("edit", first)
    assert by_name["p"].offset == (0.2, 0.0, 0.0) and by_name["p"].locked and by_name["p"].source == "manual"
    assert by_name["p"].review is None                       # moving a slot undoes its judgement
    assert by_name["q"].review == "rejected"
    assert by_name["r"].offset == (0.0, 0.0, 0.2) and by_name["r"].locked
    assert [r.review for r in placements.load_set(conn, first)[1]] == [None, None]
    with pytest.raises(ValueError, match="no slot"):
        placements.edit_set(conn, first, lock=("nope",))
    with pytest.raises(ValueError, match="already has"):
        placements.edit_set(conn, first, add={"p": 0})


def test_use_makes_the_composed_skeleton_the_default_and_returns_the_previous_one(session):
    conn, base, _ = session
    conn.execute("UPDATE capture_persons SET default_skeleton_id=? WHERE id='person'", (base,))
    set_id = _fitted_set(conn, base)
    assert placements.use_set(conn, set_id) == base
    assert conn.execute("SELECT default_skeleton_id FROM capture_persons").fetchone()[0] == \
        placements.load_set(conn, set_id)[0].skeleton_id


def test_the_command_line_lists_shows_edits_and_uses_sets(session):
    conn, base, path = session
    set_id = _fitted_set(conn, base)
    conn.close()
    run = lambda *a: CliRunner().invoke(main, ["--session", str(path), "markers", *a], catch_exceptions=False)
    assert set_id[:8] in run("sets", "--subject", "Ann").output
    shown = run("show", set_id).output
    assert "unplaced clusters" in shown and "q" in shown
    edited = run("edit", set_id, "--lock", "p", "--offset", "q=0.01,0.02,0.03", "--add", "r=cluster:0")
    assert edited.exit_code == 0, edited.output
    assert run("edit", set_id, "--add", "r=cluster:9").exit_code != 0
    assert run("use", set_id).exit_code == 0
