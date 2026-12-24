# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Each camera is timed once, and the capture's timing is put together from the stored cameras."""

from dataclasses import replace
import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

from posetrak.analysis import wand_capture
from posetrak.analysis import wand_demonstrator as service
from posetrak.cli.main import main
from posetrak.db.camera_timings import check_moment, choose, quick_checks, read_cameras
from posetrak.db.capture_db import import_capture_db, open_capture_db, write_capture_db
from posetrak.db.capture_json import copy_timing
from posetrak.db.db import create_session, open_session
from posetrak.db.folder_writer import write_folder
from posetrak.db.sync_repository import same_timing
from posetrak.db.trial_sync import (
    create_pinned_trial, set_trial_effective_config, trial_effective_config, trial_timing, trial_work_timings,
)
from posetrak.db import wand_analysis
from posetrak.db.wand_analysis import (
    stored_timings, list_wand_videos, load_wand_analysis, renew_selection, select_ready_timing, select_wand_candidate, selected_wand_config_id,
    wand_qualification,
)
from posetrak.sync.wand_qualification import selects_itself

from .test_wand_analysis import seed, write_bundle
from .wand_fixture import decoder, make_interval_bundle

NAMES = "abcdefgh"


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Make a session of *count* cameras; ``run(count)`` analyses the first of them."""
    monkeypatch.setattr(service, "_decoder_required", lambda: None)
    monkeypatch.setattr(service, "_validation", lambda src, dst, cancelled: shutil.copytree(src, dst))
    monkeypatch.setattr(service, "quick_problem", lambda path, options: None)

    class Rig:
        fail = set()

        def __init__(self):
            self.calls = []

        def make(self, count, **bundle):
            media = tmp_path / "media"
            media.mkdir()
            c, q, r, a = make_interval_bundle(media, rejected=(), count=count, **bundle)
            self.bundle = tmp_path / "decoded"
            write_bundle(self.bundle, c, q, r, a)
            self.db = tmp_path / "session.db"
            self.conn = create_session(self.db)
            seed(self.conn, c, q, r, a)
            self.target = q["target"]
            monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture",
                                lambda *args, **kw: decoder(self.bundle, self.calls, self.fail)(*args, **kw))
            return self

        def run(self, videos, name=None, select=True, quick=False, **kwargs):
            chosen = [v for v in list_wand_videos(self.conn, "capture") if v.video_id in videos.split()]
            request, sources = service.capture_inputs(
                "capture", chosen, self.target, dict(quick=True) if quick else {})
            result = service.analyze(self.conn, "capture", request=request, sources=sources, **kwargs,
                                     output=tmp_path / "runs" / (name or f"run{len(list(tmp_path.glob('runs/run*')))}"))
            self.conn.commit()
            key = result["sync_config_id"]
            if select:
                select_ready_timing(self.conn, "capture", key, wand_qualification(self.conn, key).bundle,
                                    selected_by="daemon")
                self.conn.commit()
            return result

        def clocks(self, config):
            return dict(self.conn.execute(
                "SELECT shot_video_id,payload_json FROM sync_clock_models WHERE sync_config_id=?", (config,)))

        def options(self, config):
            load_wand_analysis(self.conn, config)
            bundle = Path(wand_qualification(self.conn, config).bundle)
            return json.loads((bundle / "request.json").read_text(encoding="utf-8"))["options"]

        def modes(self, config):
            """``"quick"`` or ``"whole"`` of each camera of a timing."""
            record = wand_qualification(self.conn, config)
            return {c: "quick" if c in record.quick else "whole" for c in record.camera_levels}

        def selected(self):
            return selected_wand_config_id(self.conn, "capture")

    made = Rig()
    yield made
    made.conn.close()


def test_a_late_camera_is_the_only_one_read_and_the_other_clocks_stay(rig):
    rig.make(5)
    first = rig.run("v0 v1 v2")
    assert sorted(rig.calls) == ["v0", "v1", "v2"] and first["qualification"]["status"] == "ready"
    rig.calls.clear()
    second = rig.run("v0 v1 v2 v3")
    assert rig.calls == ["v3"]
    third = rig.run("v0 v1 v2 v3 v4")
    assert rig.calls == ["v3", "v4"] and rig.selected() == third["sync_config_id"]

    before, after = rig.clocks(first["sync_config_id"]), rig.clocks(third["sync_config_id"])
    assert len(after) == 5 and before.items() <= after.items()
    # The earlier versions stay, and are the same timing.
    assert len({first["sync_config_id"], second["sync_config_id"], third["sync_config_id"]}) == 3
    load_wand_analysis(rig.conn, first["sync_config_id"])
    assert same_timing(rig.conn, first["sync_config_id"], third["sync_config_id"])
    assert rig.conn.execute("SELECT COUNT(*) FROM camera_timings").fetchone()[0] == 5

    # Read all at once elsewhere, the timing is the very same.
    rig.conn.execute("DELETE FROM camera_timings")
    shutil.rmtree(rig.db.parent / "runs" / "cameras")
    whole = read_cameras(rig.bundle)
    combined, left_out = choose(whole, "capture")
    assert not left_out and [c.video["domains"] for c in combined.cameras] == [c.video["domains"] for c in whole]


def test_one_camera_is_timed_but_selects_nothing(rig):
    result = rig.make(2).run("v0")
    assert result["qualification"]["status"] == "needs-attention" and rig.selected() is None
    assert result["cameras"]["camera0"]["level"] == "fine"
    second = rig.run("v0 v1")
    assert rig.calls == ["v0", "v1"]
    assert second["qualification"]["status"] == "ready" and rig.selected() == second["sync_config_id"]


def test_two_cameras_without_a_shared_moment_are_ready_with_a_note(rig):
    result = rig.make(2, shift={"v1": 4.5}).run("v0 v1")
    assert result["qualification"] == dict(status="partial", reasons=["not_compared"])
    assert rig.selected() == result["sync_config_id"]


def test_two_cameras_that_disagree_need_a_look(rig):
    result = rig.make(2, contradicted=["v1"]).run("v0 v1")
    assert result["qualification"]["status"] == "needs-attention" and not result["left_out"]
    assert set(result["cameras"]) == {"camera0", "camera1"} and rig.selected() is None


@pytest.mark.parametrize("bad,why", [
    (dict(contradicted=["v3"]), "does not agree with its clock"),
    (dict(shift={"v3": 252.0}), "its video starts 4 min 12 s after the others, so it is of another capture"),
    (dict(shift={"v3": 5.0}), "too little check footage"),
])
def test_a_camera_that_does_not_fit_is_left_out_and_named(rig, bad, why):
    first = rig.make(4, **bad).run("v0 v1 v2")
    result = rig.run("v0 v1 v2 v3")
    assert list(result["left_out"]) == ["camera3"] and why in result["left_out"]["camera3"]
    assert result["sync_config_id"] == first["sync_config_id"] == rig.selected()
    assert rig.conn.execute("SELECT COUNT(*) FROM camera_timings WHERE video_id='v3'").fetchone()[0] == 1


def test_the_logged_start_tells_a_camera_of_another_take(rig):
    rig.make(3)
    for i, start in enumerate(["10:00:00", "10:00:01", "10:03:00"]):
        rig.conn.execute(
            "INSERT INTO capture_events (capture_id,camera_instance_id,start_cmd_ts,start_ack_ts,confidence,status) "
            "VALUES ('capture',?,?,?,'commanded','ok')",
            (f"camera{i}", f"2026-01-01T{start}+00:00", f"2026-01-01T{start}+00:00"))
    result = rig.run("v0 v1 v2")
    assert list(result["left_out"]) == ["camera2"] and "2 min 59 s before the time logged" in result["left_out"]["camera2"]


def test_a_failed_camera_is_tried_twice_and_the_others_are_not_read_again(rig):
    rig.make(3)
    rig.fail = {"v2"}
    result = rig.run("v0 v1 v2")
    assert sorted(rig.calls) == ["v0", "v1", "v2", "v2"]
    assert result["failed"] == ["camera2"] and "no LEDs found" in result["left_out"]["camera2"]
    assert result["qualification"]["status"] == "ready"
    rig.calls.clear()
    rig.fail = set()
    again = rig.run("v0 v1 v2")
    assert rig.calls == ["v2"] and not again["left_out"] and len(again["cameras"]) == 3


def test_a_stopped_analysis_goes_on_and_a_damaged_camera_is_read_again(rig, monkeypatch):
    rig.make(3)
    decode = decoder(rig.bundle, rig.calls)

    def stop(request, **kw):
        if request["videos"][0]["video_id"] == "v2":
            raise InterruptedError("stopped")
        decode(request, **kw)

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", stop)
    chosen = list_wand_videos(rig.conn, "capture")
    request, sources = service.capture_inputs("capture", chosen, rig.target, {})
    with pytest.raises(InterruptedError):
        service.analyze(rig.conn, "capture", request=request, sources=sources, workers=1,
                        output=rig.db.parent / "runs" / "stopped")
    rig.conn.rollback()
    assert rig.calls == ["v0", "v1"]
    # One of the two finished files is cut short, as when the computer lost power.
    row = rig.conn.execute("SELECT bundle FROM camera_timings WHERE video_id='v1'").fetchone()
    victim = service.Path(row[0]) / "video-000/evidence.npz"
    victim.write_bytes(victim.read_bytes()[:50])
    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", decode)
    result = rig.run("v0 v1 v2")
    assert sorted(rig.calls[2:]) == ["v1", "v2"] and result["qualification"]["status"] == "ready"


def test_a_change_of_what_a_camera_was_timed_with_adds_another_timing(rig):
    first = rig.make(3).run("v0 v1 v2")["sync_config_id"]
    before = rig.conn.execute("SELECT * FROM camera_timings ORDER BY id").fetchall()
    rig.target = dict(rig.target, provenance="measured again")
    rig.calls.clear()
    second = rig.run("v0 v1 v2")["sync_config_id"]
    assert sorted(rig.calls) == ["v0", "v1", "v2"] and rig.selected() == second != first
    after = rig.conn.execute("SELECT * FROM camera_timings ORDER BY id").fetchall()
    assert len(after) == 6 and all(row in after for row in before)


def test_a_newer_version_replaces_an_automatic_selection_but_not_a_persons(rig):
    rig.make(4)
    first = rig.run("v0 v1")["sync_config_id"]
    second = rig.run("v0 v1 v2")["sync_config_id"]
    assert rig.selected() == second != first
    select_wand_candidate(rig.conn, "capture", first, wand_qualification(rig.conn, first).bundle)
    rig.run("v0 v1 v2 v3")
    assert rig.selected() == first
    # An older version never takes the place of a newer one.
    rig.conn.execute("UPDATE capture_sync_selections SET selected_by='daemon', sync_config_id=?", (second,))
    assert not select_ready_timing(rig.conn, "capture", first, wand_qualification(rig.conn, first).bundle,
                                   selected_by="daemon")


def test_trials_and_runs_on_versions_of_one_timing_ask_nothing(rig):
    rig.make(3)
    first = rig.run("v0 v1")["sync_config_id"]
    timing = {f"v{i}": None for i in range(2)}
    from posetrak.db import trial_sync
    original, trial_sync.check_trial_range = trial_sync.check_trial_range, lambda *a: None
    try:
        automatic = create_pinned_trial(rig.conn, "capture", "a", 1.0, 2.0, first, None, timing)
        manual = create_pinned_trial(rig.conn, "capture", "m", 1.0, 2.0, first, "wanted this one", timing)
    finally:
        trial_sync.check_trial_range = original
    second = rig.run("v0 v1 v2")["sync_config_id"]
    assert trial_effective_config(rig.conn, automatic) == second
    assert trial_effective_config(rig.conn, manual) == first
    assert [r[0] for r in rig.conn.execute("SELECT selected_by FROM trial_sync_config_history ORDER BY set_at")] == [
        "automatic", "manual"]
    set_trial_effective_config(rig.conn, manual, first)  # still a version of the capture's selection

    rig.conn.execute("INSERT INTO trials (id,capture_id,name,time_start_s,time_end_s) VALUES ('t','capture','t',1,2)")
    for run, config in (("r1", first), ("r2", second)):
        rig.conn.execute(
            "INSERT INTO detection_runs (id,shot_id,sync_config_id,trial_id,status,detector_type,config_json,created_at,"
            "name,time_start_s,time_end_s,detector_model,pose_model) "
            "VALUES (?,'capture',?,'t','complete','aruco',?,?,?,1,2,'aruco','none')",
            (run, config, json.dumps({"dot_detection": {}}), run, run))
    assert trial_work_timings(rig.conn, "t") == {second: ["r1", "r2"]} and trial_timing(rig.conn, "t") == second
    from posetrak.markers.coverage import dot_candidates
    assert {c.id for c in dot_candidates(rig.conn, "capture", second)} == {"r1", "r2"}


def test_the_command_line_times_one_camera_and_lists_them_all(rig, tmp_path, monkeypatch):
    rig.make(3)
    target = tmp_path / "target.json"
    target.write_text(json.dumps(dict(target=rig.target)), encoding="utf-8")
    monkeypatch.setattr(service, "is_static", lambda target: False)

    def sync(*args):
        done = CliRunner().invoke(main, ["--session", str(rig.db), "sync", *args, "--capture", "capture"])
        assert done.exit_code == 0, (done.output, done.exception)
        return done.output

    analyze = ("analyze", "--target", str(target), "--check-windows", "8")
    labels = dict(rig.conn.execute("SELECT id,label FROM camera_instances"))
    sync(*analyze, "--camera", labels["camera0"], "--camera", labels["camera2"], "--output", str(tmp_path / "a/1"))
    assert sorted(rig.calls) == ["v0", "v2"]
    shown = sync("show")
    assert f"camera {labels['camera1']}: not timed" in shown and f"camera {labels['camera0']}: timed 20" in shown
    out = sync(*analyze, "--camera", labels["camera1"], "--output", str(tmp_path / "a/2"))
    assert sorted(rig.calls) == ["v0", "v1", "v2"] and "Timing 3 camera(s)" in out
    assert "not timed" not in sync("show")
    sync(*analyze, "--output", str(tmp_path / "a/3"))
    assert len(rig.calls) == 3


def test_finished_cameras_move_with_the_capture_folder(rig, tmp_path):
    """Also one that is in no timing of the capture."""
    rig.make(4, contradicted=["v3"]).run("v0 v1 v2 v3")
    folder = tmp_path / "capture-001"
    folder.mkdir()
    copy_timing(rig.conn, "capture", folder)
    assert len(list((folder / "timing").iterdir())) == 2
    write_capture_db(rig.conn, "capture", folder)
    pc = create_session(tmp_path / "pc.db")
    pc.execute("INSERT INTO mocap_sessions (id,recorded_at) VALUES ('here','t')")
    import_capture_db(pc, folder, "here")
    pc.commit()
    shutil.rmtree(tmp_path / "runs")
    rig.conn.close()
    rig.conn, rig.calls = pc, []
    assert rig.selected()
    result = rig.run("v0 v1 v2 v3", "on-pc")
    assert rig.calls == [] and list(result["left_out"]) == ["camera3"]


def test_an_export_has_each_stored_camera(rig, tmp_path, monkeypatch):
    """Also the cameras of a stopped analysis, which are in no timing of the capture."""
    rig.make(3)
    folder = tmp_path / "capture-001"
    folder.mkdir()

    def in_folder():
        with open_capture_db(folder) as conn:
            return dict(conn.execute("SELECT video_id, bundle FROM camera_timings"))

    write_folder(rig.conn, "capture", folder)
    assert in_folder() == {}

    decode = decoder(rig.bundle, rig.calls)

    def stop(request, **kw):
        if request["videos"][0]["video_id"] == "v2":
            raise InterruptedError("stopped")
        decode(request, **kw)

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", stop)
    request, sources = service.capture_inputs("capture", list_wand_videos(rig.conn, "capture"), rig.target, {})
    with pytest.raises(InterruptedError):
        service.analyze(rig.conn, "capture", request=request, sources=sources, workers=1,
                        output=tmp_path / "runs" / "stopped")
    rig.conn.commit()
    write_folder(rig.conn, "capture", folder)
    assert set(in_folder()) == {"v0", "v1"}
    assert all(read_cameras(folder / bundle)[0].video_id == video for video, bundle in in_folder().items())


def test_an_older_session_gets_the_table_and_who_chose_each_trials_timing(rig):
    rig.make(2)
    conn = rig.conn
    conn.executescript(
        "DROP TABLE camera_timings; ALTER TABLE trial_sync_config_history DROP COLUMN selected_by;"
        "INSERT INTO sync_configs(id,shot_id) VALUES ('c','capture');"
        "INSERT INTO trials(id,capture_id,name,time_start_s,time_end_s) VALUES ('t','capture','t',0,1);"
        "INSERT INTO trial_sync_config_history VALUES ('h1','t','c','1','Pinned at the trial''s first run');"
        "INSERT INTO trial_sync_config_history VALUES ('h2','t','c','2','the better one');"
        "INSERT INTO trial_sync_config_history VALUES ('h3','t','c','3',NULL);"
        "PRAGMA user_version = 108;")
    conn.close()
    rig.conn = open_session(rig.db)
    assert [r[0] for r in rig.conn.execute("SELECT selected_by FROM trial_sync_config_history ORDER BY id")] == [
        "automatic", "manual", "manual"]
    assert rig.conn.execute("SELECT COUNT(*) FROM camera_timings").fetchone()[0] == 0


@pytest.mark.parametrize("status,reasons,levels,by_itself", [
    ("ready", [], {}, True),
    ("needs-attention", ["not_compared"], {}, False),
    ("partial", ["not_compared"], dict(a="fine", b="fine"), True),
    ("partial", ["b:coarse_timing"], dict(a="fine", b="coarse"), True),
    ("partial", ["b:domain0:insufficient_calibration", "b:none_timing"], dict(a="fine", b="none"), True),
    ("partial", ["a:domain0:local_rejection"], dict(a="fine", b="fine"), False),
])
def test_what_is_selected_without_asking(status, reasons, levels, by_itself):
    assert selects_itself(dict(status=status, reasons=reasons, camera_levels=levels)) is by_itself


def test_a_whole_timing_takes_the_place_of_a_quick_one_and_stays(rig, monkeypatch):
    rig.make(3)
    first = rig.run("v0 v1 v2", quick=True)["sync_config_id"]
    assert rig.selected() == first and rig.modes(first) == dict.fromkeys(("camera0", "camera1", "camera2"), "quick")
    assert stored_timings(rig.conn, "capture")[0].words == "Ready · quick · 3 of 3 cameras"
    assert "quick" in rig.options(first)

    rig.calls.clear()
    second = rig.run("v0 v1 v2", select=False, keep={"v0", "v2"})["sync_config_id"]
    assert rig.calls == ["v1"] and rig.modes(second) == dict(camera0="quick", camera1="whole", camera2="quick")
    assert "quick" not in rig.options(second)
    assert renew_selection(rig.conn, "capture", second) and rig.selected() == second
    assert dict(rig.conn.execute("SELECT mode,COUNT(*) FROM camera_timings GROUP BY mode")) == dict(quick=3, whole=1)

    # Asked for a quick timing again, the camera timed whole keeps its own, and no quick one replaces it.
    third = rig.run("v0 v1 v2", quick=True)["sync_config_id"]
    assert rig.calls == ["v1"] and rig.modes(third)["camera1"] == "whole"
    assert not renew_selection(rig.conn, "capture", first) and rig.selected() != first

    # Also when the older timing's record says nothing of its cameras.
    with monkeypatch.context() as patch:
        plain = wand_analysis.wand_qualification
        patch.setattr(wand_analysis, "wand_qualification", lambda conn, key: replace(
            plain(conn, key), quick=frozenset(), camera_levels=None) if key == first else plain(conn, key))
        assert not wand_analysis._supersedes(rig.conn, "capture", third, first)

    whole = rig.run("v0 v1 v2")["sync_config_id"]
    assert sorted(rig.calls) == ["v0", "v1", "v2"]
    assert set(rig.modes(whole).values()) == {"whole"} and rig.selected() == whole
    assert stored_timings(rig.conn, "capture")[-1].words == "Ready · 3 of 3 cameras"


def test_a_persons_selection_and_a_missing_one_stay(rig):
    rig.make(3)
    first = rig.run("v0 v1 v2", quick=True, select=False)["sync_config_id"]
    assert not renew_selection(rig.conn, "capture", first) and rig.selected() is None
    select_wand_candidate(rig.conn, "capture", first, wand_qualification(rig.conn, first).bundle)
    second = rig.run("v0 v1 v2")["sync_config_id"]
    assert not renew_selection(rig.conn, "capture", second) and rig.selected() == first


def test_a_camera_is_read_again_only_when_asked(rig):
    rig.make(3)
    rig.run("v0 v1 v2", quick=True)
    rig.calls.clear()
    rig.run("v0 v1 v2", quick=True)
    assert rig.calls == []
    again = rig.run("v0 v1 v2", quick=True, again={"v1"})
    assert rig.calls == ["v1"] and again["qualification"]["status"] == "ready"
    # The same result is the same timing, now with the files just made.
    bundles = dict(rig.conn.execute("SELECT video_id,bundle FROM camera_timings"))
    assert len(bundles) == 3 and "run2" in bundles["v1"] and "run2" not in bundles["v0"]


def test_a_video_that_cannot_be_read_quickly_is_read_whole(rig, monkeypatch):
    rig.make(3)
    monkeypatch.setattr(service, "quick_problem", lambda path, options: "it is 20 s long" if "v1" in str(path) else None)
    notes = []
    config = rig.run("v0 v1 v2", quick=True, progress=notes.append)["sync_config_id"]
    assert rig.modes(config) == dict(camera0="quick", camera1="whole", camera2="quick")
    assert [n["message"] for n in notes if n["stage"] == "whole_instead"] == ["read whole: it is 20 s long"]


@pytest.mark.parametrize("stopped_at", ["v0", "v1", "v2"])
def test_an_interrupted_quick_analysis_continues_with_the_cameras_left(rig, monkeypatch, stopped_at):
    rig.make(3)
    decode = decoder(rig.bundle, rig.calls)
    stops = [stopped_at]

    def stop(request, **kw):
        if request["videos"][0]["video_id"] in stops:
            raise InterruptedError("stopped")
        decode(request, **kw)

    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", stop)
    with pytest.raises(InterruptedError):
        rig.run("v0 v1 v2", "stopped", quick=True, workers=1)
    rig.conn.commit()
    stored = {v for v, in rig.conn.execute("SELECT video_id FROM camera_timings")}
    assert stored <= set(rig.calls) and stopped_at not in stored and rig.selected() is None
    stops.clear()
    config = rig.run("v0 v1 v2", "continued", quick=True)["sync_config_id"]
    assert sorted(rig.calls) == ["v0", "v1", "v2"] and rig.selected() == config


def test_an_analysis_stopped_while_checking_the_clocks_reads_nothing_twice(rig, monkeypatch):
    rig.make(3)
    check = service._validation

    def stop(*args):
        raise InterruptedError("stopped")

    monkeypatch.setattr(service, "_validation", stop)
    with pytest.raises(InterruptedError):
        rig.run("v0 v1 v2", "stopped", quick=True)
    rig.conn.commit()
    assert rig.conn.execute("SELECT COUNT(*) FROM camera_timings").fetchone()[0] == 0 and rig.selected() is None
    monkeypatch.setattr(service, "_validation", check)
    config = rig.run("v0 v1 v2", "continued", quick=True)["sync_config_id"]
    assert sorted(rig.calls) == ["v0", "v1", "v2"] and rig.selected() == config


def test_cameras_check_where_the_stored_ones_did(rig):
    cameras = read_cameras(rig.make(3).bundle)
    [(start, end)] = [(w["start_s"], w["end_s"]) for w in cameras[0].video["windows"] if w["role"] == "validation"]
    clock = cameras[0].video["domains"][0]["clock"]
    low, high = (t * clock["rate"] + clock["offset_s"] for t in (start, end))
    assert low < check_moment(cameras, length_s=1.0) < high
    assert check_moment([]) is None and quick_checks(cameras) == []


def test_the_command_line_reads_whole_or_again_what_it_is_told_to(rig, tmp_path, monkeypatch):
    rig.make(3)
    target = tmp_path / "target.json"
    target.write_text(json.dumps(dict(target=rig.target)), encoding="utf-8")
    plain = service.capture_inputs
    monkeypatch.setattr(service, "is_static", lambda target: False)
    monkeypatch.setattr(service, "capture_inputs", lambda capture, videos, target, options, quick=False: plain(
        capture, videos, target, dict(options, quick=True) if quick else options))
    labels = dict(rig.conn.execute("SELECT id,label FROM camera_instances"))

    def sync(*args):
        done = CliRunner().invoke(main, ["--session", str(rig.db), "sync", *args, "--capture", "capture"])
        assert done.exit_code == 0, (done.output, done.exception)
        return done.output

    analyze = ("analyze", "--target", str(target), "--check-windows", "8", "--output")
    assert "Ready · quick · 3 of 3 cameras" in sync(*analyze, str(tmp_path / "a/1"))
    first, = rig.conn.execute("SELECT sync_config_id FROM sync_wand_analyses").fetchone()
    select_ready_timing(rig.conn, "capture", first, wand_qualification(rig.conn, first).bundle, selected_by="daemon")
    rig.conn.commit()
    shown = sync("show")
    assert "Ready · quick · 3 of 3 cameras" in shown and shown.count("timed quickly") == 3
    rig.calls.clear()
    sync(*analyze, str(tmp_path / "a/2"), "--whole", "--camera", labels["camera1"])
    assert rig.calls == ["v1"] and rig.modes(rig.selected()) == dict(camera0="quick", camera1="whole", camera2="quick")
    sync(*analyze, str(tmp_path / "a/3"), "--again", "--camera", labels["camera0"])
    assert rig.calls == ["v1", "v0"]
    refused = CliRunner().invoke(main, ["--session", str(rig.db), "sync", "analyze", "--capture", "capture", "--whole",
                                        "--bundle", str(rig.bundle)])
    assert refused.exit_code == 2 and "--whole" in refused.output


def _analyze(rig, *args):
    done = CliRunner().invoke(main, ["--session", str(rig.db), "sync", "analyze", "--capture", "capture",
                                     "--check-windows", "8", *args])
    assert done.exit_code == 0, (done.output, done.exception)
    return done.output


def test_a_ready_result_of_the_command_line_is_selected_when_nothing_is(rig, tmp_path, monkeypatch):
    rig.make(3)
    target = tmp_path / "target.json"
    target.write_text(json.dumps(dict(target=rig.target)), encoding="utf-8")
    monkeypatch.setattr(service, "is_static", lambda target: False)
    labels = dict(rig.conn.execute("SELECT id,label FROM camera_instances"))
    given = ("--target", str(target), "--output")

    out = _analyze(rig, *given, str(tmp_path / "a/1"), "--camera", labels["camera0"])
    assert rig.selected() is None and "selected by itself" not in out  # one camera is no timing
    assert "What to do:" in out and "Target: given with --target" in out
    out = _analyze(rig, *given, str(tmp_path / "a/2"))
    first = rig.selected()
    assert first and f"Selected: {first} (this timing, selected by itself)" in out and "What to do:" not in out
    assert rig.conn.execute("SELECT selected_by FROM capture_sync_selections").fetchone()[0] == "daemon"

    # A person's selection stays.
    rig.conn.execute("UPDATE capture_sync_selections SET selected_by='manual'")
    rig.conn.commit()
    out = _analyze(rig, *given, str(tmp_path / "a/3"), "--again")
    assert rig.selected() == first and "selected by itself" not in out


def test_the_command_line_uses_the_daemons_target(rig, tmp_path, monkeypatch):
    from posetrak.analysis import wand_targets

    rig.make(2)
    monkeypatch.setattr(service, "is_static", lambda target: False)
    monkeypatch.setattr(wand_targets, "capture_tag_ids", lambda paths, dictionaries: set())
    request = tmp_path / "request.json"
    request.write_text(json.dumps(dict(target=dict(rig.target, schema=wand_targets.TARGET_SCHEMA, id="theirs"))),
                       encoding="utf-8")
    wand_targets.keep_daemon_target(rig.db, request)
    seen = []
    real = service.default_inputs
    monkeypatch.setattr(service, "default_inputs", lambda *a, target_path, **kw: seen.append(target_path) or real(
        *a, target_path=target_path, **kw))
    monkeypatch.setattr(service, "analyze", lambda *a, **kw: (_ for _ in ()).throw(ValueError("stopped")))
    out = CliRunner().invoke(main, ["--session", str(rig.db), "sync", "analyze", "--capture", "capture"]).output
    assert "Target: the capture daemon's target theirs" in out and seen[0].name == wand_targets.DAEMON_TARGET


def test_the_command_line_keeps_to_the_survey_of_the_captures_timing(rig, monkeypatch):
    from posetrak.analysis import wand_targets
    from posetrak.data.wand import TARGET_PATH

    rig.make(2)
    monkeypatch.setattr(service, "is_static", lambda target: False)
    command = ["--session", str(rig.db), "sync", "analyze", "--capture", "capture"]
    real = service.analyze

    def unread(*args, **kwargs):
        result = real(*args, **kwargs)
        return dict(result, cameras={c: dict(v, level="none") for c, v in result["cameras"].items()})

    timed = rig.run("v0 v1")
    out = CliRunner().invoke(main, command).output
    assert "which the capture was timed with" in out and "Ready" in out

    # Without a beacon to look for, a capture that cannot be read is no reason to look at the beacon.
    monkeypatch.setattr(service, "analyze", unread)
    choice = wand_targets.TargetChoice(TARGET_PATH, "bundled T-wand target")
    monkeypatch.setattr(wand_targets, "choose_for_capture", lambda *args: choice)
    monkeypatch.setattr(service, "default_inputs", lambda *a, **kw: (
        json.loads((Path(wand_qualification(rig.conn, timed["sync_config_id"]).bundle) / "request.json").read_text()),
        json.loads((Path(wand_qualification(rig.conn, timed["sync_config_id"]).bundle) / "sources.json").read_text())))
    out = CliRunner().invoke(main, command).output
    assert "What to do: Nothing says which beacon" in out and "check that the beacon is on" not in out


def test_stored_timings_survive_the_table_that_takes_quick_ones(rig):
    rig.make(2).run("v0 v1")
    before = rig.conn.execute("SELECT * FROM camera_timings ORDER BY id").fetchall()
    text, = rig.conn.execute("SELECT sql FROM sqlite_master WHERE name='camera_timings'").fetchone()
    old = text.replace("'whole', 'quick'", "'whole'").replace("TABLE camera_timings", "TABLE old_timings", 1)
    assert old.count("'whole'") >= 1 and "old_timings" in old
    rig.conn.executescript(f"{old}; INSERT INTO old_timings SELECT * FROM camera_timings; DROP TABLE camera_timings;"
                           "ALTER TABLE old_timings RENAME TO camera_timings; PRAGMA user_version = 110;")
    rig.conn.close()
    rig.conn = open_session(rig.db)
    assert rig.conn.execute("SELECT * FROM camera_timings ORDER BY id").fetchall() == before and len(before) == 2
    rig.conn.execute("UPDATE camera_timings SET mode='quick'")
    assert rig.conn.execute("SELECT 1 FROM sqlite_master WHERE name='idx_camera_timings_input'").fetchone()
