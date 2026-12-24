# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""capture.db: one capture written from a session, and taken into another one again and again."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db import capture_db
from posetrak.db.capture_db import FILE_NAME, import_capture_db, write_capture_db
from posetrak.db.db import (
    SESSION_SCHEMA_VERSION, add_capture_video, create_mocap_session, create_session, open_session, video_id_for,
)
from posetrak.db.manage_subject import subject_for_label_in_run

from .test_transfer_roundtrip import fill, full_session, leave_candidate_unapplied, rows, tables_of  # noqa: F401
from .transfer_fixture import insert, make_fixture


class Host:
    """A computer with one session."""

    def __init__(self, path: Path, *, empty: bool = True):
        self.path = path
        if empty:
            conn = create_session(path)
            create_mocap_session(conn, location=path.parent.name)
            conn.close()

    def sql(self, sql, *values):
        conn = open_session(self.path)
        try:
            with conn:
                return [tuple(r) for r in conn.execute(sql, values).fetchall()]
        finally:
            conn.close()

    def write(self, folder):
        conn = open_session(self.path)
        try:
            return write_capture_db(conn, conn.execute("SELECT id FROM captures ORDER BY capture_number")
                                    .fetchone()[0], folder)
        finally:
            conn.close()

    def take(self, folder, **options):
        conn = open_session(self.path)
        try:
            session = conn.execute("SELECT id FROM mocap_sessions").fetchone()[0]
            merge = import_capture_db(conn, folder, session, **options)
            conn.commit()
            assert not conn.execute("PRAGMA foreign_key_check").fetchall()
            return merge
        finally:
            conn.close()


@pytest.fixture(autouse=True)
def _own_hash_store(tmp_path, monkeypatch):
    monkeypatch.setenv("POSETRAK_VERIFIED_FILES", str(tmp_path / "verified.db"))


@pytest.fixture
def laptop(tmp_path) -> Host:
    """A session whose capture has its first video in the capture folder ``capture-001``."""
    root = tmp_path / "laptop"
    video = root / "capture-001" / "camera0" / "a.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"film")
    make_fixture(root / "session.db")
    conn = open_session(root / "session.db")
    conn.execute("UPDATE capture_videos SET file_path = ?, sha256 = ? WHERE id = 'video0'",
                 (video.as_posix(), hashlib.sha256(b"film").hexdigest()))
    conn.execute("UPDATE detection_runs SET status = 'complete'")
    conn.commit()
    conn.close()
    return Host(root / "session.db", empty=False)


@pytest.fixture
def folder(laptop) -> Path:
    path = laptop.path.parent / "capture-001"
    laptop.write(path)
    return path


@pytest.fixture
def pc(tmp_path) -> Host:
    (tmp_path / "pc").mkdir()
    return Host(tmp_path / "pc" / "session.db")


def test_every_table_of_a_capture_makes_the_whole_trip(full_session, tmp_path, pc):  # noqa: F811
    conn = open_session(full_session)
    conn.execute("UPDATE extrinsic_calibrations SET source_capture_id = 'captures'")
    # The filler refers to these without making them valid documents.
    for table in ("sync_map_videos", "sync_map_policies"):
        conn.execute(f"DELETE FROM {table}")
    conn.commit()
    conn.close()
    host = Host(full_session, empty=False)
    folder = tmp_path / "capture"
    host.write(folder)
    first = pc.take(folder)
    # The filler's analysis is not a real one.
    assert {d.table for d in first.differences} <= {"sync_wand_analyses", "capture_video_indexes"}, first.differences
    source, copy, back = (sqlite3.connect(p) for p in (full_session, folder / FILE_NAME, pc.path))
    left_out = capture_db.LEFT_OUT | capture_db.SPECIAL - {"seg_masks", "seg_mask_revisions", "capture_subjects"}
    local = {"session_id", "capture_number", "file_path", "bundle"}
    for table in tables_of(source):
        if table in left_out or not rows(source, table):
            continue
        columns = ", ".join(r[1] for r in source.execute(f"PRAGMA table_info({table})")
                            if r[1] not in local | {"undistort_mapx", "undistort_mapy"})
        expected = sorted(source.execute(f"SELECT {columns} FROM {table}").fetchall(), key=repr)
        for conn in (copy, back):
            assert sorted(conn.execute(f"SELECT {columns} FROM {table}").fetchall(), key=repr) == expected, table
    for table in capture_db.LEFT_OUT:
        assert not rows(copy, table), table
    for conn in (source, copy, back):
        conn.close()
    second = pc.take(folder)
    assert (second.added, second.updated) == ({}, {}) and not second.new


def test_every_session_table_has_a_place_in_the_import():
    """A new table must be put in one of the groups; see ``capture_db``."""
    groups = [set(capture_db.ITEMS), set(capture_db.RESULTS), capture_db.SHARED, capture_db.SPECIAL,
              capture_db.LEFT_OUT]
    assert set().union(*groups) == set(capture_db.table_order())
    assert sum(map(len, groups)) == len(set().union(*groups))


def test_the_file_holds_one_capture_and_notes_where_a_calibration_came_from(laptop, tmp_path):
    conn = open_session(laptop.path)
    insert(conn, "captures", id="wand", session_id="session", capture_number=40, label="Wand dance")
    insert(conn, "trials", id="other", capture_id="wand", name="other")
    insert(conn, "capture_persons", id="stranger", capture_id="wand", name="Stranger", created_at="now")
    conn.execute("UPDATE extrinsic_calibrations SET source_capture_id = 'wand'")
    insert(conn, "extrinsic_calibrations", id="unrelated", session_id="session", calibrated_at="made",
           source_capture_id="wand")
    insert(conn, "camera_instances", id="unused", camera_model_id="model", label="unused")
    insert(conn, "detection_runs", id="running", shot_id="capture", status="running",
           sync_config_id=conn.execute("SELECT id FROM sync_configs").fetchone()[0], detector_model="m",
           pose_model="p", created_at="now", time_start_s=0.0, time_end_s=1.0)
    conn.commit()
    conn.close()
    path = laptop.write(tmp_path / "out")
    assert [p.name for p in path.parent.iterdir()] == [FILE_NAME]
    copy = sqlite3.connect(path)
    assert copy.execute("SELECT id FROM captures").fetchall() == [("capture",)]
    assert copy.execute("SELECT id FROM trials").fetchall() == [("trial",)]
    assert copy.execute("SELECT id FROM capture_persons").fetchall() == [("person",)]
    assert copy.execute("SELECT id FROM detection_runs").fetchall() == [("detection",)]
    assert copy.execute("SELECT id, source_capture_id, source_capture_label FROM extrinsic_calibrations").fetchall() \
        == [("extrinsics", "wand", "40 Wand dance")]
    assert copy.execute("SELECT COUNT(*) FROM camera_instances WHERE id = 'unused'").fetchone() == (0,)
    copy.close()


def test_edits_on_both_computers(laptop, folder, pc):
    """Each row of the table in ``capture_db``'s description."""
    laptop.sql("INSERT INTO trials (id, capture_id, name) VALUES ('t-both', 'capture', 'Ikkyo'), "
               "('t-same', 'capture', 'Same'), ('t-here', 'capture', 'Here'), ('t-gone-here', 'capture', 'Gone 1'), "
               "('t-gone-there', 'capture', 'Gone 2')")
    laptop.write(folder)
    first = pc.take(folder)
    assert first.new and not first.differences
    assert pc.sql("SELECT status, name FROM detection_runs") == [("complete", None)]

    laptop.sql("UPDATE trials SET name = 'Laptop' WHERE id IN ('trial', 't-both')")
    laptop.sql("DELETE FROM trials WHERE id = 't-gone-there'")
    laptop.sql("INSERT INTO trials (id, capture_id, name) VALUES ('t-new', 'capture', 'New')")
    laptop.sql("INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES ('p2', 'capture', 'Uke', 'now')")
    pc.sql("UPDATE trials SET name = 'PC' WHERE id IN ('t-here', 't-both')")
    pc.sql("DELETE FROM trials WHERE id = 't-gone-here'")
    laptop.write(folder)

    second = pc.take(folder)
    names = {"trial": "Laptop", "t-same": "Same", "t-here": "PC", "t-both": "PC", "t-gone-there": "Gone 2",
             "t-new": "New"}
    assert dict(pc.sql("SELECT id, name FROM trials")) == names
    assert pc.sql("SELECT label, name FROM capture_subjects ORDER BY label") == \
        laptop.sql("SELECT label, name FROM capture_subjects ORDER BY label")
    texts = {d.key: d.text for d in second.differences}
    assert texts == {"t-both": "Trial 'PC': name differs ('PC' here, 'Laptop' in the folder); the version here stays",
                     "t-gone-there": "Trial 'Gone 2' was deleted in the folder; it stays here"}
    assert [d.key for d in second.differences if d.can_use_folder] == ["t-both"]

    # A difference is listed once, and importing again changes nothing.
    third = pc.take(folder)
    assert [d.key for d in third.differences] == ["t-gone-there"] and not third.added and not third.updated

    # Back on the laptop, where nothing was touched since, everything becomes as on the PC.
    laptop.sql("UPDATE trials SET notes = 'seen' WHERE id = 't-same'")
    pc.write(folder)
    back = laptop.take(folder)
    assert [d.text for d in back.differences] == ["Trial 'Gone 1' was deleted in the folder; it stays here"]
    assert dict(laptop.sql("SELECT id, name FROM trials")) == {
        **{k: v for k, v in names.items() if k != "t-gone-there"}, "t-gone-here": "Gone 1"}
    # And to the PC again, which has not changed anything either.
    laptop.write(folder)
    again = pc.take(folder)
    assert (again.added, again.updated) == ({}, {"trials": 1})
    assert pc.sql("SELECT notes FROM trials WHERE id = 't-same'") == [("seen",)]


def test_the_folders_version_of_a_difference_can_be_chosen(laptop, folder, pc):
    laptop.sql("INSERT INTO trials (id, capture_id, name) VALUES ('second-trial', 'capture', 'Two')")
    laptop.write(folder)
    pc.take(folder)
    laptop.sql("UPDATE trials SET name = name || ' laptop'")
    pc.sql("UPDATE trials SET name = name || ' pc'")
    laptop.write(folder)
    with pytest.raises(ValueError, match="no-such-item"):
        pc.take(folder, use_folder=["no-such-item"])
    merge = pc.take(folder, use_folder=["second-trial"])
    assert [d.key for d in merge.differences] == ["trial"]
    assert dict(pc.sql("SELECT id, name FROM trials")) == {"trial": "rigid pc", "second-trial": "Two laptop"}
    pc.take(folder, use_folder=["trial"])  # also after it was listed
    assert ("rigid laptop",) in pc.sql("SELECT name FROM trials")


def test_results_are_only_added_and_one_problem_stops_nothing_else(laptop, folder, pc):
    pc.take(folder)
    before = pc.sql("SELECT * FROM detection_keypoints ORDER BY rowid")
    pc.sql("UPDATE detection_runs SET name = 'mine'")
    pc.sql("UPDATE camera_instances SET label = 'Left' WHERE id = 'camera0'")
    pc.sql("DELETE FROM sequence_persons")
    pc.sql("DELETE FROM capture_persons")
    conn = open_session(laptop.path)
    config = conn.execute("SELECT id FROM sync_configs").fetchone()[0]
    insert(conn, "detection_runs", id="d2", shot_id="capture", status="complete", sync_config_id=config,
           detector_model="m", pose_model="p", created_at="now", time_start_s=0.0, time_end_s=1.0)
    insert(conn, "capture_segmentation_hints", id="hint", capture_id="capture", shot_video_id="video0",
           time_s=0.1, created_at="now")
    conn.commit()
    conn.close()
    laptop.sql("UPDATE camera_instances SET label = 'Right' WHERE id = 'camera0'")
    laptop.write(folder)
    [camera] = pc.take(folder).differences
    assert camera.text == "Camera instance 'Left': label differs; the version here stays"
    assert not pc.take(folder).differences
    assert pc.sql("SELECT id, name FROM detection_runs ORDER BY id") == [("d2", None), ("detection", "mine")]
    assert pc.sql("SELECT * FROM detection_keypoints ORDER BY rowid") == before
    assert pc.sql("SELECT id FROM capture_persons") == []
    assert pc.sql("SELECT id FROM capture_segmentation_hints") == [("hint",)]


@pytest.mark.parametrize(("here", "theirs", "after"), [("", "Left", "Left"), ("Left", "", "Left"), (None, "Left", "Left")])
def test_a_camera_without_a_label_is_no_difference(laptop, folder, pc, here, theirs, after):
    pc.take(folder)
    pc.sql("UPDATE session_cameras SET label = ? WHERE camera_instance_id = 'camera0'", here)
    laptop.sql("UPDATE session_cameras SET label = ? WHERE camera_instance_id = 'camera0'", theirs)
    laptop.write(folder)
    pc.sql("DELETE FROM capture_import_rows WHERE table_name = 'session_cameras'")
    assert not pc.take(folder).differences
    assert pc.sql("SELECT label FROM session_cameras WHERE camera_instance_id = 'camera0'") == [(after,)]


def test_an_edit_of_something_deleted_here_is_listed_and_the_rest_comes(laptop, folder, pc):
    pc.take(folder)
    from posetrak.db.deletion import Kind, delete

    conn = open_session(pc.path)
    delete(conn, Kind.DETECTION_RUN, "detection")
    conn.close()
    conn = open_session(laptop.path)
    for i in range(3):
        insert(conn, "dot_flag_dismissals", id=f"flag{i}", trial_id="trial", detection_run_id="detection",
               camera_instance_id="camera0", tracklet_id=i, first_frame=0, slot_name="a", reasons_json="[]")
    insert(conn, "trials", id="t2", capture_id="capture", name="Next")
    conn.commit()
    conn.close()
    laptop.write(folder)
    merge = pc.take(folder)
    assert ("Next",) in pc.sql("SELECT name FROM trials")
    [line] = [d.text for d in merge.differences]
    assert line.startswith("3 rows (dot flag dismissal) of the folder not taken: refers to something")


def test_masks_are_added_by_revision_and_never_replaced(laptop, folder, pc):
    def revision(host, number, mask):
        conn = open_session(host.path)
        if number == 0:
            insert(conn, "seg_quality_runs", id="seg", shot_id="capture", trial_id="trial", created_at="r0",
                   time_start_s=0.0, time_end_s=0.1)
        else:
            insert(conn, "seg_mask_revisions", seg_quality_run_id="seg", revision=number,
                   created_at=f"{mask}", closed_at=f"{mask}")
        insert(conn, "seg_masks", seg_quality_run_id="seg", shot_video_id="video0", frame_idx=1, revision=number,
               mask_blob=mask.encode())
        conn.commit()
        conn.close()

    masks = "SELECT revision, CAST(mask_blob AS TEXT) FROM seg_masks ORDER BY revision"
    revision(laptop, 0, "first")
    laptop.write(folder)
    pc.take(folder)
    revision(laptop, 1, "second")
    laptop.write(folder)
    assert not pc.take(folder).differences
    assert pc.sql(masks) == [(0, "first"), (1, "second")]
    revision(laptop, 2, "laptop")
    revision(pc, 2, "pc")
    laptop.write(folder)
    [difference] = pc.take(folder).differences
    assert "edited on both computers" in difference.text
    assert pc.sql(masks) == [(0, "first"), (1, "second"), (2, "pc")]
    assert not pc.take(folder).differences


def test_labels_of_persons_added_on_both_sides(laptop, folder, pc):
    pc.take(folder)
    laptop.sql("INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES ('a', 'capture', 'Uke', 'now')")
    pc.sql("INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES ('b', 'capture', 'Uke', 'now')")
    laptop.write(folder)
    merge = pc.take(folder)
    assert dict(pc.sql("SELECT id, name FROM capture_persons")) == {"person": "rigid", "b": "Uke", "a": "Uke (2)"}
    assert pc.sql("SELECT id, label, name FROM capture_subjects ORDER BY label") == [
        ("person", 1, "rigid"), ("b", 2, "Uke"), ("a", 3, "Uke (2)")]
    assert len(merge.differences) == 2


def _segmentation(host, key, *revisions, first=0):
    """Write a segmentation, or more revisions of it: each is one mask that shows the given numbers."""
    conn = open_session(host.path)
    if not first:
        insert(conn, "seg_quality_runs", id=key, shot_id="capture", trial_id="trial", created_at="r0",
               time_start_s=0.0, time_end_s=0.1)
    for revision, numbers in enumerate(revisions, first):
        if revision:
            insert(conn, "seg_mask_revisions", seg_quality_run_id=key, revision=revision, created_at=f"r{revision}",
                   closed_at=f"r{revision}")
        mask = np.zeros((20, 30), np.uint8)
        for row, number in enumerate(numbers):
            mask[row, 5:9] = number
        insert(conn, "seg_masks", seg_quality_run_id=key, shot_video_id="video0", frame_idx=revision,
               revision=revision, mask_blob=cv2.imencode(".png", mask)[1].tobytes())
    conn.commit()
    conn.close()


def _person(host, key, name):
    host.sql("INSERT INTO capture_persons (id, capture_id, name, created_at) VALUES (?, 'capture', ?, 'now')", key, name)


def _shown(host, key, *numbers):
    """The names of the subjects that *numbers* mean in a segmentation."""
    conn = open_session(host.path)
    try:
        found = [subject_for_label_in_run(conn, key, n, include_deleted=True) for n in numbers]
        return [s and s["name"] for s in found]
    finally:
        conn.close()


def test_imported_masks_keep_their_person_when_the_number_is_taken(laptop, folder, pc):
    pc.take(folder)
    _person(laptop, "uke", "Uke")
    _person(pc, "tori", "Tori")
    number, = laptop.sql("SELECT label FROM capture_subjects WHERE id = 'uke'")[0]
    _segmentation(laptop, "seg", [number])
    laptop.write(folder)
    pc.take(folder)
    assert pc.sql("SELECT id FROM capture_subjects WHERE label = ?", number) == [("tori",)]
    assert _shown(laptop, "seg", number) == _shown(pc, "seg", number) == ["Uke"]


def test_imported_masks_and_deleted_or_known_persons(laptop, folder, pc):
    """Uke is known on both sides under two numbers, Nage was deleted on the laptop, Tori on the pc."""
    pc.take(folder)
    _person(laptop, "uke", "Uke")
    _person(laptop, "nage", "Nage")
    _person(pc, "tori", "Tori")
    pc.sql("DELETE FROM capture_persons WHERE id = 'tori'")
    laptop.write(folder)
    pc.take(folder)
    laptop.sql("DELETE FROM capture_persons WHERE id = 'nage'")
    _segmentation(laptop, "seg", [2, 3])  # nobody is renumbered by the import that brings it
    _segmentation(laptop, "own", [7])
    laptop.sql("INSERT INTO seg_quality_run_subjects VALUES ('own', 7, 'uke')")
    laptop.write(folder)
    pc.take(folder)
    assert dict(pc.sql("SELECT name, label FROM capture_subjects")) == {"rigid": 1, "Tori": 2, "Uke": 3, "Nage": 4}
    assert _shown(pc, "seg", 1, 2, 3) == ["rigid", "Uke", "Nage"]
    assert _shown(pc, "own", 7, 2, 3) == ["Uke", None, "Nage"]
    again = pc.take(folder)
    assert (again.added, again.updated, [d.key for d in again.differences]) == ({}, {}, ["nage"])  # deleted there


def test_a_new_revision_brings_the_number_of_a_new_person(laptop, folder, pc):
    _segmentation(laptop, "seg", [1])
    laptop.write(folder)
    pc.take(folder)
    _person(pc, "tori", "Tori")
    _person(laptop, "uke", "Uke")
    _segmentation(laptop, "seg", [1, 2], first=1)
    laptop.write(folder)
    assert not [d for d in pc.take(folder).differences if d.table == "seg_quality_run_subjects"]
    assert _shown(pc, "seg", 1, 2) == ["rigid", "Uke"]
    # Back on the laptop, where Tori gets another number, nothing changes.
    pc.write(folder)
    laptop.take(folder)
    assert _shown(laptop, "seg", 1, 2) == ["rigid", "Uke"]
    laptop.write(folder)
    pc.take(folder)
    assert _shown(pc, "seg", 1, 2) == ["rigid", "Uke"]


@pytest.mark.parametrize("choice", ["seg:2", "all"])
def test_masks_that_are_here_change_their_person_only_when_asked(laptop, folder, pc, choice):
    """As after an import that did not look at the numbers: which side is right cannot be told."""
    pc.take(folder)
    _person(laptop, "uke", "Uke")
    _person(pc, "tori", "Tori")
    for host in (laptop, pc):
        _segmentation(host, "seg", [2])
    laptop.write(folder)
    if choice != "all":
        listed = [d for d in pc.take(folder).differences if d.table == "seg_quality_run_subjects"]
        assert [(d.key, d.can_use_folder) for d in listed] == [("seg:2", True)]
        assert "mask number 2 is 'Tori' here and 'Uke' in the folder" in listed[0].text
        assert _shown(pc, "seg", 2) == ["Tori"]
        assert not pc.take(folder).differences  # listed once
    pc.take(folder, use_folder=[choice])
    assert _shown(pc, "seg", 2) == ["Uke"]
    pc.sql("DELETE FROM seg_quality_run_subjects")  # as when a person gives the number to Tori again
    pc.take(folder)
    assert _shown(pc, "seg", 2) == ["Tori"]


def test_a_number_given_in_the_folder_does_not_rename_masks_made_here(laptop, folder, pc):
    _person(laptop, "uke", "Uke")
    _segmentation(laptop, "seg", [1])
    laptop.write(folder)
    pc.take(folder)
    _person(pc, "tori", "Tori")
    _segmentation(pc, "seg", [1, 3], first=1)
    laptop.sql("INSERT INTO seg_quality_run_subjects VALUES ('seg', 3, 'uke')")
    laptop.write(folder)
    assert "seg:3" in [d.key for d in pc.take(folder).differences]
    assert _shown(pc, "seg", 3) == ["Tori"]


def test_a_moved_folder_works_and_missing_or_damaged_videos_stop_nothing(laptop, folder, pc, tmp_path):
    copy = sqlite3.connect(folder / FILE_NAME)
    assert copy.execute("SELECT file_path FROM capture_videos WHERE id = 'video0'").fetchone() == ("camera0/a.mp4",)
    copy.close()
    moved = tmp_path / "elsewhere" / "capture-001"
    shutil.copytree(folder, moved)
    video = moved / "camera0" / "a.mp4"
    video.unlink()
    path = "SELECT file_path, verify_status FROM capture_videos WHERE id = 'video0'"

    merge = pc.take(moved)
    assert f"{video} is not there" in merge.missing_videos and pc.sql("SELECT COUNT(*) FROM trials") == [(1,)]
    video.write_bytes(b"fil")
    assert not [line for line in pc.take(moved).missing_videos if str(video) in line]  # not read again when known
    pc.sql("UPDATE capture_videos SET verify_status = 'unreadable'")
    assert any("damaged" in line for line in pc.take(moved).missing_videos)
    assert pc.sql(path) == [(video.as_posix(), "unreadable")]
    video.write_bytes(b"film")
    pc.take(moved)
    assert pc.sql(path) == [(video.as_posix(), None)]

    again = moved.rename(tmp_path / "third")
    pc.take(again)
    assert pc.sql(path) == [((again / "camera0" / "a.mp4").as_posix(), None)]


def test_an_older_file_is_upgraded_in_a_copy_and_a_newer_one_refused(laptop, folder, pc):
    path = folder / FILE_NAME
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE capture_import_rows")
    conn.execute("PRAGMA user_version = 107")
    conn.commit()
    conn.close()
    before = path.read_bytes()
    assert pc.take(folder).new and path.read_bytes() == before
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version = {SESSION_SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    with pytest.raises(capture_db.CaptureDbUnusable, match="Update Posetrak to get the trials and calibrations"):
        pc.take(folder)


def test_a_failed_write_keeps_the_old_file(laptop, folder, monkeypatch):
    before = (folder / FILE_NAME).read_bytes()
    monkeypatch.setattr(capture_db, "note_other_origins", lambda *a: (_ for _ in ()).throw(ValueError("full")))
    with pytest.raises(ValueError):
        laptop.write(folder)
    assert (folder / FILE_NAME).read_bytes() == before
    assert sorted(p.name for p in folder.iterdir()) == ["camera0", FILE_NAME]


def _add(host, path, content=None, sha=None):
    """Add a video to the capture; without a hash as the application does."""
    if content is not None:
        path.write_bytes(content)
    conn = open_session(host.path)
    try:
        return add_capture_video(conn, "capture", "camera1", str(path), 0, 9, 10.0, sha)
    finally:
        conn.close()


def test_a_video_has_the_same_id_wherever_it_is_added(laptop, pc, tmp_path):
    laptop.write(folder := laptop.path.parent / "capture-001")
    pc.take(folder)
    film = b"a" * 1_500_000 + b"b" * 1_500_000
    vid = _add(laptop, tmp_path / "x.mp4", film)
    assert _add(pc, tmp_path / "y.mp4", film, hashlib.sha256(film).hexdigest()) == vid
    assert vid == video_id_for("capture", tmp_path / "x.mp4") != video_id_for("another", tmp_path / "x.mp4")
    assert _add(laptop, tmp_path / "y.mp4") != vid  # a second file of the same content
    others = [film + b"b", b"c" + film[1:], film[:-1] + b"c", b"short"]
    assert len({vid, *(_add(laptop, tmp_path / f"{n}.mp4", other) for n, other in enumerate(others))}) == 5
    assert _add(laptop, tmp_path / "missing.mp4") != _add(laptop, tmp_path / "missing.mp4")


@pytest.mark.parametrize("hashed", ["neither", "folder", "here"])
def test_the_same_file_added_on_both_computers_is_one_video(laptop, folder, pc, hashed):
    """Work on it is taken, also when a computer has not calculated the file's hash yet."""
    pc.take(folder)
    sha = hashlib.sha256(b"new film").hexdigest()
    there = _add(laptop, folder / "new.mp4", b"new film", sha if hashed == "folder" else None)
    assert _add(pc, pc.path.with_name("new.mp4"), b"new film", sha if hashed == "here" else None) == there
    laptop.write(folder)
    for _ in range(2):
        assert pc.take(folder).differences == []
    assert pc.sql("SELECT sha256 FROM capture_videos WHERE id = ?", there) == [(None if hashed == "neither" else sha,)]


def test_files_that_differ_only_in_the_middle_are_told_apart_by_their_hash(laptop, folder, pc):
    pc.take(folder)
    ends = b"a" * 1_000_000
    there = _add(laptop, folder / "new.mp4", ends + b"1" + ends, hashlib.sha256(ends + b"1" + ends).hexdigest())
    assert _add(pc, pc.path.with_name("new.mp4"), ends + b"2" + ends) == there
    laptop.write(folder)
    [difference] = pc.take(folder).differences
    assert difference.key == there and "sha256 differs" in difference.text


def test_the_same_file_added_on_both_computers_under_two_ids_is_one_video(laptop, folder, pc):
    pc.take(folder)
    for host, vid in ((laptop, "there"), (pc, "here")):
        host.sql("INSERT INTO capture_videos (id, shot_id, camera_instance_id, file_path, first_video_frame, "
                 "last_video_frame, actual_fps, sha256) VALUES (?, 'capture', 'camera1', 'x.mp4', 0, 9, 10, 'abc')", vid)
    # Two cameras with the same content are two videos.
    laptop.sql("UPDATE capture_videos SET sha256 = 'abc' WHERE id = 'video2'")
    laptop.write(folder)
    [difference] = pc.take(folder).differences
    assert difference.key == "there" and "is here already, under the id here" in difference.text
    assert {v for v, in pc.sql("SELECT id FROM capture_videos")} == {"video0", "video1", "video2", "here"}


def test_the_commands_write_and_read_the_folder(laptop, folder, pc):
    def cli(host, *args):
        result = CliRunner().invoke(main, ["--session", str(host.path), "--registry", str(host.path.with_name("none.db")),
                                           "capture", *map(str, args)])
        assert result.exit_code == 0, result.output
        return result.output

    (folder / FILE_NAME).unlink()
    (folder / "manifest.json").write_text('{"cameras": {}}', encoding="utf-8")
    assert "Wrote" in cli(laptop, "export", "--capture", 1)
    assert (folder / "capture.json").is_file()
    assert pc.sql("SELECT COUNT(*) FROM captures") == [(0,)]
    cli(pc, "import", folder, "--dry-run")
    assert pc.sql("SELECT COUNT(*) FROM captures") == [(0,)]
    cli(pc, "import", folder)
    laptop.sql("UPDATE trials SET name = 'Laptop'")
    pc.sql("UPDATE trials SET name = 'PC'")
    cli(laptop, "export", "--capture", 1)
    assert "[--use-folder trial]" in cli(pc, "import", folder)
    cli(pc, "import", folder, "--use-folder", "trial")
    assert pc.sql("SELECT name FROM trials") == [("Laptop",)]
