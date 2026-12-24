# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""``posetrak import`` into a session that has some of the source: only what is new is added."""

from __future__ import annotations

import re
import shutil

import cv2
import numpy as np
import pytest
from click.testing import CliRunner

from posetrak.cli.main import main
from posetrak.db.db import create_session, open_session
from posetrak.db.manage_subject import subject_for_label_in_run
from posetrak.db.sync_repository import SyncConfigRepository

from .test_camera_timings import rig  # noqa: F401
from .test_capture_db import Host
from .test_moved_session import inside, make
from .transfer_fixture import insert, make_fixture


@pytest.fixture(params=["timing", "plain"])
def pair(request, tmp_path):
    """A source with one capture, with and without a policy timing, and an empty session that takes it."""
    source, here = Host(tmp_path / "source.db", empty=False), Host(tmp_path / "here.db", empty=False)
    make_fixture(source.path)
    conn = open_session(source.path)
    if request.param == "plain":
        conn.execute("PRAGMA foreign_keys=OFF")
        for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND (name LIKE 'sync_%' "
                                     "OR name LIKE 'pose_%' OR name LIKE 'detection_%' OR name LIKE 'tracking_%')").fetchall():
            conn.execute(f'DELETE FROM "{table}"')
        conn.commit()
    conn.close()
    create_session(here.path).close()
    source.timed = request.param == "timing"
    take(source, here)
    return source, here


@pytest.fixture
def timed(pair):
    if not pair[0].timed:
        pytest.skip("needs a timing")
    return pair


def take(source, here, *args, code=0):
    """Import after a dry run, which must write nothing and say the same; returns the lines about differences."""
    before = dump(here)
    outputs = []
    for extra in (["--dry-run"], []):
        result = CliRunner().invoke(main, ["--session", str(here.path), "import", str(source.path), *args, *extra],
                                    catch_exceptions=False)
        assert result.exit_code == code, result.output
        outputs.append(re.search(r"^(Done|Error).*", result.output, re.M | re.S)[0].replace("would be ", "").strip())
        if extra or code:
            assert dump(here) == before
    assert outputs[0] == outputs[1]
    conn = open_session(here.path)
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    conn.close()
    return outputs[1]


def dump(host):
    conn = open_session(host.path)
    try:
        return tuple(conn.iterdump())
    finally:
        conn.close()


def add(host, table, **values):
    conn = open_session(host.path)
    try:
        insert(conn, table, **values)
        conn.commit()
    finally:
        conn.close()


def person(host, key, name):
    host.sql("INSERT INTO capture_persons (id,capture_id,name,created_at) VALUES (?,'capture',?,'now')", key, name)


def segmentation(host, key, *labels, revision=0):
    """A segmentation, or a new revision of one, whose one mask has a square for each label."""
    mask = np.zeros((20, 60), np.uint8)
    for i, label in enumerate(labels):
        mask[5:9, 10 * i:10 * i + 5] = label
    if revision:
        add(host, "seg_mask_revisions", seg_quality_run_id=key, revision=revision, created_at="now", closed_at="now")
    else:
        add(host, "seg_quality_runs", id=key, shot_id="capture", trial_id="trial", created_at="now", time_start_s=0.0,
            time_end_s=0.1)
    add(host, "seg_masks", seg_quality_run_id=key, shot_video_id="video0", frame_idx=1, revision=revision,
        mask_blob=cv2.imencode(".png", mask)[1].tobytes())


def ids(host, table):
    return sorted(r[0] for r in host.sql(f"SELECT id FROM {table}"))


def second_sequence(host, *, run="detection"):
    """Another observation sequence of a detection run, with the bindings of the first."""
    conn = open_session(host.path)
    for table, key in (("pose_observation_sequences", "id"), ("sync_observation_spaces", "sequence_id"),
                       ("pose_sequence_keypoints", "sequence_id"), ("sequence_persons", "sequence_id")):
        for row in conn.execute(f"SELECT * FROM {table}").fetchall():
            values = {**dict(row), key: "seq2"}
            if "detection_run_id" in values:
                values["detection_run_id"] = run
            insert(conn, table, **values)
    conn.commit()
    conn.close()


def test_a_second_import_adds_nothing(pair):
    source, here = pair
    before = dump(here)
    assert take(source, here) == "Done. 0 rows imported."
    assert dump(here) == before


def test_new_items_come_and_a_changed_one_stays_until_the_source_is_chosen(pair):
    source, here = pair
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    person(source, "uke", "Uke")
    source.sql("UPDATE trials SET name='theirs' WHERE id='trial'")
    here.sql("UPDATE trials SET name='mine' WHERE id='trial'")
    output = take(source, here)
    assert "1 differences:" in output and "rows differ" not in output
    assert "Trial 'mine': name differs ('mine' here, 'theirs' in the source); the version here stays " \
           "[--use-source trial]" in output
    assert ids(here, "trials") == ["later", "trial"] and "uke" in ids(here, "capture_persons")
    assert here.sql("SELECT name FROM trials WHERE id='trial'") == [("mine",)]
    assert "Nothing in the source differs under nothing" in take(source, here, "--use-source", "nothing", code=1)
    take(source, here, "--use-source", "trial")
    assert here.sql("SELECT name FROM trials WHERE id='trial'") == [("theirs",)]
    assert take(source, here) == "Done. 0 rows imported."


def test_every_version_of_the_source_can_be_taken_at_once(pair):
    source, here = pair
    source.sql("UPDATE trials SET name='theirs'")
    source.sql("UPDATE capture_persons SET name='Their name'")
    take(source, here, "--use-source", "all")
    assert here.sql("SELECT name FROM trials") == [("theirs",)]
    assert here.sql("SELECT name FROM capture_persons") == here.sql("SELECT name FROM capture_subjects") == [("Their name",)]


def test_a_name_that_another_person_here_has_is_not_offered(pair):
    source, here = pair
    person(here, "tori", "Tori")
    source.sql("UPDATE capture_persons SET name='Tori'")
    before = here.sql("SELECT id, name FROM capture_persons ORDER BY id")
    output = take(source, here, "--use-source", "all")
    assert "name differs" in output and "[--use-source" not in output
    assert here.sql("SELECT id, name FROM capture_persons ORDER BY id") == before


def test_another_trial_of_a_capture_that_is_here(pair):
    source, here = pair
    for key in ("a", "b"):
        source.sql("INSERT INTO trials (id,capture_id,name) VALUES (?,'capture',?)", key, key)
    take(source, here, "--trial", "a")
    # A capture with a timing is always taken with all its trials.
    assert ids(here, "trials") == (["a", "b", "trial"] if source.timed else ["a", "trial"])


def test_deleted_items_come_back(pair):
    source, here = pair
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    person(source, "uke", "Uke")
    take(source, here)
    subjects = here.sql("SELECT id,label,deleted FROM capture_subjects ORDER BY id")
    here.sql("DELETE FROM trials WHERE id='later'")
    here.sql("DELETE FROM capture_persons WHERE id='uke'")
    assert here.sql("SELECT deleted FROM capture_subjects WHERE id='uke'") == [(1,)]
    assert "differences" not in take(source, here)
    assert "later" in ids(here, "trials") and "uke" in ids(here, "capture_persons")
    assert here.sql("SELECT id,label,deleted FROM capture_subjects ORDER BY id") == subjects


def shown(host, run, number):
    conn = open_session(host.path)
    try:
        return subject_for_label_in_run(conn, run, number)["name"]
    finally:
        conn.close()


def test_a_person_whose_number_is_taken_gets_another_and_keeps_its_masks(pair):
    source, here = pair
    number = here.sql("SELECT MAX(label) FROM capture_subjects")[0][0] + 1
    person(source, "uke", "Uke")
    person(source, "nage", "Nage")
    person(here, "tori", "Tori")
    segmentation(source, "seg", number, number + 1)
    output = take(source, here)
    assert f"Person 'Uke' has mask number {number + 2} here instead of {number}, which another subject has" in output
    assert dict(here.sql("SELECT id, label FROM capture_subjects WHERE label >= ?", number)) == {
        "tori": number, "nage": number + 1, "uke": number + 2}
    assert [shown(here, "seg", n) for n in (number, number + 1)] == ["Uke", "Nage"]
    assert "differences" not in take(source, here)
    # A person that comes back after a deletion has the number it had here.
    here.sql("DELETE FROM capture_persons WHERE id='uke'")
    take(source, here)
    assert here.sql("SELECT label, deleted FROM capture_subjects WHERE id='uke'") == [(number + 2, 0)]
    assert shown(here, "seg", number) == "Uke"


def test_a_person_whose_name_is_taken_is_refused_with_the_masks_that_show_it(pair):
    source, here = pair
    number = here.sql("SELECT MAX(label) FROM capture_subjects")[0][0]
    person(source, "uke", "Uke")
    person(here, "tori", "Uke")
    segmentation(source, "with-uke", number, number + 1)
    segmentation(source, "without", number)
    segmentation(source, "own-numbers", number + 1)  # there the number means the person both sides have
    known = source.sql("SELECT id FROM capture_subjects WHERE label=?", number)[0][0]
    add(source, "seg_quality_run_subjects", seg_quality_run_id="own-numbers", label=number + 1, subject_id=known)
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    output = take(source, here)
    assert "Person 'Uke' of the source not taken: another one here has the same capture id, name" in output
    assert re.search(r"with-uke.* of the source not taken: depends on ", output)
    assert ids(here, "seg_quality_runs") == ["own-numbers", "without"] and "later" in ids(here, "trials")
    assert "uke" not in ids(here, "capture_persons")
    assert {r[0] for r in here.sql("SELECT seg_quality_run_id FROM seg_masks")} == {"own-numbers", "without"}
    assert here.sql("SELECT label, subject_id FROM seg_quality_run_subjects") == [(number + 1, known)]


def test_masks_of_a_person_that_has_another_number_here(pair):
    source, here = pair
    person(source, "uke", "Uke")
    number = source.sql("SELECT label FROM capture_subjects WHERE id='uke'")[0][0]
    segmentation(source, "known", number - 1)
    take(source, here)
    # As a capture folder leaves a person whose number was taken here.
    here.sql("UPDATE capture_subjects SET label=? WHERE id='uke'", number + 1)
    person(source, "third", "Third")
    person(here, "tori", "Tori")
    segmentation(source, "known", number, revision=1)
    segmentation(source, "new", number)
    segmentation(source, "other", number - 1)
    take(source, here)
    assert ids(here, "seg_quality_runs") == ["known", "new", "other"]
    assert here.sql("SELECT revision FROM seg_masks WHERE seg_quality_run_id='known'") == [(0,), (1,)]
    assert shown(here, "known", number) == shown(here, "new", number) == "Uke"


@pytest.mark.parametrize("choice", ["number", "all"])
def test_masks_that_are_here_change_their_person_only_when_asked(pair, choice):
    source, here = pair
    number = here.sql("SELECT MAX(label) FROM capture_subjects")[0][0] + 1
    person(source, "uke", "Uke")
    person(here, "tori", "Tori")
    for host in pair:
        segmentation(host, "seg", number)
    output = take(source, here)
    assert f"mask number {number} is 'Tori' here and 'Uke' in the source" in output
    assert shown(here, "seg", number) == "Tori"
    take(source, here, "--use-source", choice if choice == "all" else f"seg:{number}")
    assert shown(here, "seg", number) == "Uke"
    assert "differences" not in take(source, here)


def test_masks_with_another_content_are_another_version(pair):
    source, here = pair
    segmentation(source, "seg", 1)
    take(source, here)
    here.sql("UPDATE seg_masks SET mask_blob=x'00'")
    segmentation(source, "seg", 1, revision=1)
    output = take(source, here)
    assert "is another version of the one here with the same id; the version here stays" in output
    assert here.sql("SELECT revision, mask_blob FROM seg_masks") == [(0, b"\0")]


def test_a_camera_mode_whose_name_is_taken_gets_another_name(pair):
    source, here = pair
    row = dict(zip([c[1] for c in source.sql("PRAGMA table_info(camera_modes)")],
                   source.sql("SELECT * FROM camera_modes")[0]))
    add(source, "camera_modes", **{**row, "id": "mode-there", "name": "Same words"})
    add(here, "camera_modes", **{**row, "id": "mode-here", "name": "Same words"})
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    source.sql("INSERT INTO captures (id,session_id,capture_number) SELECT 'c2',session_id,2 FROM captures")
    video = dict(zip([c[1] for c in source.sql("PRAGMA table_info(capture_videos)")],
                     source.sql("SELECT * FROM capture_videos WHERE id='video0'")[0]))
    add(source, "capture_videos", **{**video, "id": "video9", "shot_id": "c2", "file_path": "there.mp4",
                                     "camera_mode_id": "mode-there"})
    output = take(source, here)
    assert "Another camera mode here is called 'Same words'; the source's was added as 'Same words (2)'" in output
    assert here.sql("SELECT name FROM camera_modes WHERE id='mode-there'") == [("Same words (2)",)]
    assert "video9" in ids(here, "capture_videos") and "differences" not in take(source, here)
    assert "later" in ids(here, "trials")


def test_a_detection_run_that_differs_is_refused_with_what_depends_on_it(timed):
    source, here = timed
    here.sql("UPDATE detection_runs SET pose_model='other'")
    second_sequence(source)
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    before = here.sql("SELECT * FROM detection_runs"), ids(here, "pose_observation_sequences")
    output = take(source, here)
    assert re.search(r"Detection run .*is another version of the one here with the same id", output)
    assert re.search(r"seq2 of the source not taken: depends on ", output) and "[--use-source" not in output
    assert (here.sql("SELECT * FROM detection_runs"), ids(here, "pose_observation_sequences")) == before
    assert "later" in ids(here, "trials")


def test_a_new_sequence_of_a_run_that_is_here(timed):
    source, here = timed
    second_sequence(source)
    assert "differences" not in take(source, here)
    assert "seq2" in ids(here, "pose_observation_sequences")


def test_rows_of_two_versions_of_a_result_are_never_mixed(timed):
    source, here = timed
    kept = here.sql("SELECT * FROM pose_sequence_keypoints")
    here.sql("DELETE FROM pose_sequence_keypoints WHERE rowid=(SELECT MAX(rowid) FROM pose_sequence_keypoints)")
    left = here.sql("SELECT * FROM pose_sequence_keypoints")
    assert len(left) == len(kept) - 1
    assert "is another version of the one here" in take(source, here)
    assert here.sql("SELECT * FROM pose_sequence_keypoints") == left


def new_timing(source, key):
    """A copy of the source's policy timing under another id."""
    conn = open_session(source.path)
    config, = conn.execute("SELECT id FROM sync_configs").fetchone()
    for table in [t for t, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]:
        columns = [c[1] for c in conn.execute(f'PRAGMA table_info("{table}")')]
        field = "id" if table == "sync_configs" else "sync_config_id"
        if field in columns and table != "pose_observation_sequences" and (table == "sync_configs" or table.startswith("sync_")):
            for row in conn.execute(f'SELECT * FROM "{table}" WHERE "{field}"=?', (config,)).fetchall():
                insert(conn, table, **{**dict(row), field: key})
    conn.commit()
    SyncConfigRepository(conn).load(key)
    conn.close()


def test_a_timing_that_no_longer_fits_a_video_changed_here_is_refused(timed):
    source, here = timed
    new_timing(source, "timing2")
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    here.sql("UPDATE capture_videos SET last_video_frame=10 WHERE id='video0'")
    output = take(source, here)
    assert re.search(r"Timing '.*' of the source not taken: .*association mismatch", output)
    assert "timing2" not in ids(here, "sync_configs") and "later" in ids(here, "trials")
    assert "Video video0: last video frame differs ('10' here, '29' in the source)" in output
    assert here.sql("SELECT last_video_frame FROM capture_videos WHERE id='video0'") == [(10,)]


def test_a_new_timing_of_a_capture_that_is_here(timed):
    source, here = timed
    new_timing(source, "timing2")
    assert "differences" not in take(source, here)
    assert "timing2" in ids(here, "sync_configs")


def test_a_session_of_several_captures_into_one_that_has_some_of_them(pair):
    source, here = pair
    for n in range(2, 5):
        source.sql("INSERT INTO captures (id,session_id,capture_number) "
                   "SELECT ?,session_id,? FROM captures WHERE id='capture'", f"c{n}", 100 + n)
        source.sql("INSERT INTO trials (id,capture_id,name) VALUES (?,?,'One')", f"t{n}", f"c{n}")
        source.sql("INSERT INTO capture_persons (id,capture_id,name,created_at) VALUES (?,?,'Uke','now')", f"p{n}", f"c{n}")
    take(source, here, "--capture", "c2")
    assert ids(here, "captures") == ["c2", "capture"]
    here.sql("UPDATE trials SET name='mine' WHERE id='t2'")
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('t2b','c2','Two')")
    own = here.sql("SELECT session_id FROM captures WHERE id='capture'")[0][0]
    here.sql("INSERT INTO captures (id,session_id,capture_number) VALUES ('mine',?,99)", own)
    output = take(source, here)
    assert "1 differences:" in output and "Trial 'mine'" in output
    assert ids(here, "captures") == ["c2", "c3", "c4", "capture", "mine"]
    assert ids(here, "trials") == ["t2", "t2b", "t3", "t4", "trial"]
    assert set(ids(source, "capture_persons")) == set(ids(here, "capture_persons"))
    assert "Done. 0 rows" in take(source, here)


def test_a_failure_undoes_everything(pair):
    source, here = pair
    source.sql("INSERT INTO trials (id,capture_id,name) VALUES ('later','capture','Later')")
    person(source, "uke", "Uke")
    here.sql("CREATE TRIGGER stop BEFORE INSERT ON trials BEGIN SELECT RAISE(ROLLBACK,'stopped'); END")
    assert "stopped" in take(source, here, code=1)


def test_a_copied_session_imports_into_its_original_without_differences(tmp_path, rig):  # noqa: F811
    rig.make(3)
    rig.run("v0 v1")
    rig.conn.close()
    copy, away = tmp_path / "copy", tmp_path / "away"
    for name in ("media", "runs"):
        shutil.copytree(tmp_path / name, copy / name)
        shutil.move(tmp_path / name, away / name)  # so that the copy takes the paths of its own files
    shutil.copy(tmp_path / "session.db", copy)
    here, source = Host(tmp_path / "session.db", empty=False), Host(copy / "session.db", empty=False)
    paths = ("SELECT bundle FROM camera_timings", "SELECT manifest_sha256 FROM sync_wand_analyses",
             "SELECT file_path FROM capture_videos")
    for video, path in source.sql("SELECT id, file_path FROM capture_videos"):  # only a person could confirm these
        source.sql("UPDATE capture_videos SET file_path=? WHERE id=?", path.replace("media", "copy/media"), video)
    before = dump(here)
    for name in ("media", "runs"):
        shutil.move(away / name, tmp_path / name)
    for sql in paths:
        assert set(source.sql(sql)).isdisjoint(here.sql(sql)), sql
    for args in ([], ["--use-source", "all"]):
        output = take(source, here, *args)
        assert output.startswith("Done. 0 rows imported.") and "differences" not in output
        assert dump(here) == before


def test_a_new_video_of_a_moved_source_comes_with_its_present_path(tmp_path):
    old = make(tmp_path / "day1", "videos/a.mp4")
    new = shutil.move(old, tmp_path / "elsewhere")
    here = Host(tmp_path / "here.db", empty=False)
    create_session(here.path).close()
    source = type("Closed", (), {"path": new / "session.db"})
    assert "differences" not in take(source, here)
    assert here.sql("SELECT file_path FROM capture_videos") == [(path,) for path in inside(new, "videos/a.mp4")]
