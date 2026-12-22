# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Which commands time their range finely first, and what they do when that is not possible."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from posetrak.analysis import fine_timing as fine
from posetrak.db.db import generate_id, open_session

from tests.cli.test_detect import _run_markers
from tests.cli.test_track import _invoke, _seed_run_prerequisites, _seed_trial_with_person


@pytest.fixture
def refined(monkeypatch):
    """The ranges that were asked for; the timing stays as it is."""
    asked = []

    def refine(session, capture_id, start_s, end_s, *, config_id, **options):
        asked.append((start_s, end_s, config_id))
        return SimpleNamespace(words="Timing: fine", sync_config_id=config_id)

    monkeypatch.setattr(fine, "refine_range", refine)
    return asked


def test_a_failure_leaves_the_timing_as_it_is(seeded_session_db_path, sync_id, monkeypatch):
    session, said = open_session(seeded_session_db_path), []

    def work(error):
        def refine(*args, **options):
            raise error
        monkeypatch.setattr(fine, "refine_range", refine)
        return fine.timing_for_work(session, "c", 0, 1, sync_id, say=said.append)

    assert work(fine.NotRefinable("no beacon")) == sync_id and not said
    assert work(RuntimeError("disk full")) == sync_id and "disk full" in said[0]
    with pytest.raises(InterruptedError):
        work(InterruptedError())
    assert fine.timing_for_work(session, "c", 0, 1, None) is None
    session.close()


@pytest.mark.parametrize("options, ranges", [
    ([], [(0.0, 10.0)]), (["--start", "2", "--end", "5"], [(2.0, 5.0)]), (["--quick-timing"], []),
])
def test_track_run(options, ranges, refined, seeded_session_db_path, tmp_path):
    from posetrak.tracker.runner import TrackerResult

    (tmp_path / "tracker").touch()
    sequence, skeleton = _seed_run_prerequisites(seeded_session_db_path)
    with patch("posetrak.cli.track.run_tracker", return_value=TrackerResult(exit_code=0, run_id=generate_id())):
        result = _invoke(["track", "run", "--sequence", sequence, "--skeleton", skeleton, "--output-dir",
                          str(tmp_path / "out"), "--binary", str(tmp_path / "tracker"), *options], seeded_session_db_path)
    assert result.exit_code == 0, result.output
    assert [r[:2] for r in refined] == ranges


@pytest.mark.parametrize("options, count", [([], 1), (["--quick-timing"], 0)])
def test_track_run_persons(options, count, refined, seeded_session_db_path, tmp_path):
    from posetrak.tracker.runner import MultiPersonResult

    (tmp_path / "tracker").touch()
    seeded = _seed_trial_with_person(seeded_session_db_path)
    with patch("posetrak.cli.track.run_multi_person_tracker",
               return_value=MultiPersonResult(exit_code=0, run_ids=[generate_id()])):
        result = _invoke(["track", "run-persons", "--trial", seeded["trial_id"], "--persons", "Alice", "--output-dir",
                          str(tmp_path / "out"), "--binary", str(tmp_path / "tracker"), *options], seeded_session_db_path)
    assert result.exit_code == 0, result.output
    assert len(refined) == count


def test_dot_detection_starts_it_and_does_not_need_it(seeded_session_db_path, capture_id, sync_id, monkeypatch):
    started = []
    monkeypatch.setattr(fine, "start_alongside",
                        lambda *args, **options: started.append(args) or SimpleNamespace(join=lambda: None))
    with patch("posetrak.detection.marker_pipeline.MarkerDetectionPipeline") as pipeline:
        camera = open_session(seeded_session_db_path).execute(
            "SELECT id FROM camera_instances WHERE label='cam1'").fetchone()[0]
        pipeline.return_value.cameras = [SimpleNamespace(camera_instance_id=camera, label="cam1")]
        pipeline.return_value.run.return_value = SimpleNamespace(detection_run_id="run", status="complete")
        result = _run_markers(seeded_session_db_path, capture_id, sync_id, "--type", "dots", "--dots-camera", "cam1")
    assert result.exit_code == 0, result.output
    assert started and started[0][1] == capture_id and started[0][4] == sync_id


def test_the_thread_beside_other_work_has_its_own_connection_and_few_threads(
        refined, seeded_session_db_path, sync_id, monkeypatch):
    said, used, refine = [], [], fine.refine_range
    monkeypatch.setattr(fine, "refine_range", lambda *args, **options: used.append(
        (options["workers"], options["threads"])) or refine(*args, **options))
    fine.start_alongside(seeded_session_db_path, "c", 1, 2, sync_id, say=said.append).join(20)
    assert refined == [(1, 2, sync_id)] and said == ["Timing: fine"]
    assert used == [(1, fine.THREADS_ALONGSIDE)]
