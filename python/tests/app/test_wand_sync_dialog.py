# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Creating a wand timing from the capture panel, on a synthetic session."""

from dataclasses import replace
import json
from pathlib import Path
import re
import threading
import time

import pytest
from click.testing import CliRunner
from PySide6.QtWidgets import QMessageBox

from app.setup.wand_sync_dialog import CreateWandSyncDialog, estimated_minutes
from app.ui.content_panels import CapturePanel
from posetrak.analysis import wand_capture, wand_demonstrator
from posetrak.cli.main import main
from posetrak.data.wand import TARGET_PATH
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.wand_analysis import (
    _bindings,
    list_wand_videos,
    selected_wand_config_id,
    store_wand_candidate,
)
from tests.app.conftest import close_window, wait_until
from tests.db.test_wand_analysis import stored_fixture, write_bundle  # noqa: F401 -- fixture
from tests.db.wand_fixture import make_bundle

_LABELS = {"v0": "cam 0", "v1": "cam 1", "v2": "cam 2"}
_TARGET = {"id": "wand-1", "dictionary": "DICT_4X4_1000", "markers": [{}], "banks": [{}]}


def _target_file(tmp_path, document=_TARGET):
    path = tmp_path / "target.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


@pytest.fixture
def wand(qapp, stored_fixture, tmp_path):  # noqa: F811
    conn, bundle, *_ = stored_fixture
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", _LABELS)
    dialog.target_edit.setText(str(_target_file(tmp_path)))
    dialog.target_edit.editingFinished.emit()
    yield dialog, conn, bundle
    if dialog._job is not None:
        dialog._job.requestInterruption()
        dialog._job.wait()
    dialog.close()


def _tick(dialog, video):
    return dialog._rows[video].tick


def _said(dialog, video):
    """What the page says of a camera, without its colour."""
    return re.sub("<[^>]*>", "", dialog._rows[video].text.text())


def _headline(dialog):
    return re.sub("<[^>]*>", "", dialog.headline.text())


def _configs(conn):
    return SyncConfigRepository(conn).list_capture_configs("capture")


def _choose_another(conn, tmp_path, selected_by):
    """Store another timing of the capture and select it, by a person ("manual") or by itself."""
    (tmp_path / "other-media").mkdir()
    write_bundle(tmp_path / "other", *make_bundle(tmp_path / "other-media", contradictory=True))
    key = store_wand_candidate(conn, "capture", tmp_path / "other")
    conn.execute("INSERT INTO capture_sync_selections(capture_id,sync_config_id,selected_by) VALUES ('capture',?,?)",
                 (key, selected_by))
    conn.commit()
    return key


def _bundle_known(monkeypatch, bundle):
    """Let a stored timing name its bundle folder, as the service records it."""
    from posetrak.db.wand_analysis import wand_qualification

    monkeypatch.setattr("app.setup.wand_sync_dialog.wand_qualification",
                        lambda conn, key: replace(wand_qualification(conn, key), bundle=str(bundle)))


def _finish(qapp, dialog):
    wait_until(qapp, lambda: dialog._job is None)


def test_inputs_built_from_the_session_pass_the_service_authentication(stored_fixture):  # noqa: F811
    conn, *_ = stored_fixture
    videos = list_wand_videos(conn, "capture")
    assert [wand_demonstrator.source_problems(v) for v in videos] == [[], [], []]

    request, sources = wand_demonstrator.capture_inputs("capture", videos, _TARGET, {})

    _bindings(conn, "capture", sources)  # membership, hashes, mode and intrinsics
    assert [v["video_id"] for v in request["videos"]] == ["v0", "v1", "v2"]
    assert request["target"] == _TARGET and request["run_id"] is None
    assert request["videos"][0]["camera_model"] == sources["v0"]["camera_model"]
    with pytest.raises(ValueError, match="One video file per camera"):
        wand_demonstrator.capture_inputs("capture", [videos[0], videos[0]], _TARGET, {})


def test_target_may_be_a_decode_request(tmp_path):
    path = _target_file(tmp_path, {"target": _TARGET, "options": {"window_s": 5.0}})

    assert wand_demonstrator.read_target(path) == (_TARGET, {"window_s": 5.0})
    assert wand_demonstrator.read_target(_target_file(tmp_path)) == (_TARGET, {})


def test_shows_what_will_be_read_and_excludes_incomplete_videos(
        qapp, stored_fixture, tmp_path):  # noqa: F811
    conn, *_ = stored_fixture
    conn.execute("UPDATE capture_videos SET sha256=NULL WHERE id='v1'")
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", _LABELS)
    table = dialog.video_table
    row = [table.item(1, c).text() for c in range(table.columnCount())]

    assert row[0] == "cam 1" and row[2] == "v1.bin" and row[3] == "100"
    assert table.item(1, 2).toolTip().endswith("v1.bin") and len(table.item(1, 2).toolTip()) > 6
    assert row[4].endswith(" s") and row[6] == "unknown"
    assert row[7] == "file hash (SHA-256) not recorded; press Check files now"
    assert not _tick(dialog, "v1").isChecked() and not _tick(dialog, "v1").isEnabled()
    assert _said(dialog, "v1") == "⚠ file hash (SHA-256) not recorded; press Check files now"
    assert dialog._page_check.indexOf(dialog.hash_row) >= 0  # the user has to act
    assert [v.video_id for v in dialog.chosen_videos()] == ["v0", "v2"]
    assert "up to 2 file(s) at once" in dialog.work_label.text()
    assert dialog.windowTitle() == "Timing" and _headline(dialog) == "Not timed yet"
    assert "Using wand: <b>T-wand</b>" in dialog.using_label.text()
    assert not dialog.details._btn.isChecked() and (dialog.width(), dialog.height()) == (720, 480)
    assert dialog.target_edit.text() == str(TARGET_PATH)  # the standard wand is filled in
    assert "t-wand-six-marker" in dialog.target_label.text()
    dialog.target_edit.setText("")
    dialog.target_edit.editingFinished.emit()
    assert not dialog.start_button.isEnabled()  # no target

    dialog.target_edit.setText(str(_target_file(tmp_path)))
    dialog.target_edit.editingFinished.emit()
    assert "wand-1" in dialog.target_label.text()
    assert "provenance: unknown" in dialog.target_label.text()
    assert dialog.start_button.isEnabled()
    _tick(dialog, "v0").setChecked(False)
    _tick(dialog, "v2").setChecked(False)
    assert not dialog.start_button.isEnabled()
    assert dialog.note_label.text() == "No camera chosen."

    dialog.target_edit.setText(str(tmp_path / "missing.json"))
    dialog.target_edit.editingFinished.emit()
    assert "missing.json" in dialog.target_label.text()
    assert "the file cannot be read" in dialog.using_label.text()
    dialog.close()


def test_a_static_target_refuses_cameras_whose_mode_has_no_readout(qapp, wand, tmp_path):
    from posetrak.db.mode_readouts import set_mode_readout

    dialog, conn, _ = wand
    assert [v.video_id for v in dialog.chosen_videos()] == ["v0", "v1", "v2"]
    beacon = tmp_path / "beacon.json"
    beacon.write_text(json.dumps(dict(_TARGET, static=True)), encoding="utf-8")
    dialog.target_edit.setText(str(beacon))
    dialog.target_edit.editingFinished.emit()

    assert "WARNING: camera mode(s) mode have no readout" in dialog.target_label.text()
    assert "has no readout" in dialog.video_table.item(0, 7).text()
    assert _said(dialog, "v0") == "⚠ no readout for its mode"
    assert "sync readout set" in dialog._rows["v0"].text.toolTip()
    assert dialog.chosen_videos() == [] and not dialog.start_button.isEnabled()

    set_mode_readout(conn, "mode", 7.6)
    dialog._refresh_videos()
    dialog.target_edit.editingFinished.emit()
    assert "Using beacon: <b>wand-1</b>" in dialog.using_label.text()
    assert "WARNING" not in dialog.target_label.text()
    assert [v.video_id for v in dialog.chosen_videos()] == ["v0", "v1", "v2"]


def test_estimate_is_bounded_by_the_longest_file_and_the_workers():
    assert estimated_minutes([60.0]) == (2.5, 4.0)
    assert estimated_minutes([60.0] * 6) == (5.0, 8.0)
    assert estimated_minutes([], quick=2) == (20 / 60, 1.0)  # whatever their length
    assert estimated_minutes([60.0], quick=1) == (2.5, 4.0)


def test_service_refusal_is_shown_verbatim(qapp, wand, monkeypatch):
    dialog, conn, _ = wand
    seen = {}

    def refuse(request, *, sources, output, **_):
        seen.setdefault("sources", set()).update(sources)
        seen["output"] = output
        raise ValueError("Ordered complete chapters required")

    monkeypatch.setattr(wand_demonstrator, "_decoder_required", lambda: None)
    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", refuse)
    output = dialog.output_edit.text()
    before = _configs(conn)

    dialog.start_button.click()
    _finish(qapp, dialog)

    assert dialog.status.text().splitlines()[0] == "Ordered complete chapters required"
    assert "Ordered complete chapters required" in dialog.message_label.text()
    assert _headline(dialog) == "⚠ Not timed" and not dialog.start_button.isHidden()
    assert seen["sources"] == {"v0", "v1", "v2"}
    assert Path(output).parent / "cameras" in seen["output"].parents
    assert dialog.output_edit.text() != "" and _configs(conn) == before
    assert dialog.start_button.isEnabled()


def test_a_result_does_not_take_the_place_of_a_persons_choice(
        qapp, wand, monkeypatch, tmp_path):
    dialog, conn, bundle = wand
    chosen = _choose_another(conn, tmp_path, "manual")
    _bundle_known(monkeypatch, bundle)
    release = threading.Event()

    def analyze(session, capture_id, *, progress, **_):
        progress({"stage": "decode"})
        progress({"stage": "scan", "video_id": "v0", "ordinal": 49, "worker": 0})
        assert release.wait(20)
        key = store_wand_candidate(session, capture_id, bundle)
        result = wand_demonstrator.summary(session, key)
        result["skipped_analyses"] = [{"sync_config_id": "old1", "reason": "old format"}]
        return result

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)

    dialog.start_button.click()
    wait_until(qapp, lambda: dialog.video_table.item(0, 1).text() == "scanning 50 %")
    assert dialog.status.text() == "Decoding the videos…"
    assert not dialog.cancel_button.isHidden() and dialog.start_button.isHidden()
    assert _tick(dialog, "v0").isHidden() and not dialog.target_edit.isEnabled()
    release.set()
    _finish(qapp, dialog)

    (config,) = [c for c in _configs(conn) if c.config_id != chosen]
    text = dialog.status.text()
    assert f"Stored timing configuration {config.config_id}." in text
    assert dialog.note_label.text() == "The capture does not use this timing yet."
    assert "Earlier analysis old1 not compared: old format" in text
    assert selected_wand_config_id(conn, "capture") == chosen
    assert not dialog.support.isHidden()
    table = dialog.support.camera_table
    assert [table.item(r, 0).text() for r in range(table.rowCount())] == list(_LABELS.values())
    assert all("%" in table.item(r, c).text() for r in range(3) for c in (2, 3, 4, 5))

    # The button leads to the stored timings with this one highlighted; selecting there is seen here.
    opened = []

    def choose(solutions):
        opened.append(solutions.current_config().config_id)
        wand_demonstrator.select(conn, "capture", config.config_id, bundle,
                                 accept_unknown_uncertainty=True, accept_excluded_intervals=True)

    monkeypatch.setattr("app.setup.wand_sync_dialog.SolutionsDialog.exec", lambda self: None)
    assert not dialog.select_button.isHidden()
    dialog.select_button.click()
    assert not dialog.select_button.isHidden()  # closed without selecting
    monkeypatch.setattr("app.setup.wand_sync_dialog.SolutionsDialog.exec", choose)
    dialog.select_button.click()
    assert opened == [config.config_id] and dialog.select_button.isHidden()
    assert dialog.note_label.text() == "The capture uses this timing."


@pytest.mark.parametrize("refusal", [None, "Wand artifact identity mismatch"])
def test_a_ready_result_is_taken_into_use_by_itself(qapp, wand, monkeypatch, refusal):
    dialog, conn, bundle = wand
    _bundle_known(monkeypatch, bundle)
    monkeypatch.setattr(wand_demonstrator, "analyze", lambda session, capture_id, **_: wand_demonstrator.summary(
        session, store_wand_candidate(session, capture_id, bundle)))
    if refusal:
        def refuse(*_, **__):
            raise ValueError(refusal)
        monkeypatch.setattr("app.setup.wand_sync_dialog.select_ready_timing", refuse)

    dialog.start_button.click()
    _finish(qapp, dialog)

    (config,) = _configs(conn)
    chosen = [tuple(r) for r in conn.execute("SELECT sync_config_id, selected_by FROM capture_sync_selections")]
    assert chosen == ([] if refusal else [(config.config_id, "daemon")])
    assert dialog.note_label.text() == ("The capture does not use this timing yet." if refusal else
                                        "The capture uses this timing.")
    assert dialog.select_button.isHidden() is (refusal is None)
    assert (f"Not taken into use: {refusal}" in dialog.status.text()) is bool(refusal)


def test_skipped_earlier_analysis_is_shown_while_running(wand):
    dialog, *_ = wand

    dialog._on_event({"stage": "skipped_analysis", "sync_config_id": "old1", "reason": "old"})

    assert dialog.status.text() == "Earlier analysis old1 not compared: old"


@pytest.mark.parametrize("close", [None, "button", "esc", "window"])
def test_cancel_and_close_stop_the_job(qapp, wand, monkeypatch, stop_question, close):
    dialog, *_ = wand
    started = threading.Event()

    def analyze(session, capture_id, *, cancelled, output, **_):
        output.mkdir(parents=True)
        started.set()
        while not cancelled():
            threading.Event().wait(0.01)
        raise InterruptedError("Wand capture cancelled")

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)
    dialog.show()
    dialog.start_button.click()
    assert started.wait(20)

    if close:
        stop_question.answer = QMessageBox.StandardButton.No
        close_window(dialog, close)
        assert dialog.isVisible() and not dialog._job.isInterruptionRequested()
        stop_question.answer = QMessageBox.StandardButton.Yes
        close_window(dialog, close)
        assert dialog.isVisible()  # stays until the job has ended
        assert stop_question.asked == ["Stop the analysis and close?"] * 2
    else:
        dialog.cancel_button.click()
        assert not stop_question.asked
    _finish(qapp, dialog)

    assert dialog.status.text().startswith(
        "Cancelled. Wand capture cancelled\nPartial files may remain in ")
    assert _headline(dialog) == "⚠ Stopped"
    assert dialog.isVisible() is (close is None)
    assert dialog.start_button.isEnabled()


def test_capture_panel_opens_the_dialog(qapp, stored_fixture, tmp_path, monkeypatch):  # noqa: F811
    conn, *_ = stored_fixture
    shown = []
    monkeypatch.setattr(CreateWandSyncDialog, "exec", lambda self: shown.append(self._labels))
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    from PySide6.QtWidgets import QPushButton
    (button,) = [b for b in panel.findChildren(QPushButton)
                 if b.text().startswith("Find") and "wand" in b.text()]

    button.click()

    assert shown == [{"v0": "camera0", "v1": "camera1", "v2": "camera2"}]
    panel.shutdown()


@pytest.mark.parametrize("way", ["button", "esc", "window"])
def test_closing_without_a_job_does_not_ask(wand, stop_question, way):
    dialog, *_ = wand
    dialog.show()

    close_window(dialog, way)

    assert not dialog.isVisible() and not stop_question.asked


def test_progress_says_whether_the_stored_first_pass_is_used(qapp, wand, monkeypatch, tmp_path):
    dialog, _, _ = wand
    seen = {}

    def analyze(conn, capture_id, *, progress, first_pass_dir, **_):
        seen["first_pass_dir"] = first_pass_dir
        progress({"stage": "first_pass", "video_id": "v0",
                  "message": "using stored first-pass result"})
        progress({"stage": "tracking", "video_id": "v0", "frames": 600})
        progress({"stage": "first_pass", "video_id": "v1",
                  "message": "analysing video (first time only)"})
        progress({"stage": "reuse_analysis"})
        raise ValueError("stop here")

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)
    dialog.start_button.click()
    _finish(qapp, dialog)

    column = [dialog.video_table.horizontalHeaderItem(c).text()
              for c in range(dialog.video_table.columnCount())].index("Progress")
    assert seen["first_pass_dir"] == tmp_path / "session.wand-analyses" / "first-pass"
    assert dialog.video_table.item(0, column).text() == (
        "using stored first-pass result; tracking, 600 frames")
    assert dialog.video_table.item(1, column).text() == "analysing video (first time only)"
    assert dialog._reused_analysis


def test_check_windows_follow_the_files_unless_the_request_sets_them(stored_fixture):  # noqa: F811
    assert wand_demonstrator.check_windows([4.0, None]) == 8
    assert wand_demonstrator.check_windows([408.0, 471.0]) == 8
    assert wand_demonstrator.check_windows([1200.0]) == 20
    videos = list_wand_videos(stored_fixture[0], "capture")

    request, _ = wand_demonstrator.capture_inputs("capture", videos, _TARGET, {})
    assert request["options"] == {"validation_windows": 8}
    request, _ = wand_demonstrator.capture_inputs(
        "capture", videos, _TARGET, {"validation_windows": 3})
    assert request["options"] == {"validation_windows": 3}


def test_the_cli_without_a_request_analyzes_what_the_dialog_does(qapp, wand, monkeypatch, tmp_path):
    dialog, conn, _ = wand
    seen = []

    def analyze(session, capture_id, *, request, sources, output, **_):
        seen.append((capture_id, request, sources, Path(output).resolve().parent))
        raise ValueError("analysis stopped by the test")

    monkeypatch.setattr(wand_demonstrator, "analyze", analyze)
    dialog.start_button.click()
    _finish(qapp, dialog)
    result = CliRunner().invoke(main, [
        "--session", str(tmp_path / "session.db"), "sync", "analyze",
        "--capture", "capture", "--target", str(tmp_path / "target.json")])

    assert result.exit_code == 1 and "analysis stopped by the test" in result.output
    from_dialog, from_cli = seen
    assert from_cli == from_dialog
    assert from_cli[1]["options"] == {"validation_windows": 8}
    assert from_cli[3] == (tmp_path / "session.wand-analyses").resolve()


def test_worker_count_follows_the_free_memory():
    four_k = [(3840, 2160)] * 6
    one = wand_capture.worker_memory_bytes(3840, 2160)
    assert 0.6 * 2**30 < one < 1 * 2**30
    assert wand_capture.workers_for_memory(four_k, 32 * 2**30) == 3
    assert wand_capture.workers_for_memory(four_k, 2 * one / wand_capture.MEMORY_SHARE) == 2
    assert wand_capture.workers_for_memory(four_k, one) == 0
    assert wand_capture.workers_for_memory(four_k[:1], 32 * 2**30) == 1


def test_short_memory_runs_fewer_files_at_once(qapp, wand, monkeypatch):
    dialog, _, _ = wand
    sizes = [(v.camera_model["width"], v.camera_model["height"]) for v in dialog.chosen_videos()]
    one = max(wand_capture.worker_memory_bytes(*size) for size in sizes)
    monkeypatch.setattr("app.setup.wand_sync_dialog._available_memory",
                        lambda: 2 * one / wand_capture.MEMORY_SHARE)
    now, most, lock = [], [], threading.Lock()

    def run(request, *, workers, **_):
        with lock:
            now.extend([1] * workers)
            most.append(len(now))
        time.sleep(0.1)
        with lock:
            now.pop()
        raise ValueError("stop here")

    monkeypatch.setattr(wand_demonstrator, "_decoder_required", lambda: None)
    monkeypatch.setattr(wand_capture, "analyze_reusable_wand_capture", run)
    dialog._update()
    assert "Only 2 file(s) at once fit in the free memory" in dialog.work_label.text()

    dialog.start_button.click()
    _finish(qapp, dialog)
    assert max(most) == 2


def test_no_start_without_memory_for_one_file(qapp, wand, monkeypatch):
    dialog, conn, _ = wand
    monkeypatch.setattr("app.setup.wand_sync_dialog._available_memory", lambda: 2**20)
    dialog._update()
    assert "Not enough free memory" in dialog.note_label.text()
    assert not dialog.start_button.isEnabled()

    before = _configs(conn)
    dialog._start()  # memory may run short between the last look and the click
    assert dialog._job is None and "Not enough free memory" in dialog.note_label.text()
    assert _configs(conn) == before


def test_a_stored_beacon_whose_tags_are_seen_is_filled_in(
        qapp, stored_fixture, tmp_path, monkeypatch):  # noqa: F811
    from posetrak.analysis import wand_targets

    conn, *_ = stored_fixture
    path = wand_targets.store_target(tmp_path / "session.db", dict(
        _TARGET, schema="sync-device.wand-target.v1", id="beacon-70", markers=[{"id": 70}]))
    searched = []

    def tags(paths, dictionaries):
        searched.append((len(paths), dictionaries))
        return {51, 70}

    monkeypatch.setattr(wand_targets, "capture_tag_ids", tags)
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", _LABELS)
    wait_until(qapp, lambda: dialog._tag_search is None)

    assert searched == [(3, {"DICT_4X4_1000"})]
    assert dialog.target_edit.text() == str(path)
    assert dialog.choice_label.text() == ("Target chosen from the markers seen in the capture: stored "
                                          "target beacon-70: 1 of its 1 markers (70) seen.")
    assert "beacon-70" in dialog.target_label.text() and dialog.start_button.isEnabled()
    assert dialog.unseen_label.isHidden()
    dialog.close()

    monkeypatch.setattr(wand_targets, "capture_tag_ids", lambda paths, dictionaries: {51})
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", _LABELS)
    assert not dialog.start_button.isEnabled()  # until the search has ended
    wait_until(qapp, lambda: dialog._tag_search is None)
    assert dialog.target_edit.text() == str(TARGET_PATH)
    assert "bundled T-wand target: no stored beacon target's markers seen" in dialog.choice_label.text()
    assert dialog.unseen_label.isHidden()  # one of the wand's markers is seen
    dialog.change_button.menu().aboutToShow.emit()
    names = [action.text() for action in dialog.change_button.menu().actions()]
    assert names == ["wand beacon-70", "wand T-wand", "From a file…"]
    dialog.change_button.menu().actions()[0].trigger()
    assert dialog.target_edit.text() == str(path) and "beacon-70" in dialog.using_label.text()
    assert dialog.choice_label.text() == "Chosen manually."
    dialog.close()

    monkeypatch.setattr(wand_targets, "capture_tag_ids", lambda paths, dictionaries: set())
    dialog = CreateWandSyncDialog(conn, tmp_path / "session.db", "capture", _LABELS)
    wait_until(qapp, lambda: dialog._tag_search is None)
    assert "None of its markers were seen" in dialog.unseen_label.text() and not dialog.unseen_label.isHidden()
    dialog.close()


def test_without_a_stored_beacon_the_dialog_takes_the_one_of_the_captures_timing(
        qapp, stored_fixture, monkeypatch, tmp_path):  # noqa: F811
    from app.setup import wand_sync_dialog

    own = tmp_path / "request.json"
    own.write_text(json.dumps(dict(target=json.loads(TARGET_PATH.read_text(encoding="utf-8")))), encoding="utf-8")
    monkeypatch.setattr(wand_sync_dialog, "timing_request", lambda conn, capture: own)
    dialog = CreateWandSyncDialog(stored_fixture[0], tmp_path / "session.db", "capture", _LABELS)
    assert dialog.target_edit.text() == str(own)
    assert "which the capture was timed with" in dialog.choice_label.text()
    dialog.close()


def test_without_a_stored_beacon_the_dialog_says_it_uses_the_wand(qapp, wand):
    dialog, *_ = wand
    assert dialog.choice_label.text() == (
        "Target: the bundled T-wand (the session has no surveyed beacon target).")


def _result(levels, reasons=(), status="ready", left_out=None, selected=True, reused=False):
    """What the service returns for cameras of these timing levels."""
    return dict(sync_config_id="new", selected_sync_config_id="new" if selected else None, reused=reused,
                qualification=dict(status=status, reasons=list(reasons)),
                cameras={c: dict(level=level) for c, level in levels.items()}, left_out=left_out or {})


@pytest.fixture
def finished(wand, monkeypatch, tmp_path):
    """Shows a result in the window, as when a run over all cameras has ended: ``show(static, **result)``."""
    dialog, *_ = wand
    monkeypatch.setattr(dialog.support, "show_config", lambda *_: None)

    class Job:
        output = tmp_path / "none"

        def wait(self):
            pass

    def show(static, videos=("v0", "v1", "v2"), **result):
        dialog._job, dialog._phase, dialog._running, dialog._static = Job(), "run", videos, static
        dialog._on_done(_result(**result))
        return dialog

    return show


def test_a_capture_with_all_cameras_timed_is_green_and_offers_no_filled_button(finished):
    cameras = [v.camera_id for v in finished(False, levels={})._videos]
    dialog = finished(False, levels=dict.fromkeys(cameras, "fine"))

    assert _headline(dialog) == "✓ Ready · 3 of 3 cameras"
    assert [_said(dialog, v) for v in _LABELS] == ["timed"] * 3
    assert dialog.note_label.text() == "The capture uses this timing."
    assert dialog.select_button.isHidden() and dialog.start_button.isHidden()
    assert not dialog.again_button.isHidden() and dialog.message_label.isHidden()

    dialog.again_button.click()
    assert dialog.again_button.isHidden() and not dialog.start_button.isHidden()
    assert not _tick(dialog, "v0").isHidden() and len(dialog.chosen_videos()) == 3


@pytest.mark.parametrize("static, word", [(True, "beacon"), (False, "wand")])
def test_a_camera_without_timing_is_amber_with_its_reason(finished, static, word):
    a, b, c = [v.camera_id for v in finished(static, levels={})._videos]
    dialog = finished(static, levels={a: "fine", b: "none", c: "coarse"}, status="partial", selected=False,
                      reasons=[f"{b}:domain0:beacon_not_seen_long_enough", f"{b}:none_timing", f"{c}:coarse_timing"])

    assert _headline(dialog) == "⚠ 2 of 3 cameras timed"
    assert [_said(dialog, v) for v in _LABELS] == [
        "timed", f"⚠ not timed: saw the {word} too briefly", "timed roughly, to about 5–10 ms"]
    assert word in dialog.message_label.text() and not dialog.message_label.isHidden()
    assert dialog.note_label.text() == "The capture does not use this timing yet."
    assert not dialog.select_button.isHidden()


def test_cameras_left_out_or_not_chosen_are_not_timed(finished):
    a, b, _ = [v.camera_id for v in finished(True, levels={})._videos]
    dialog = finished(True, videos=("v0", "v1"), levels={a: "fine"}, left_out={b: "its clock disagrees"})

    assert _headline(dialog) == "⚠ 1 of 3 cameras timed"
    assert [_said(dialog, v) for v in _LABELS] == [
        "timed", "⚠ not timed: its clock disagrees", "⚠ not timed: not chosen"]


def test_a_camera_a_person_dealt_with_is_not_missing(finished, monkeypatch):
    a, b, c = [v.camera_id for v in finished(True, levels={})._videos]
    dealt = {b: "manual sync"}
    monkeypatch.setattr("app.setup.wand_sync_dialog.dealt_with", lambda *_: dealt)
    result = dict(videos=("v0", "v1"), levels={a: "fine", b: "none"}, reasons=[f"{b}:none_timing"])
    dialog = finished(True, **result)
    assert _headline(dialog) == "⚠ 1 of 3 cameras timed, 1 manual sync"
    assert [_said(dialog, v) for v in _LABELS] == ["timed", "manual sync", "⚠ not timed: not chosen"]
    dealt[c] = "left out"
    dialog = finished(True, **result)
    assert _headline(dialog) == f"✓ Ready · 1 of 3 cameras, 1 manual sync, {_LABELS['v2']} left out"
    assert _said(dialog, "v2") == "left out"


def test_a_result_that_cannot_be_used_offers_no_use(finished):
    a, *_ = [v.camera_id for v in finished(True, levels={})._videos]
    dialog = finished(True, levels={a: "fine"}, status="needs-attention", selected=False,
                      reasons=["fewer_than_two_timed_cameras"])

    assert _headline(dialog) == "⚠ This timing cannot be used"
    assert dialog.select_button.isHidden() and "at least two cameras" in dialog.message_label.text()


def test_one_bar_per_camera_counts_both_passes(wand):
    dialog, *_ = wand
    dialog._phase, dialog._running = "run", ("v0", "v1")
    for percent in (50, 100, 20):
        dialog._on_event({"stage": "decode", "video_id": "v0", "percent": percent, "passes": 2})

    assert dialog._rows["v0"].bar.value() == 60 and _said(dialog, "v0") == "60 %"
    assert _said(dialog, "v1") == "waiting" and _said(dialog, "v2") == "not chosen"
    assert dialog._rows["v2"].bar.isHidden() and _headline(dialog) == "Timing… 30 %"
    dialog._on_event({"stage": "finished", "video_id": "v0", "status": "fine_decoded"})
    assert _said(dialog, "v0") == "done" and dialog._rows["v0"].bar.value() == 100


def test_with_a_beacon_only_cameras_without_timing_are_read_unless_whole_videos_are_wanted(
        qapp, wand, monkeypatch, tmp_path):
    from posetrak.analysis import whole_fallback
    from posetrak.db.mode_readouts import set_mode_readout

    dialog, conn, _ = wand
    asked = []

    def readings(session, capture_id, request, sources):
        asked.append(dialog.whole_check.isChecked())
        return {"v0": "timed", "v1": "whole", "v2": "whole"} if asked[-1] else {
            "v0": "timed", "v1": "quick", "v2": "quick"}

    assert not dialog.whole_check.isEnabled()  # a moving wand is always read whole
    monkeypatch.setattr(whole_fallback, "readings", readings)
    set_mode_readout(conn, "mode", 7.6)
    path = _target_file(tmp_path, dict(_TARGET, static=True))
    dialog._use_target(path)

    assert dialog.whole_check.isEnabled() and not dialog.whole_check.isChecked()
    assert _said(dialog, "v0") == "timed" and _said(dialog, "v1") != "timed"
    assert dialog.note_label.text() == "About 1 min." and "2 camera(s) quickly, 0 whole" in dialog.work_label.text()
    dialog._update()
    assert set(asked) == {False} and len(asked) == 1  # not looked up again without a change
    dialog.whole_check.setChecked(True)
    assert asked[-1] and "0 camera(s) quickly, 2 whole" in dialog.work_label.text()

    seen = []

    def analyze(session, capture_id, *, request, **_):
        seen.append(request)
        raise ValueError("stop here")

    monkeypatch.setattr(whole_fallback, "analyze", analyze)
    dialog.start_button.click()
    _finish(qapp, dialog)
    assert "quick" not in seen[0]["options"] and len(seen[0]["videos"]) == 3


def test_a_camera_that_is_read_whole_after_all_starts_its_bar_again(wand):
    dialog, *_ = wand
    dialog._phase, dialog._running = "run", ("v0",)
    dialog._on_event({"stage": "finished", "video_id": "v0", "status": "not_decoded"})
    dialog._on_event({"stage": "whole_instead", "video_id": "v0", "message": "read whole: its quick timing failed"})
    assert _said(dialog, "v0") == "0 %"
    dialog._on_event({"stage": "decode", "video_id": "v0", "percent": 50, "passes": 2})
    assert _said(dialog, "v0") == "25 %"
