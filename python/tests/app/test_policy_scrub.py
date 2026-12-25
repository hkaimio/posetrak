# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Capture scrubber on policy-timed captures."""
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QCheckBox, QPushButton

from app.setup.multi_video_scrubber import MultiVideoScrubber, opening_time
from app.setup.policy_scrub import PolicyScrubber, capture_sync_config
from app.ui.capture_steps import Action
from app.ui.content_panels import CapturePanel, _NewTrialDialog
from posetrak.db.db import create_session
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.time_maps import import_time_map
from posetrak.db.trial_sync import timing_name
from tests.app.conftest import REVIEW_VIDEO_FRAMES as _FRAMES
from tests.app.conftest import REVIEW_VIDEO_RATE as _RATE
from tests.app.conftest import wait_until

_OFFSET_B = 0.25  # camera b starts this much later on the shared timeline


@pytest.fixture
def videos(review_videos):
    return review_videos


def _clock(offset_s):
    return {"id": "clock", "pts_segment": 0, "rate": 1.0, "offset_s": offset_s,
            "source_kind": "manual",
            "reference": {"id": "beacon", "kind": "beacon_effective", "location": [0.0, 0.0]},
            "uncertainty": {"covariance": None, "systematic_status": "unknown"}}


def _interval(first, end, support):
    value = {"first_frame": first, "end_frame": end, "model_id": "clock",
             "support_kind": support, "evidence": "manual_anchor"}
    return value if support == "observed" else dict(value, reason="outside_tested_envelope")


def _session(tmp_path, videos):
    conn = create_session(tmp_path / "session.db")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO mocap_sessions(id,recorded_at) VALUES ('session','test')")
    conn.execute("INSERT INTO captures(id,session_id,capture_number) VALUES ('capture','session',1)")
    for video_id, (path, index, _) in videos.items():
        conn.execute(
            "INSERT INTO capture_videos(id,shot_id,camera_instance_id,file_path,"
            "first_video_frame,last_video_frame,actual_fps) VALUES (?,?,?,?,0,?,?)",
            (video_id, "capture", f"cam-{video_id[-1]}", str(path),
             len(index.ledger.frames) - 1, _RATE))
    return conn


def _import_policy(conn, videos):
    """Camera a is qualified except its first ten frames; camera b starts later."""
    intervals = {
        "video-a": [_interval(0, 10, "unqualified"), _interval(10, _FRAMES, "observed")],
        "video-b": [_interval(0, 100, "observed"), _interval(100, _FRAMES, "unqualified")],
    }
    offsets = {"video-a": 0.0, "video-b": _OFFSET_B}
    document = {
        "schema": "posetrak.time-map.v2",
        "required_capabilities": ["frame-ledger-v1", "support-intervals-v2",
                                  "spatial-reference-v1"],
        "policy": {"id": "qualified"},
        "videos": {
            video_id: {
                "camera_id": f"cam-{video_id[-1]}",
                "source_sha256": index.ledger.source_sha256,
                "ledger": index.ledger.to_dict(),
                "models": [_clock(offsets[video_id])],
                "intervals": intervals[video_id],
            }
            for video_id, (_, index, _images) in videos.items()
        },
    }
    return import_time_map(conn, "capture", document, verify_sources=False)


def _labels(scrubber):
    return [label.text() for label in scrubber._frame_labels]


def _wait_frames(qapp, scrubber):
    wait_until(qapp, lambda: not any("loading" in text for text in _labels(scrubber)))


@pytest.fixture
def policy_panel(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    config = _import_policy(conn, videos)
    queries = []
    conn.set_trace_callback(queries.append)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    panel._scrubber.load_timing()
    _wait_frames(qapp, panel._scrubber)
    yield panel, config, queries
    panel.shutdown()
    conn.close()


# -- capture panel ------------------------------------------------------


def test_policy_capture_opens_without_legacy_anchors(policy_panel):
    panel, config, queries = policy_panel
    assert isinstance(panel._scrubber, PolicyScrubber)
    assert panel._scrubber.config_id == config
    assert not any("FROM SYNC_POINTS" in sql.upper() for sql in queries)


def test_slider_includes_unqualified_frames_at_both_ends(policy_panel):
    scrubber = policy_panel[0]._scrubber
    # Camera a starts first and camera b ends last.
    low, high = scrubber.time_range_s
    assert low == 0.0
    assert high == pytest.approx(_OFFSET_B + (_FRAMES - 1) / _RATE, abs=1e-3)


def test_opens_at_the_first_time_every_camera_has_a_picture(qapp, policy_panel):
    scrubber = policy_panel[0]._scrubber
    assert scrubber.current_timestamp == pytest.approx(_OFFSET_B, abs=1e-3)
    assert scrubber.current_frames == [30, 0]


@pytest.mark.parametrize("spans, expected", [
    ([(0.0, 10.0), (2.0, 12.0), (1.0, 9.0)], 2.0),       # all three
    ([(0.0, 1.0), (2.0, 5.0), (3.0, 6.0)], 3.0),         # never all: most pictures
    ([(0.0, 1.0), (2.0, 3.0)], 0.0),                     # never two: the earliest
])
def test_opening_time(spans, expected):
    assert opening_time(spans) == expected


def test_each_camera_shows_its_native_frame_at_the_shared_time(qapp, policy_panel, videos):
    scrubber = policy_panel[0]._scrubber
    scrubber.seek_synced(_OFFSET_B + 40 / _RATE)
    _wait_frames(qapp, scrubber)
    assert scrubber.current_frames == [70, 40]  # 0.25 s is 30 frames
    for cell, video_id, ordinal in zip(scrubber._cells, ("video-a", "video-b"), (70, 40)):
        assert np.array_equal(cell._frame, videos[video_id][2][ordinal])
    assert [cell.tag for cell in scrubber._cells] == ["video-a · frame 70", "video-b · frame 40"]
    assert [(cell.badge, cell.notice) for cell in scrubber._cells] == [("", "")] * 2
    assert scrubber._cells[0].toolTip().startswith(
        f"video-a · 70 / {_FRAMES - 1} · wand seen\nRecorded 0.000")


def test_unqualified_frames_are_shown_and_labelled(qapp, policy_panel):
    scrubber = policy_panel[0]._scrubber
    scrubber.seek_synced(_OFFSET_B + 110 / _RATE)
    _wait_frames(qapp, scrubber)
    assert scrubber.current_frames == [140, 110]
    assert "· estimated, long gap\n" in scrubber._cells[1].toolTip()
    assert scrubber._cells[1].badge == ""  # estimated timing is no exception
    assert scrubber._cells[1]._frame is not None


def test_camera_without_a_frame_says_no_frame(qapp, policy_panel):
    scrubber = policy_panel[0]._scrubber
    scrubber.seek_synced(20 / _RATE)  # before camera b starts
    _wait_frames(qapp, scrubber)
    assert scrubber.current_frames == [20, None]
    assert scrubber._cells[1].tag == "video-b"
    assert scrubber._cells[1].notice == "No picture: this camera starts at 0.250 s, in 0.083 s"
    assert scrubber._cells[1]._frame is None
    scrubber.seek_synced(scrubber.time_range_s[0])  # no frame still, a longer wait
    assert scrubber._cells[1].notice.endswith("in 0.2 s")
    scrubber.seek_synced(scrubber.time_range_s[1])
    assert scrubber._cells[0].notice == "No picture: this camera ended at 1.242 s"


def test_stepping_moves_native_ordinals(qapp, policy_panel):
    scrubber = policy_panel[0]._scrubber
    scrubber.seek_synced(_OFFSET_B + 40 / _RATE)
    scrubber._on_cell_clicked(1)
    scrubber._step(1)
    assert scrubber.current_frames == [71, 41]
    scrubber._step(-10)
    assert scrubber.current_frames == [61, 31]
    assert scrubber.current_timestamp == pytest.approx(_OFFSET_B + 31 / _RATE)
    scrubber._on_cell_slider_moved(0, 5)  # unqualified frame, before camera b
    _wait_frames(qapp, scrubber)
    assert scrubber.current_frames == [5, None]
    assert "estimated, long gap" in scrubber._cells[0].toolTip()


def test_footage_bar_shows_what_each_camera_recorded_and_a_click_goes_there(
        qapp, policy_panel):
    panel = policy_panel[0]
    scrubber = panel._scrubber
    panel.resize(1000, 600)
    panel.show()
    cell_a, cell_b = scrubber._cells
    low, high = scrubber.time_range_s
    assert cell_a.footage == pytest.approx((0.0, (_FRAMES - 1) / _RATE / high, _OFFSET_B / high),
                                           abs=1e-3)
    assert cell_b.footage[:2] == pytest.approx((_OFFSET_B / high, 1.0), abs=1e-3)

    bar = cell_b.footage_rect()
    QTest.mouseClick(cell_b, Qt.MouseButton.LeftButton, pos=QPoint(bar.right(), bar.center().y()))
    assert scrubber.current_timestamp == pytest.approx(high)
    assert cell_a.footage[2] == cell_b.footage[2] == 1.0
    assert scrubber.focused_cell == 1
    # A click on the picture above the bar only focuses the camera.
    QTest.mouseClick(cell_a, Qt.MouseButton.LeftButton, pos=cell_a.rect().center())
    assert scrubber.current_timestamp == pytest.approx(high) and scrubber.focused_cell == 0


def test_one_slider_replaces_the_camera_sliders_until_asked_for(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    _import_policy(conn, videos)
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db", settings=settings)
    try:
        panel._scrubber.load_timing()
        rows = panel._scrubber._slider_rows
        assert all(row.isHidden() for row in rows)
        assert all(label.isHidden() for label in panel._scrubber._frame_labels)
        box, = [b for b in panel.findChildren(QCheckBox) if b.text() == "Show under each picture"]
        panel.resize(1000, 700)
        panel.show()
        panel._sections.open_section("advanced")
        qapp.processEvents()
        QTest.mouseClick(box, Qt.MouseButton.LeftButton)
        assert not any(row.isHidden() for row in rows)
    finally:
        panel.shutdown()
    panel = CapturePanel(conn, "capture", tmp_path / "session.db", settings=settings)
    try:  # remembered
        assert not any(row.isHidden() for row in panel._scrubber._slider_rows)
    finally:
        panel.shutdown()
        conn.close()


def test_changed_video_is_refused_in_the_cell(qapp, tmp_path, videos):
    copy = tmp_path / "video-a.mp4"
    copy.write_bytes(videos["video-a"][0].read_bytes() + b"\0")
    changed = dict(videos, **{"video-a": (copy, *videos["video-a"][1:])})
    conn = _session(tmp_path, changed)
    _import_policy(conn, changed)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        panel._scrubber.load_timing()
        panel._scrubber.seek_synced(_OFFSET_B + 40 / _RATE)
        _wait_frames(qapp, panel._scrubber)
        assert "differs from the file" in panel._scrubber._cells[0].notice
        assert panel._scrubber._cells[0]._frame is None
        assert panel._scrubber._cells[1]._frame is not None
    finally:
        panel.shutdown()
        conn.close()


def _assert_unsynchronised_pictures(panel):
    assert type(panel._scrubber) is MultiVideoScrubber and panel._scrubber.sync_table is None
    assert not any(row.isHidden() for row in panel._scrubber._slider_rows)
    assert panel._scrubber._global_slider_row.isHidden()
    assert [cell.footage for cell in panel._scrubber._cells] == [None, None]
    assert panel._steps.state.lines[0].headline.endswith("cannot be read")
    assert panel._steps.state.lines[0].level == "bad"
    assert not panel._detect_btn.isEnabled()
    assert not any(button.isEnabled() for button in panel._mark_buttons)


def test_unsupported_timing_keeps_the_pictures_and_says_why(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) "
                 "VALUES ('other','capture','policy-recording-map-v1')")
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        _assert_unsynchronised_pictures(panel)
        assert "Chaptered recordings are not supported" in panel._steps.state.lines[0].detail
        shown = panel._scrubber
        panel._refresh_sync()
        assert panel._scrubber is shown  # slider positions stay
    finally:
        panel.shutdown()
        conn.close()


def _legacy_config(conn, videos, config_id="legacy"):
    conn.execute("INSERT INTO sync_configs(id,shot_id) VALUES (?,'capture')", (config_id,))
    for video_id in videos:
        for frame in (0, _RATE):
            conn.execute(
                "INSERT INTO sync_points(sync_config_id,camera_instance_id,shot_video_id,"
                "video_frame,timestamp_s) VALUES (?,?,?,?,?)",
                (config_id, f"cam-{video_id[-1]}", video_id, frame, frame / _RATE))


def test_time_map_that_cannot_be_loaded_keeps_the_pictures(qapp, tmp_path, videos, monkeypatch):
    conn = _session(tmp_path, videos)
    config = _import_policy(conn, videos)

    def refuse(self, config_id):
        raise ValueError("The stored time map is damaged.")

    monkeypatch.setattr(SyncConfigRepository, "load_policy", refuse)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        panel._scrubber.load_timing()
        _assert_unsynchronised_pictures(panel)
        assert panel._steps.state.lines[0].detail == (
            "Cannot show this capture's timing. The stored time map is damaged.")
        shown = panel._scrubber
        panel._refresh_sync()
        assert panel._scrubber is shown and shown.parentWidget() is not None
        assert panel._scrubber.current_frames == [0, 0] and config
    finally:
        panel.shutdown()
        conn.close()


def test_legacy_capture_keeps_the_anchor_scrubber(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    _legacy_config(conn, videos)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        assert type(panel._scrubber) is MultiVideoScrubber
        assert panel._scrubber.sync_table.lookup(0.5, "video-a") == 60
        assert all(row.isHidden() for row in panel._scrubber._slider_rows)
        panel._scrubber.seek_synced(0.5)
        assert panel._scrubber._cells[0].tag == "video-a · frame 60"
        assert panel._scrubber._cells[0].footage[:2] == (0.0, 1.0)
        panel._scrubber.seek_synced(5.0)  # the anchors would extrapolate to the last frame
        assert panel._scrubber._cells[0].notice == "No picture: this camera ended at 1.242 s"
        assert panel._scrubber._cells[0]._frame is None
    finally:
        panel.shutdown()
        conn.close()


def test_refresh_follows_the_selected_configuration(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    _legacy_config(conn, videos)
    policy = _import_policy(conn, videos)
    assert capture_sync_config(conn, "capture")[0] == "legacy"  # oldest without a selection
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        conn.execute("INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('capture',?)", (policy,))
        panel._refresh_sync()
        assert isinstance(panel._scrubber, PolicyScrubber)
        shown = panel._scrubber
        panel._refresh_sync()
        assert panel._scrubber is shown  # unchanged timing is not reloaded
        assert panel._scrubber.parentWidget().layout().indexOf(shown) >= 0
        conn.execute("UPDATE capture_sync_selections SET sync_config_id='legacy'")
        panel._refresh_sync()
        assert type(panel._scrubber) is MultiVideoScrubber
        assert panel._scrubber.sync_table is not None
        assert panel._scrubber.parentWidget().layout().indexOf(panel._scrubber) >= 0
    finally:
        panel.shutdown()
        conn.close()


# -- timing config box --------------------------------------------------


def _select(conn, config_id):
    conn.execute(
        "INSERT INTO capture_sync_selections (capture_id, sync_config_id) VALUES ('capture',?) "
        "ON CONFLICT(capture_id) DO UPDATE SET sync_config_id=excluded.sync_config_id",
        (config_id,))


def _refinement_of(conn, videos, parent_id):
    """A child of *parent_id* that qualifies every frame of both cameras."""
    document = SyncConfigRepository(conn).load_policy(parent_id).clock().document
    return import_time_map(conn, "capture", {
        **document,
        "videos": {
            video_id: {**document["videos"][video_id],
                       "intervals": [_interval(0, _FRAMES, "observed")]}
            for video_id in videos
        },
        "provenance": {"parent_sync_config_id": parent_id},
    }, verify_sources=False)


def _box_items(panel):
    box = panel._config_box
    return [box.itemData(i) for i in range(box.count())]


@pytest.fixture
def refined_panel(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    parent = _import_policy(conn, videos)
    _select(conn, parent)
    child = _refinement_of(conn, videos, parent)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    panel._scrubber.load_timing()
    yield panel, conn, parent, child
    panel.shutdown()
    conn.close()


def test_config_box_defaults_to_the_selection(refined_panel):
    panel, conn, parent, child = refined_panel

    assert not panel._config_row.isHidden()
    assert _box_items(panel) == [parent, child]
    assert panel._config_box.currentData() == panel._scrubber.config_id == parent
    assert panel._config_box.currentText() == f"{timing_name(conn, parent)} · from wand · selected"


def test_choosing_a_config_reloads_the_scrubber_and_keeps_the_marks(
        qapp, refined_panel, monkeypatch):
    panel, _, parent, child = refined_panel
    scrubber = panel._scrubber
    scrubber.seek_synced(scrubber.time_range_s[1] - 0.05)
    panel._mark_start()
    start, parent_end = panel._start_s, scrubber.time_range_s[1]

    panel._config_box.setCurrentIndex(1)
    shown = panel._scrubber
    shown.load_timing()
    _wait_frames(qapp, shown)

    assert shown is not scrubber and shown.config_id == child
    assert panel._scrubber.parentWidget().layout().indexOf(shown) >= 0
    assert shown.time_range_s[1] == parent_end
    assert panel._start_s == start
    shown.seek_synced(shown.time_range_s[1])
    panel._mark_end()
    assert panel._end_s == shown.time_range_s[1]

    opened = []
    monkeypatch.setattr(_NewTrialDialog, "exec", lambda self: opened.append(
        (self._config.currentData(), self._start.value(), self._end.value())))
    panel._open_new_trial_dialog()
    assert opened == [(child, pytest.approx(start, abs=1e-3),
                       pytest.approx(panel._end_s, abs=1e-3))]


def test_refresh_keeps_the_chosen_config_until_the_selection_changes(refined_panel):
    panel, conn, parent, child = refined_panel
    panel._config_box.setCurrentIndex(1)
    shown = panel._scrubber

    newer = _refinement_of(conn, ("video-a", "video-b"), child)
    panel._refresh_sync()

    assert panel._scrubber is shown
    assert _box_items(panel) == [parent, child, newer]
    assert panel._config_box.currentData() == child

    _select(conn, newer)
    panel._refresh_sync()

    assert panel._scrubber.config_id == panel._config_box.currentData() == newer
    assert _box_items(panel) == [newer]


def test_legacy_capture_has_no_config_box(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    _legacy_config(conn, videos)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        assert panel._config_row.isHidden()
    finally:
        panel.shutdown()
        conn.close()


def test_old_timing_says_what_to_do_and_offers_a_new_analysis(qapp, tmp_path, videos, monkeypatch):
    opened = []
    monkeypatch.setattr(CapturePanel, "_open_create_wand_sync", lambda self: opened.append(1))
    conn = _session(tmp_path, videos)
    conn.execute("INSERT INTO sync_configs(id,shot_id,format) "
                 "VALUES ('old','capture','policy-time-map-v1')")
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        text = panel._steps.state.lines[0].detail
        assert "older version" in text and "Details" in text and "policy" not in text
        button, = [b for b in panel.findChildren(QPushButton)
                   if b.text() == "Find timing…" and b.property("primary")]
        button.click()
        assert opened == [1]
        for _ in range(2):  # as built, and after a window that may have changed the timing
            _assert_unsynchronised_pictures(panel)
            assert "message above" in panel._detect_btn.toolTip()
            panel._refresh_sync()
    finally:
        panel.shutdown()
        conn.close()


def test_manual_sync_is_offered_only_where_it_has_an_effect(qapp, tmp_path, videos):
    conn = _session(tmp_path, videos)
    _legacy_config(conn, videos)
    panel = CapturePanel(conn, "capture", tmp_path / "session.db")
    try:
        def manual():
            return next(b for b in panel._steps.state.timing.buttons if b.action is Action.MANUAL_TIMING)

        assert manual().disabled == ""
        config = _import_policy(conn, videos)
        conn.execute("INSERT INTO capture_sync_selections(capture_id,sync_config_id) "
                     "VALUES ('capture',?)", (config,))
        panel.take_new_timing()
        assert "No effect" in manual().disabled
    finally:
        panel.shutdown()
        conn.close()
