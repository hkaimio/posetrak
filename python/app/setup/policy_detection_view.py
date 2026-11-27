# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Read-only view of a pose detection run on a policy time map.

Each camera shows its native frame nearest to one shared time with the keypoints
the run stored for that frame ordinal. A frame whose time the map does not
qualify is shown without keypoints.
"""

import math

from app.pose.db_cache import read_detections_for_run, read_keypoints_for_run
from app.pose.frame_view import COCO_SKELETON, SkeletonDetectionOverlay
from app.setup.multi_video_scrubber import _GLOBAL_SLIDER_TICKS_PER_S, CellInfo
from app.setup.policy_scrub import PolicyScrubber
from posetrak.db.detection_producers import prepare_marker_job
from posetrak.db.trial_sync import capture_camera_labels
from posetrak.detection.pose_models import spec_for_pose_model
from posetrak.sync.policy_frames import require_detection_sources


def _skeleton_edges(pose_model):
    spec = spec_for_pose_model(pose_model)
    if spec is not None and spec.parents:
        return [(child, parent) for child, parent in enumerate(spec.parents) if parent >= 0]
    return COCO_SKELETON  # the first 17 keypoints of the COCO layouts


class PolicyDetectionView(PolicyScrubber):
    """``PolicyScrubber`` over the run's time range with the run's keypoints.

    ``span`` is a ``DetectionRunSpan``. Only full-body rows are drawn. A run
    without verified native producer records gets no keypoints: its frame
    numbers cannot be matched to the map's ordinals.
    """

    def __init__(self, conn, span, parent=None):
        job = prepare_marker_job(conn, span.capture_id, span.config_id)
        labels = capture_camera_labels(conn, span.capture_id)
        cells = sorted(
            (CellInfo(s.video_id, s.path, 1, 0.0, labels[s.video_id]) for s in job.sources),
            key=lambda cell: cell.label)
        self._span = span
        # per cell: {ordinal: (detection rows, {track id: keypoints})}
        self._found = [{} for _ in cells]
        super().__init__(cells, conn, span.config_id, parent)
        edges = _skeleton_edges(span.pose_model)
        self._keypoint_overlays = [SkeletonDetectionOverlay(edges) for _ in cells]
        for cell, overlay in zip(self._cells, self._keypoint_overlays):
            cell.set_overlays([overlay])

    def load_timing(self) -> None:
        if self.sync_table is not None:
            return
        super().load_timing()
        if self.sync_table is None:
            return
        try:
            require_detection_sources(self._conn, self._span.run_id, self.sync_table)
        except ValueError as error:
            self._status.setText(f"Cannot show this run's keypoints. {error}")
            self._status.show()
            return
        for i, info in enumerate(self._cells_info):
            self._load_keypoints(i, info.shot_video_id)
        # The slider covers the run's half-open range, not the whole capture.
        low = math.ceil(self._span.start_s * _GLOBAL_SLIDER_TICKS_PER_S)
        high = max(low, math.ceil(self._span.end_s * _GLOBAL_SLIDER_TICKS_PER_S) - 1)
        self._range_s = (low / _GLOBAL_SLIDER_TICKS_PER_S, high / _GLOBAL_SLIDER_TICKS_PER_S)
        self._global_slider.blockSignals(True)
        self._global_slider.setRange(low, high)
        self._global_slider.blockSignals(False)
        self.seek_synced(self._range_s[0])
        for i, ordinal in enumerate(self._current_frames):
            if ordinal is not None:
                self._set_label(i, self._describe(i, ordinal, "loading"))

    def _load_keypoints(self, cell_idx, video_id):
        # ponytail: the whole run is read up front; read per frame if long runs open too slowly.
        found = self._found[cell_idx]
        rows = read_detections_for_run(self._conn, self._span.run_id, video_id)
        for row in rows:
            found.setdefault(row["video_frame"], ([], {}))[0].append(row)
        for track_id in {row["track_id"] for row in rows}:
            keypoints = read_keypoints_for_run(self._conn, self._span.run_id, video_id, track_id)
            for ordinal, blob in keypoints.items():
                found.setdefault(ordinal, ([], {}))[1][track_id] = blob

    def keypoints_at(self, cell_idx, ordinal):
        """(detection rows, {track id: keypoints}) to draw; empty for an unqualified frame."""
        video_id = self._cells_info[cell_idx].shot_video_id
        if self.sync_table.frame_to_global_time(ordinal, video_id) is None:
            return [], {}
        return self._found[cell_idx].get(ordinal, ([], {}))

    def _describe(self, cell_idx, ordinal, state=None):
        text = super()._describe(cell_idx, ordinal)
        tracks = len(self.keypoints_at(cell_idx, ordinal)[1])
        time_s = self.sync_table.frame_to_global_time(ordinal, self._cells_info[cell_idx].shot_video_id)
        if tracks:
            text += f" · keypoints: {tracks} track{'' if tracks == 1 else 's'}"
        elif time_s is not None and not self._span.start_s <= time_s < self._span.end_s:
            # The frame nearest to a time at either end of the range can lie just outside it.
            text += " · outside the run's range"
        else:
            text += " · no keypoints"
        return f"{text} · {state}" if state else text

    def _on_frame_ready(self, cell_idx: int, frame_idx: int, img) -> None:
        # Overlay and image change together, so keypoints never lie on another frame.
        if self._current_frames[cell_idx] == frame_idx:
            self._keypoint_overlays[cell_idx].set_detections(*self.keypoints_at(cell_idx, frame_idx))
        super()._on_frame_ready(cell_idx, frame_idx, img)
