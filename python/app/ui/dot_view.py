# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Dot view of the main application: check and correct which marker slot each dot tracklet is.

The view is in the person and object views, behind the switch "Person tracks | Dots"
(:class:`DotSwitch`). It has

* every camera's frame at the playhead, one of them large (the focused camera) and the others
  beside it; clicking another makes it the large one, the time and the selected tracklet stay. Each
  camera zooms with the wheel and pans by dragging, and keeps its view while the time changes;
  "follow selection" keeps the focused camera's view on the selected dot, and Z returns to the whole
  frame. The dots are rings labelled with their slot; clicking one selects the tracklet and
  right-clicking opens its menu. Where the selected dot is seen in the focused camera, the other
  cameras mark the dots that meet it in 3D (a help to look; nothing is assigned): a solid cyan ring where
  at least one more camera has a dot on the same point, a thin dotted one where only the dot's own
  camera does, which two cameras alone cannot tell from a chance;
* the play row under the camera views: step buttons, Play, the time as seconds and the frame of the
  focused camera, the speed while playing, and zoom buttons. Playing shows a time only when every camera's
  frame for it has been decoded (:class:`app.setup.policy_scrub.PolicyPlayback`, as in the person view), so
  no camera shows "decoding…" and a computer that cannot keep up plays slower. A run timed by a time map
  is served by the person view's ``PolicyFrameService`` (whole frames by native ordinal): while playing the
  frames are decoded at the width the panes draw (:func:`play_width`: at least ``PLAY_WIDTH``, at most
  ``PLAY_WIDTH_MAX``), on pause the limit is lifted and the time shown is requested again in full, so a
  zoomed pane is sharp within a fraction of a second. Rings are placed in native pixels, so they do not
  depend on the decoded width. The sheet zooms with
  Ctrl+wheel around the playhead, scrolls its rows with the plain wheel and its time with the scrollbar, and
  a drag in its ruler scrubs (:mod:`app.ui.timeline_nav` holds the rules shared with the keypoint timeline,
  among them the ruler's ticks: 0.5 s, 0.1 s and frames as the view zooms in);
* the controls in three rows: *View* (what is shown: camera, unassigned, predicted places, follow selection,
  mask filter, subjects, the layout), *Tools* (walking and deciding) and the refit row;
* the layout, chosen in the View row and remembered: the dope sheet beside the cameras, on their left (the
  default), below them as in the person view, or in a window of its own for a second monitor. Beside the cameras and in
  its own window the sheet does not span the view, so a timeline strip (:class:`app.ui.dot_timeline.TimeStrip`,
  the sheet's time window and the playhead) spans the whole width under the cameras and the play row;
* the dope sheet of the focused camera (:mod:`app.ui.dot_timeline`) with the slot rows of the
  subjects chosen, ranges and the progress table. A dashed amber outline on a slot's row is a stretch
  in which the slot should be seen by the camera and no tracklet is on it; clicking it puts the
  playhead there and shows in the frame where the dot is expected, so that a dot the detection missed
  can be found; they are recomputed in a worker thread after a decision, the cameras one after another with
  the focused one first, and the previous ones stay until the new are ready. The mask filter shows only the dots on, or off, the subject's mask. Selecting a bar centres
  the zoomed camera crops on the dot (on the dots that meet it in the other cameras) unless it is in them
  already; panning a crop stops at the image edge with a black margin;
* the line under the view says what can be done with the selected tracklet: its likely slots,
  flags, the changes the refit made;
* the box above that line says what is known about the tracklet: the mask screen and each fact with its mark
  (:mod:`app.ui.dot_model`);
* the "Showing" selector: proposals and decisions, a tracking run or a frozen truth set. The cameras, the
  dope sheet, the box and the hover texts all ask :class:`app.ui.dot_model.TrackletView` about the source
  chosen, so they say the same; a source that has nothing to say says so.

Edits are stored per trial (:mod:`posetrak.markers.review`). "Assign to" begins with the numbered
likely slots (:func:`app.ui.dot_timeline.likely_slots`), followed by every slot under its bone.

Keys (when the view has the focus):
    N       next undecided tracklet (or part) with a proposal on the slot row being walked
    M       first undecided one of the next slot row
    C       like N, among those whose proposal is not high confidence
    A       accept the proposal; on a changed one: the change is right
    R       revert a changed proposal to the previous one
    F       clear the flags of the part under the playhead
    1-8     assign the likely slot of that number
    Space   list of all slots with a filter box; assign
    S       split at the playhead
    W       split off the stretch that may be another dot and assign it there
    U       next undecided tracklet (or part) without a slot in the focused camera
    Delete  not a marker; with several selected, all of the undecided ones
    O       marker of another subject
    P       play the selected tracklet or part in a loop; again to stop
    Ctrl+Z  undo
    Z       whole frame in the focused camera
    Left, Right  step a frame; with Shift ten frames
    Enter   play on from the playhead (again to stop); the Play button does the same

Deciding leaves the selection and the playhead where they are, so that the decision can be
checked on the frames around it; N, M and C move on. N and C walk one slot row of the focused
camera in time order, then the next row down the sheet, then the next camera; with "all cameras by
time" they go through all cameras and slots by time instead, M going to the next slot row either way.
U walks every undecided part without a slot of the focused camera, so that false detections can be
marked one after another with Delete. Several parts are selected by dragging a box over the bars
and Ctrl+click; Delete then marks the undecided ones as not a marker, in bulk and as one action.
"""
from __future__ import annotations

import bisect
import math
import sqlite3
import traceback
from itertools import combinations

from PySide6.QtCore import QPointF, QRectF, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QScrollBar, QCheckBox, QComboBox, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMenu, QMessageBox, QProgressBar, QPushButton, QSpinBox, QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QToolTip,
    QVBoxLayout, QWidget,
)

from app.fine_timing import FineTiming, SkipButton
from app.pose.frame_service import FrameService
from app.setup.policy_scrub import PLAY_WIDTH
from app.ui.image_view import area_radius_img, fit_across, slid_view, wheel_view
from posetrak.detection.dot_check import WHY_LINE_CHARS

WHY_REST_MS = 400               # the pointer rests this long over a detail before the detector is asked
from app.ui.timeline_nav import STEP_FRAMES, STEP_FRAMES_SHIFT, ZOOM_IN, ZOOM_OUT, fmt_time
from app.ui.dot_timeline import (
    DISAGREE_COLOUR, EDIT_COLOUR, EMPTY_COLOUR, FAR, MISSED, PROPOSAL_COLOURS, RANGE_COLOURS,
    RUN_COLOUR, SECTION_OF, TRUTH_COLOUR, UNSEEN,
    DopeSheet, Groups, RefitThread, ReviewData, SlotPicker, TimeStrip, Tracklet,
)
from app.ui.dot_model import CALIBRATION_NAME, NOT_RECORDED, REVIEW_NAME
from posetrak.markers import dot_outcomes, dotview, fit
from posetrak.markers.review import Edit, load_proposals
from posetrak.subject.markers import calibration_proposal_sets
from posetrak.markers.ranges import Range
from posetrak.markers.tracklets import SubjectMasks


def data_for(conn: sqlite3.Connection, trial_id: str, detection_run_id: str) -> ReviewData:
    """The review data of a detection run: one subject's, or all subjects' where the proposals are of
    several.

    Raises
    ------
    ValueError
        Where the run has no proposals, or a subject has no placement set to start from.
    """
    conn.row_factory = sqlite3.Row
    found = [r[0] for r in conn.execute(
        "SELECT DISTINCT subject_id FROM dot_assignment_proposals WHERE detection_run_id=?", (detection_run_id,))]
    if not found:
        raise ValueError("this detection run has no dot proposals: make some with 'posetrak markers propose'")
    if len([s for s in found if s is not None]) > 1:
        from app.ui.dot_timeline_subjects import JointReviewData

        return JointReviewData(conn, trial_id, detection_run_id, [(s, None) for s in found if s is not None])
    return ReviewData(conn, trial_id, detection_run_id, None)


def warm_clock(data: ReviewData, progress=None) -> None:
    """Make every camera's clock answer ``frame_at`` quickly: the first one builds the camera's table of
    frame times. The table belongs to the thread that made the time
    map and cannot be built on another, so this runs on the calling thread; *progress(done, total)* is
    called between the cameras so that the caller can show it and keep the window alive."""
    cams = list(data.tracklets)
    for i, cam in enumerate(cams):
        if progress is not None:
            progress(i, len(cams))
        data.frame_at(cam, data.time_of(cam, min((t.first_frame for t in data.tracklets[cam].values()), default=0)))
    if progress is not None:
        progress(len(cams), len(cams))


def dot_runs(conn: sqlite3.Connection, capture_id: str) -> list[tuple[str, str, int, str]]:
    """(trial id, detection run id, proposals, label) of the dot runs of a capture: those with proposals first,
    newest proposals first, then the complete dot runs without proposals, newest first. The trial is the run's,
    else the one the run's decisions or ranges belong to, else the capture's only trial."""
    from posetrak.db.run_names import detection_run_kind, dot_run_label

    counts = {r[0]: r[1] for r in conn.execute(
        "SELECT dr.id, COUNT(*) FROM detection_runs dr JOIN dot_assignment_proposals p"
        " ON p.detection_run_id=dr.id WHERE dr.shot_id=? GROUP BY dr.id ORDER BY MAX(p.created_at) DESC",
        (capture_id,))}
    order = list(counts) + [r[0] for r in conn.execute(
        "SELECT id, detector_type, config_json FROM detection_runs WHERE shot_id=? AND status='complete'"
        " AND detector_type='aruco' ORDER BY created_at DESC", (capture_id,))
        if r[0] not in counts and detection_run_kind(r[1], r[2]) == "Dots"]
    out = []
    for run_id in order:
        name, own_trial, start, end = conn.execute(
            "SELECT name, trial_id, time_start_s, time_end_s FROM detection_runs WHERE id=?", (run_id,)).fetchone()
        trial = own_trial or next(iter(
            [x[0] for x in conn.execute("SELECT DISTINCT trial_id FROM dot_assignment_edits WHERE detection_run_id=?",
                                        (run_id,))]
            + [x[0] for x in conn.execute("SELECT DISTINCT trial_id FROM dot_review_ranges WHERE detection_run_id=?",
                                          (run_id,))]
            + [x[0] for x in conn.execute("SELECT id FROM trials WHERE capture_id=?", (capture_id,))]), None)
        if trial is not None:
            n = counts.get(run_id, 0)
            out.append((trial, run_id, n, dot_run_label(name, run_id, start, end, n)))
    return out


def proposal_inputs(conn: sqlite3.Connection, capture_id: str, run_id: str | None = None,
                    subjects: set[str] | None = None) -> tuple[dict | None, str]:
    """What proposals for a dot run of a capture (by default its newest) would be made from: the arguments of
    ``propose_from_sets``, or None with the reason. Both are empty where there is nothing to make: the run has
    proposals already, or has no dots. Each subject of the capture (of *subjects* where given) takes its newest
    placement set and the tracking run that covers most of the dots' time."""
    from app.ui.marker_windows import _intersect, subjects_of
    from posetrak.markers import coverage, placements

    dots = next(iter(c for c in coverage.dot_candidates(conn, capture_id) if run_id in (None, c.id)), None)
    if dots is None or not dots.spans or conn.execute(
            "SELECT 1 FROM dot_assignment_proposals WHERE detection_run_id=? LIMIT 1", (dots.id,)).fetchone():
        return None, ""
    spans, sets, poses = dots.spans, [], []
    for subject, _name, _kind in subjects_of(conn, capture_id):
        if subjects is not None and subject not in subjects:
            continue
        set_id = placements.newest_set(conn, subject)
        candidates = coverage.pose_candidates(conn, capture_id, subject, dots.sync_id) if set_id else []
        if not candidates:
            continue
        pose = coverage.choose(candidates, dots.spans[0][0], dots.spans[-1][1])[0]
        both = _intersect(spans, pose.spans)
        if both:
            spans = both
            sets.append(set_id)
            poses.append(pose.id)
    if not sets:
        return None, ("proposals need calibrated markers (Calibrate markers…) and a tracking run over the "
                      "time of the dots")
    t0, t1 = coverage.covered_part(spans, spans[0][0], spans[-1][1], minimum_s=0.0)
    return {"set_ids": sets, "detection_run": dots.id, "pose_runs": poses, "t0": t0, "t1": t1}, ""


_proposal_jobs: set = set()         # keeps a job's thread alive when its panel is closed


def nearest_position(tr: Tracklet, frame: int, extend: bool = False):
    """Where the tracklet's dot is at *frame*: the detection itself, or across a dropout of up to
    three frames the nearest one. Outside the frames the tracklet was detected in there is none,
    unless *extend* (to keep the view on the selection when the playhead is past its ends)."""
    frames = tr.frames
    if frame in frames:
        return frames[frame]
    order = sorted(frames)
    if not order or not (extend or order[0] <= frame <= order[-1]):
        return None
    k = bisect.bisect_left(order, frame)
    near = [order[i] for i in (k - 1, k) if 0 <= i < len(order) and (extend or abs(order[i] - frame) <= 3)]
    return frames[min(near, key=lambda f: abs(f - frame))] if near else None


PLAY_TEXT, PAUSE_TEXT = "\u25b6 Play", "\u23f8 Pause"

# Where the dope sheet is relative to the camera views (remembered between sessions).
LAYOUT_STACKED, LAYOUT_SIDE, LAYOUT_WINDOW = "stacked", "side", "window"
LAYOUT_KEY = "dot_view/layout"
EMPTIES_KEY = "dot_view/predicted_places"


def _settings() -> QSettings:
    """The application's settings; tests replace this."""
    from app.ui.main_window import _SETTINGS_APP, _SETTINGS_ORG
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


class SheetWindow(QWidget):
    """The dope sheet in a window of its own, for a second monitor; closing it puts the sheet back."""

    closed = Signal()

    def closeEvent(self, e) -> None:
        self.closed.emit()
        e.ignore()



# Mask flags per (session file, detection run, segmentation run, labels, revision): switching mode,
# camera or subject, or reopening the view, does not compute them again; a new revision is a new key.
_FLAG_CACHE: dict[tuple, dict] = {}


class DotAids:
    """What the frames and the sheet show besides the tracklets: empty outlines, the mask filter and
    the dots of other cameras that meet the selected one. Each is available only where its inputs are:
    outlines need the placements and pose run of a refit, the mask filter a proposal pass made with a
    mask, and the meeting dots the cameras' calibration."""

    def __init__(self, data: ReviewData, refitter: fit.Refitter | None) -> None:
        self.data, self.refitter = data, refitter
        self.why_no_outlines = "" if refitter is not None else "no placements or pose run to predict the slots from"
        self._tables: dict[str, tuple] = {}
        self._empties: dict[str, list] = {}          # the last stretches found per camera, possibly stale
        self._fresh: set[str] = set()                 # the cameras whose stretches follow the latest decisions
        self._generation = 0                          # counts the changes of decisions
        self.background = False                       # True: a worker computes the stretches, never the caller
        # (frames on the mask, frames with a mask) per tracklet; None until computed
        self._flags: dict[tuple[str, int], tuple[int, int]] | None = None
        self.mask_share = dotview.MASK_SHARE            # on the mask from this share of its frames
        self._masks = None
        self._mask_key = None
        self._mask_args = (("",) + (None,) * 4)
        self.states = getattr(refitter, "states", None)
        try:
            source = dotview.mask_source(data.conn, data.detection_run_id)
        except (AttributeError, sqlite3.Error):      # no session behind the data, or one without the table
            source = None
        if source is not None:
            run, revision, labels = source
            if labels:
                native = {r[0]: (r[1], r[2]) for r in data.conn.execute(
                    "SELECT cv.id, COALESCE(ic.image_width, cm.width_px), COALESCE(ic.image_height, cm.height_px)"
                    " FROM capture_videos cv LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id"
                    " LEFT JOIN intrinsics_calibrations ic ON ic.id = cv.intrinsics_calibration_id"
                    " WHERE cv.id IN (%s)" % ",".join("?" * len(data.svid_by_cam)), tuple(data.svid_by_cam.values()))}
                try:
                    self._masks = SubjectMasks(data.conn, run, tuple(labels.values()), 8.0, native, revision=revision)
                except (sqlite3.Error, ValueError):
                    self._masks = None
                else:
                    path = next((r[2] for r in data.conn.execute("PRAGMA database_list") if r[1] == "main"), "")
                    self._mask_args = (path, run, tuple(labels.values()), native, self._masks.revision)
                    self._mask_key = (path, data.detection_run_id) + self._mask_args[1:3] + (self._masks.revision,)
                    self._flags = _FLAG_CACHE.get(self._mask_key)

    @property
    def has_mask(self) -> bool:
        return self._masks is not None

    def invalidate(self) -> None:
        """Decisions changed which tracklet holds which slot. The stretches found before stay for display until
        recomputed."""
        self._generation += 1
        self._fresh = set()
        if not self.background:
            self._empties = {}

    @property
    def flags_ready(self) -> bool:
        return self._flags is not None

    def wanted_flags(self) -> dict:
        """What :meth:`compute_flags` needs, taken on the calling thread: {(camera, tracklet id): (video, frames)}."""
        return {(cam, tid): (self.data.svid_by_cam[cam], dict(t.frames))
                for cam, mine in self.data.tracklets.items() for tid, t in mine.items()}

    def compute_flags(self, wanted: dict, progress=None, cancelled=None) -> bool:
        """The mask flags of all tracklets of all cameras, each mask decoded once. Reads the masks through
        a connection of its own where the session is a file, so that it may run on a worker thread.
        Returns False if cancelled."""
        masks = self._masks
        if self._mask_args[0]:
            path, run, labels, native, revision = self._mask_args
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                masks = SubjectMasks(conn, run, labels, 8.0, native, revision=revision)
                flags = dotview.mask_hits_all(masks, wanted, progress, cancelled)
            finally:
                conn.close()
        else:
            flags = dotview.mask_hits_all(masks, wanted, progress, cancelled)
        if flags is None:
            return False
        self._flags = flags
        if self._mask_key is not None:
            _FLAG_CACHE[self._mask_key] = flags
        return True

    def on_mask(self, t: Tracklet) -> bool | None:
        """Whether the tracklet lies on the subject's mask; None without a mask for its frames, or while
        the flags are still being computed."""
        if self._flags is None:
            return None
        return dotview.on_mask(self._flags.get((t.camera_id, t.tracklet_id)), self.mask_share)

    def keep(self, mode: int):
        """Filter for the shown tracklets: 0 all, 1 those on the mask, 2 those off it; a tracklet with no
        mask to judge by is shown in all modes."""
        if mode == 0 or self._masks is None:
            return None
        return lambda t: (lambda on: on is None or on == (mode == 1))(self.on_mask(t))

    # --- empty outlines ----------------------------------------------------------------------

    def _table(self, cam: str):
        if cam not in self._tables:
            r = self.refitter
            mine = self.data.tracklets[cam].values()
            frames = dotview.sampled_frames(min(t.first_frame for t in mine), max(t.last_frame for t in mine))
            table = fit._Table(r.pose, r.states, r.names, r.sync, r.clock.svid_by_cam, {cam: set(frames)})
            table.place({n: r.saved.get(n) or r.priors.get(n) for n in r.names
                         if r.saved.get(n) or r.priors.get(n)})
            self._tables[cam] = (table, frames)
        return self._tables[cam]

    def job(self, cam: str) -> tuple:
        """What :meth:`run_job` needs to find the empty stretches of *cam*, taken on the calling (GUI) thread
        from the state the decisions are in now."""
        occupied: dict[str, set[int]] = {}
        dots: dict[str, dict[int, tuple[float, float]]] = {}     # the dots to trust as the slot's own
        for t in self.data.tracklets[cam].values():
            for f0, f1, slot, origin in self.data.segments_of(t):
                if slot is not None and slot not in SECTION_OF:
                    occupied.setdefault(slot, set()).update(range(f0, f1 + 1))
                    if origin == "edit" or t.proposal.confidence == "high":
                        dots.setdefault(slot, {}).update((f, xy) for f, xy in t.frames.items() if f0 <= f <= f1)
        seen = {slot: (sorted(d), [d[f] for f in sorted(d)]) for slot, d in dots.items()}
        s = self.refitter.states[cam]
        size = (2 * float(s.K_orig[0, 2]), 2 * float(s.K_orig[1, 2]))
        names = self.refitter.names
        slots = [n for n in names if self.data.visible(n) and self.data.group_of.get(n) is not None]
        return occupied, seen, size, slots

    def run_job(self, cam: str, job: tuple) -> list:
        """The stretches of *cam* in which a shown slot should be seen and no tracklet is on it. Reads nothing
        the decisions change, so it may run on a worker thread."""
        occupied, seen, size, slots = job
        table, frames = self._table(cam)
        return dotview.empty_spans(table, cam, slots, frames, occupied, size, seen=seen)

    def empties(self, cam: str) -> list:
        """Stretches of the camera in which a shown slot should be seen and no tracklet is on it. With
        :attr:`background` set they are only looked up (the last ones found, none before the first pass has
        reached the camera); otherwise they are computed here when decisions have changed them."""
        if self.states is None or not self.data.tracklets.get(cam):
            return []
        if not self.background and cam not in self._fresh:
            self._empties[cam] = self.run_job(cam, self.job(cam))
            self._fresh.add(cam)
        return self._empties.get(cam, [])

    def stale(self) -> list[str]:
        """The cameras whose empty stretches predate the last decision."""
        return [c for c in self.data.tracklets if c not in self._fresh and self.data.tracklets[c]]

    def store(self, cam: str, spans: list, generation: int) -> bool:
        """Take the stretches a worker found, if no decision was made since it took its job."""
        if generation != self._generation:
            return False
        self._empties[cam] = spans
        self._fresh.add(cam)
        return True

    def empty_at(self, cam: str, frame: int) -> list[tuple[str, tuple[float, float]]]:
        """(slot, expected distorted pixel) of the empty outlines holding *frame*."""
        out = []
        for span in self.empties(cam):
            if span.first_frame <= frame <= span.last_frame:
                near = min(span.pixels, key=lambda f: abs(f - frame))
                out.append((span.slot, span.pixels[near]))
        return out

    # --- the dots that meet the selected one ----------------------------------------------------

    def meets(self, t: Tracklet | None, frame: int, cam: str) -> dict[tuple[str, int], int]:
        """The (camera, tracklet) whose dot at the moment of *frame* of *cam* meets the selected one's, with
        the number of cameras that agree (see :func:`posetrak.markers.dotview.meeting`)."""
        if t is None or self.states is None or t.camera_id != cam:
            return {}
        xy = nearest_position(t, frame)
        if xy is None:
            return {}
        at = self.data.time_of(cam, frame)
        others = {}
        for other, mine in self.data.tracklets.items():
            if other == cam or other not in self.states:
                continue
            f = self.data.frame_at(other, at)
            found = [(tid, p) for tid, tr in mine.items() if (p := nearest_position(tr, f)) is not None]
            others[other] = found
        return dotview.meeting((cam, xy), others, self.states)


class EmptiesThread(QThread):
    """Finds the empty stretches of the cameras (see :meth:`DotAids.run_job`) off the GUI thread, the
    focused camera first, so that a decision does not hold the window while every camera's are redone."""

    found = Signal(str, object, int)         # camera, stretches, generation of the decisions they follow

    def __init__(self, aids: DotAids, cameras: list[str], parent=None) -> None:
        super().__init__(parent)
        self.aids, self._stop = aids, False
        self.jobs = [(cam, aids.job(cam), aids._generation) for cam in cameras]

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        for cam, job, generation in self.jobs:
            if self._stop:
                return
            try:
                self.found.emit(cam, self.aids.run_job(cam, job), generation)
            except Exception:  # noqa: BLE001  - a camera without outlines is shown without them
                traceback.print_exc()


class MaskFlagThread(QThread):
    """Computes the mask flags of all tracklets off the GUI thread."""

    progress = Signal(int, int)
    done = Signal(bool)                 # False: cancelled, or failed

    def __init__(self, aids: DotAids, parent=None) -> None:
        super().__init__(parent)
        self.aids, self.wanted, self._stop = aids, aids.wanted_flags(), False

    def cancel(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            self.done.emit(self.aids.compute_flags(self.wanted, self.progress.emit, lambda: self._stop))
        except Exception:               # the filter then shows everything, as without a mask
            traceback.print_exc()
            self.done.emit(False)


class ShowingBox(QComboBox):
    """The "Showing" selector: *sources* gives (text, source) pairs, read again each time the list is opened, so
    that a run or truth set made meanwhile is there."""

    def __init__(self, sources, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sources = sources
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(24)
        self.setFocusPolicy(Qt.NoFocus)
        self.setToolTip("What the camera views, the dope sheet and the box below them show")
        self.fill()

    def fill(self) -> None:
        current = self.currentData()
        self.blockSignals(True)
        self.clear()
        for text, source in self.sources():
            self.addItem(text, source)
        self.setCurrentIndex(max(0, next((i for i in range(self.count()) if self.itemData(i) == current), 0)))
        self.blockSignals(False)

    def showPopup(self) -> None:
        self.fill()
        super().showPopup()


class RunLoadThread(QThread):
    """Reads a tracking run's outcome rows off the GUI thread."""

    done = Signal(str, object)          # run id, RunOutcomes or the exception

    def __init__(self, path: str, run_id: str, subjects: set, parent=None) -> None:
        super().__init__(parent)
        self.path, self.run_id, self.subjects = path, run_id, subjects

    def run(self) -> None:
        try:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            try:
                found = dot_outcomes.load_run(conn, self.run_id, self.subjects)
            finally:
                conn.close()
        except Exception as error:      # said in the box; the review goes on without the run
            traceback.print_exc()
            found = error
        self.done.emit(self.run_id, found)




class CameraPane(QWidget):
    """One camera's frame at the playhead with the dots of the camera as rings; its own zoom and pan."""

    tracklet_picked = Signal(object)
    context_requested = Signal(object, object)
    hovered = Signal(str, float, float, object)                 # camera, x, y (picture pixels), slot of an outline or None
    clicked = Signal()                                          # a left click anywhere in the picture
    dot_hovered = Signal()                                      # the pointer is on a dot's ring: no "why" question
    focus_requested = Signal(str)
    view_changed = Signal()
    FOLLOW_VIEW = 360.0          # source pixels across when following the selection with no zoom set

    def __init__(self, data: ReviewData, service: FrameService, aids: DotAids, camera: str) -> None:
        super().__init__()
        self.data, self.service, self.aids, self.camera = data, service, aids, camera
        self.setFocusPolicy(Qt.ClickFocus)          # the review's keys (Z among them) are the view's shortcuts
        self.t, self.selection, self.meeting = 0.0, None, {}
        self.focused, self.follow, self.keep, self.playing = False, False, None, False
        self.sheet: DopeSheet | None = None                 # says what the tracking run shown gave each dot
        self.show_none, self.show_empties = True, True      # see DotView.none_box, DotView.empties_box
        self.view: list[float] | None = None        # [centre x, centre y, source pixels across]; None: whole frame
        self.looking: tuple[str, float, float] | None = None     # slot, x, y of a place to look at
        self._rings: list[tuple[QPointF, Tracklet]] = []
        #: tracklet id -> (label, label of a differing decision or None) drawn at the last paint
        self.drawn: dict[int, tuple[str, str | None]] = {}
        self._outlines: list[tuple[QPointF, str]] = []
        self._press: QPointF | None = None
        self._moved = False
        self._cursor: QPointF | None = None             # where the area of a "why" question is drawn
        self._decoded: tuple[bytes, QImage] | None = None       # the last picture decoded, for repaints that only move the circle
        self.setMinimumSize(120, 90)
        self.setMouseTracking(True)

    # --- view -----------------------------------------------------------------------------------

    def _frame(self) -> tuple | None:
        return self.service.get(self.data.svid_by_cam[self.camera], self.data.frame_at(self.camera, self.t))

    def _fit(self, got) -> float:
        """Source pixels across the pane when the whole frame is aspect-fitted into it, whatever its shape."""
        return fit_across(got[5], got[6], self.width(), self.height())

    def _geometry(self, got) -> tuple[float, float, float, float]:
        """(centre x, centre y, source pixels across, widget pixels per source pixel) of what is drawn."""
        _, _, _, sx, sy, sw, sh = got
        cx, cy, across = sx + sw / 2, sy + sh / 2, self._fit(got)
        if self.view is not None:
            cx, cy, across = self.view
        if self.follow and self.focused and self.selection is not None:
            xy = nearest_position(self.selection, self.data.frame_at(self.camera, self.t), extend=True)
            if xy is not None:
                cx, cy = xy
                if self.view is None:
                    across = min(self.FOLLOW_VIEW, across)
        return cx, cy, across, self.width() / across

    def query_radius(self) -> float | None:
        """Picture-pixel radius of the area a "why" question covers at the current zoom (None without a frame)."""
        got = self._frame()
        return None if got is None else area_radius_img(self._geometry(got)[3])

    def wanted_width(self) -> int:
        """Image width that shows what the pane draws at one picture pixel per widget pixel (0: no frame yet)."""
        got = self._frame()
        if got is None:
            return 0
        return math.ceil(got[5] * self._geometry(got)[3])

    def _slid(self, got, cx: float, cy: float, across: float) -> list[float]:
        """The view [cx, cy, across] moved, never resized, so that it leaves the frame by at most the pan
        margin: panning stops at the edge with a black margin."""
        _, _, _, sx, sy, sw, sh = got
        return slid_view((sx, sy, sx + sw, sy + sh), (self.width(), self.height()), cx, cy, across, self.view)

    def reset(self) -> None:
        self.view, self.looking = None, None
        self.update()
        self.view_changed.emit()

    def set_view(self, cx: float, cy: float, across: float) -> None:
        self.view = [cx, cy, across]
        self.update()

    def wheelEvent(self, e) -> None:
        got = self._frame()
        if got is None or not self.focused:
            return
        cx, cy, across, _scale = self._geometry(got)
        _, _, _, sx, sy, sw, sh = got
        pos = e.position()
        self.view = wheel_view((sx, sy, sx + sw, sy + sh), (self.width(), self.height()), (cx, cy, across), self._fit(got),
                               (pos.x(), pos.y()), e.angleDelta().y(), self.view)
        self.update()
        self.view_changed.emit()

    def ensure_visible(self, xy: tuple[float, float], inset: float = 0.1) -> bool:
        """Centre a zoomed view on *xy* (source pixels), with the zoom as it is, unless *xy* is inside the
        view already; True if the view moved. A view of the whole frame shows every point."""
        got = self._frame()
        if self.view is None or got is None or self.width() < 2 or self.height() < 2:
            return False
        cx, cy, across = self.view
        half_w, half_h = across / 2 * (1 - 2 * inset), across / 2 * self.height() / max(self.width(), 1) * (1 - 2 * inset)
        if abs(xy[0] - cx) <= half_w and abs(xy[1] - cy) <= half_h:
            return False
        self.view = self._slid(got, xy[0], xy[1], across)
        self.update()
        self.view_changed.emit()
        return True

    def mousePressEvent(self, e) -> None:
        self._press, self._moved = e.position(), False
        if not self.focused:                  # a small view is only looked at; the release makes it the large one
            return
        if e.button() == Qt.RightButton:
            tr = self._ring_at(e.position())
            if tr is not None:
                self.tracklet_picked.emit(tr)
                self.context_requested.emit(tr, e.globalPosition().toPoint())

    def _query_place(self, pos: QPointF) -> tuple[float, float, str | None] | None:
        """The place in picture pixels a "why" question at *pos* is about, and the slot of the predicted-place outline
        it snaps to: the outline's centre when one is near, else the place itself; None without a frame."""
        got = self._frame()
        if got is None:
            return None
        cx, cy, _across, scale = self._geometry(got)
        outline = min(((abs(pt.x() - pos.x()) + abs(pt.y() - pos.y()), pt, slot) for pt, slot in self._outlines),
                      default=None, key=lambda o: o[0])
        slot, where = None, pos
        if outline is not None and outline[0] < 26:
            where, slot = outline[1], outline[2]
        return cx + (where.x() - self.width() / 2) / scale, cy + (where.y() - self.height() / 2) / scale, slot

    def take_keys(self) -> None:
        """Take the keyboard focus unless it is in the dot view already (the dope sheet keeps it, and with it its
        own keys; the view's shortcuts work from any of its widgets)."""
        view = self.parentWidget()
        while view is not None and not isinstance(view, DotView):
            view = view.parentWidget()
        held = QApplication.focusWidget()
        if view is None or held is None or not (held is view or view.isAncestorOf(held)):
            self.setFocus(Qt.MouseFocusReason)

    def enterEvent(self, e) -> None:
        super().enterEvent(e)
        if self.focused:
            self.take_keys()

    def leaveEvent(self, _e) -> None:
        self._cursor = None
        self.update()

    def mouseMoveEvent(self, e) -> None:
        if not self.focused:
            return
        if self._press is None or not (e.buttons() & Qt.LeftButton):
            self._cursor = e.position()
            self.update()
            if (tr := self._ring_at(e.position())) is not None:
                self.dot_hovered.emit()
                if self.sheet is not None:
                    QToolTip.showText(e.globalPosition().toPoint(),
                                      "\n".join(self.sheet.model.facts(tr, self.data.frame_at(self.camera, self.t))), self)
            elif (place := self._query_place(e.position())) is not None:
                self.hovered.emit(self.camera, *place)
            return
        got = self._frame()
        if got is None:
            return
        d = e.position() - self._press
        if not self._moved and d.manhattanLength() < 5:
            return
        self._moved = True
        cx, cy, across, scale = self._geometry(got)
        if across >= self._fit(got):
            return
        self.view = self._slid(got, cx - d.x() / scale, cy - d.y() / scale, across)
        self.follow = False
        self._press = e.position()
        self.update()
        self.view_changed.emit()

    def mouseReleaseEvent(self, e) -> None:
        was_click = self._press is not None and not self._moved and e.button() == Qt.LeftButton
        self._press = None
        if not was_click:
            return
        if not self.focused:
            self.focus_requested.emit(self.camera)
            return
        self.clicked.emit()
        tr = self._ring_at(e.position())
        if tr is not None:
            self.tracklet_picked.emit(tr)

    def _slot_shown(self, slot: str | None) -> bool:
        """Whether a dot with this slot is drawn: one without a slot of a subject (unassigned, not a marker,
        another subject) follows "show unassigned"; the others follow the subjects chosen."""
        return self.show_none if slot in SECTION_OF else self.data.visible(slot)

    def _ring_at(self, pos) -> Tracklet | None:
        best = min(((abs(pt.x() - pos.x()) + abs(pt.y() - pos.y()), tr) for pt, tr in self._rings), default=None,
                   key=lambda r: r[0])
        return best[1] if best and best[0] < 26 else None

    # --- drawing --------------------------------------------------------------------------------

    def show_at(self, t: float, selection: Tracklet | None, meeting: dict) -> None:
        self.t, self.selection, self.meeting = t, selection, meeting
        self.service.request(self.data.svid_by_cam[self.camera], self.data.frame_at(self.camera, t))
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101010"))
        self._rings, self._outlines, self.drawn = [], [], {}
        svid = self.data.svid_by_cam[self.camera]
        frame = self.data.frame_at(self.camera, self.t)
        got = self.service.get(svid, frame)
        label = self.data.labels.get(self.camera, self.camera)
        if got is None:
            why = self.service.failure(svid, frame) if hasattr(self.service, "failure") else None
            p.setPen(QColor("#a0a0a0")); p.drawText(self.rect(), Qt.AlignCenter, f"{label}: {why or 'decoding…'}")
            return
        cx, cy, across, scale = self._geometry(got)
        sw = got[5]
        if across < self._fit(got) * 0.95 and not self.playing:               # zoomed in: a sharper crop of what is shown
            h = self.height() / scale
            sx0, sy0 = got[3], got[4]
            self.service.request_region(svid, frame, (max(cx - across / 2, sx0), max(cy - h / 2, sy0),
                                                      min(cx + across / 2, sx0 + sw), min(cy + h / 2, sy0 + got[6])), 1.0)
            got = self.service.get_region(svid, frame) or got
        jpeg, w, h_img, sx, sy, sw_, sh_ = got
        if self._decoded is None or self._decoded[0] is not jpeg:
            self._decoded = (jpeg, QImage.fromData(jpeg))
        image = self._decoded[1]
        left, top = self.width() / 2 - (cx - sx) * scale, self.height() / 2 - (cy - sy) * scale
        p.drawImage(QRectF(left, top, sw_ * scale, sh_ * scale), image)

        def at(xy) -> QPointF:
            return QPointF((xy[0] - cx) * scale + self.width() / 2, (xy[1] - cy) * scale + self.height() / 2)

        small = self.width() < 260
        radius = 6 if small else 11
        for tr in self.data.tracklets[self.camera].values():
            if self.keep is not None and not self.keep(tr):
                continue
            xy = nearest_position(tr, frame)
            if xy is None:
                continue
            pt = at(xy)
            if not (-radius <= pt.x() <= self.width() + radius and -radius <= pt.y() <= self.height() + radius):
                continue
            seg = self.sheet.model.at(tr, frame)
            if not self._slot_shown(seg.slot):
                continue
            colour = QColor({"H": EDIT_COLOUR, "R": RUN_COLOUR, "T": TRUTH_COLOUR}.get(
                seg.mark, PROPOSAL_COLOURS[self.sheet.model.confidence(tr) if seg.mark in "PC" else "none"]))
            chosen = tr is self.selection
            agree = self.meeting.get((tr.camera_id, tr.tracklet_id), 0)
            met, weak = agree >= 3, agree == 2
            p.setPen(QPen(QColor("#ffe040") if chosen else QColor("#40e0ff") if met else colour,
                          3 if chosen or met else 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(pt, radius, radius)
            if weak and not chosen:                       # on the ray of the selected dot, no other camera confirms
                p.setPen(QPen(QColor("#40e0ff"), 1, Qt.DotLine))
                p.drawEllipse(pt, radius + 3, radius + 3)
            if not small or chosen or met:
                p.setPen(QColor("#ffffff"))
                p.drawText(int(pt.x()) + radius + 3, int(pt.y()) - 6, seg.label)
            if seg.human is not None:                     # the decision says otherwise: its own dashed ring
                p.setPen(QPen(QColor(EDIT_COLOUR), 2, Qt.DashLine)); p.setBrush(Qt.NoBrush)
                p.drawEllipse(pt, radius + 3, radius + 3)
                if not small or chosen:
                    p.setPen(QColor(DISAGREE_COLOUR))
                    p.drawText(int(pt.x()) + radius + 3, int(pt.y()) + 8, seg.human_label)
            self.drawn[tr.tracklet_id] = (seg.label, seg.human_label)
            self._rings.append((pt, tr))
        outlines = self.show_empties and self.sheet.model.is_review
        for slot, xy in (self.aids.empty_at(self.camera, frame) if outlines else ()):
            if not self.data.visible(slot):
                continue
            pt = at(xy)
            self._outlines.append((pt, slot))
            looked = self.looking is not None and self.looking[0] == slot
            p.setPen(QPen(QColor(EMPTY_COLOUR), 3 if looked else 1, Qt.DashLine)); p.setBrush(Qt.NoBrush)
            p.drawEllipse(pt, radius + 3, radius + 3)
            if not small or looked:
                p.drawText(int(pt.x()) + radius + 6, int(pt.y()) + 14, f"{slot}?")
        if self._cursor is not None and self.focused and not self.playing and self._ring_at(self._cursor) is None:
            reach = area_radius_img(scale) * scale
            p.setPen(QPen(QColor("#ffffff"), 1))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(self._cursor, reach, reach)
        text = f"{label} · {self.sheet.source_label}" if self.focused else label
        p.fillRect(p.fontMetrics().boundingRect(text).adjusted(-4, -2, 4, 2).translated(6, 14), QColor(0, 0, 0, 160))
        p.setPen(QColor("#ffffff" if self.focused else "#e0e0e0"))
        p.drawText(6, 14, text)
        if self.sheet.model.unavailable:
            p.setPen(QColor("#a0a0a0")); p.drawText(6, 28, self.sheet.model.unavailable)
        if self.focused:
            p.setPen(QPen(QColor("#ffe040"), 2)); p.setBrush(Qt.NoBrush)
            p.drawRect(self.rect().adjusted(1, 1, -1, -1))


class CameraGrid(QWidget):
    """Every camera's :class:`CameraPane`, the focused one large and the others in a column beside it."""

    tracklet_picked = Signal(object)
    context_requested = Signal(object, object)
    hovered = Signal(str, float, float, object)
    clicked = Signal()
    dot_hovered = Signal()
    camera_picked = Signal(str)
    view_changed = Signal()

    def __init__(self, data: ReviewData, service: FrameService, aids: DotAids) -> None:
        super().__init__()
        self.data, self.aids = data, aids
        self.camera, self.t, self.selection = None, 0.0, None
        self.follow, self.keep = False, None
        self.show_none, self.show_empties = True, True
        self.playing = False                         # while playing the panes show the whole decoded frame only
        self.panes = {cam: CameraPane(data, service, aids, cam) for cam in data.tracklets}
        for pane in self.panes.values():
            pane.tracklet_picked.connect(self.tracklet_picked)
            pane.context_requested.connect(self.context_requested)
            pane.hovered.connect(self.hovered)
            pane.clicked.connect(self.clicked)
            pane.dot_hovered.connect(self.dot_hovered)
            pane.focus_requested.connect(self.camera_picked)
            pane.view_changed.connect(self.view_changed)
        # Holds the column place of the camera shown large, so every camera keeps its place in the column.
        self.here = QLabel()
        self.here.setAlignment(Qt.AlignCenter)
        self.here.setStyleSheet("background: #202020; color: #ffe040;")
        self.here.setMinimumSize(120, 90)            # a camera pane's minimum, so it shrinks no further than they do
        self.big = QVBoxLayout()
        self.side = QVBoxLayout()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.big, 3)
        lay.addLayout(self.side, 1)
        self.setMinimumSize(420, 300)

    def set_focus(self, camera: str) -> None:
        self.camera = camera
        for lay in (self.big, self.side):
            while lay.count():
                lay.takeAt(0)
        for cam, pane in self.panes.items():
            pane.focused = cam == camera
            if pane.focused:
                self.big.addWidget(pane)
                self.here.setText(f"◀ {self.data.labels.get(cam, cam)}")
                self.side.addWidget(self.here, 1)
            else:
                self.side.addWidget(pane, 1)
        self.setMinimumSize(420, 300)

    def show_at(self, camera: str, t: float, selection: Tracklet | None) -> None:
        self.camera, self.t, self.selection = camera, t, selection
        frame = self.data.frame_at(camera, t)
        meeting = self.aids.meets(selection, frame, camera)
        for cam, pane in self.panes.items():
            self._give(pane)
            pane.show_at(t, selection, meeting)

    def _give(self, pane: CameraPane) -> None:
        pane.follow, pane.keep, pane.playing = self.follow, self.keep, self.playing
        pane.show_none, pane.show_empties = self.show_none, self.show_empties

    def refresh(self) -> None:
        for pane in self.panes.values():
            self._give(pane)
            pane.update()

    def reset_view(self, camera: str) -> None:
        self.panes[camera].reset()

    def reveal(self, camera: str, t: float, selection: Tracklet | None) -> None:
        """Bring the selected dot into view: in its own camera, and in each other camera on the dot that
        meets it, where that camera is zoomed and shows neither."""
        if selection is None:
            return
        if self.layout() is not None:
            self.layout().activate()        # panes moved by set_focus get their new size before it is read
        frame = self.data.frame_at(camera, t)
        meeting = self.aids.meets(selection, frame, camera)
        for cam, pane in self.panes.items():
            if cam == camera:
                xy = nearest_position(selection, frame, extend=True)
            else:
                f = self.data.frame_at(cam, t)
                found = [p for (c, tid), n in meeting.items() if c == cam and n >= 2
                         and (p := nearest_position(self.data.tracklets[cam][tid], f)) is not None]
                xy = found[0] if found else None
            if xy is not None and not pane.follow:
                pane.ensure_visible(xy)

    def look_for(self, camera: str, slot: str, frame: int) -> None:
        """Centre the camera's view on the place where *slot* is expected at *frame*, in a zoom that shows
        the dot's surroundings."""
        found = [xy for s, xy in self.aids.empty_at(camera, frame) if s == slot]
        pane = self.panes[camera]
        if found:
            pane.looking = (slot, *found[0])
            pane.set_view(found[0][0], found[0][1], pane.FOLLOW_VIEW)
            pane.update()
            self.view_changed.emit()


def make_frame_service(data: ReviewData, cameras: list[dict]):
    """The person view's ``PolicyFrameService`` when the run is timed by a time map (whole frames by native
    ordinal, narrower while playing), else the older ``FrameService``."""
    from posetrak.sync.policy_frames import PolicyFrames
    sync = getattr(getattr(data, "clock", None), "sync", None)
    if isinstance(sync, PolicyFrames):
        from app.setup.policy_scrub import PolicyFrameService
        ledgers = {v.video_id: v.ledger for v in sync.policy.configuration.videos}
        return PolicyFrameService(cameras, ledgers)
    return FrameService(cameras)


# Widest image decoded while playing, however far a pane is zoomed: beyond this the decode and conversion
# no longer keep up with real time. Below PLAY_WIDTH the person view's width is kept.
PLAY_WIDTH_MAX = 1920


def play_width(wanted: list[int]) -> int:
    """Width to decode at while playing, from the widths the panes would draw at one picture pixel per
    widget pixel: the widest, within [PLAY_WIDTH, PLAY_WIDTH_MAX]."""
    return min(max([PLAY_WIDTH, *wanted]), PLAY_WIDTH_MAX)


class DotView(QWidget):
    """The dot review of one detection run: the dope sheet of the focused camera, every camera's frame
    with the dots as rings, the decisions' progress and the refit. Embedded in the person and object
    views; :meth:`confirm_close` and :meth:`shutdown` are for the host to call when it goes away.
    *time_changed* carries the playhead (shared time, seconds) to the host's panels that follow time."""

    time_changed = Signal(float)

    def __init__(self, data: ReviewData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.setFocusPolicy(Qt.StrongFocus)
        cameras = [{"shot_video_id": data.svid_by_cam[c], "file_path": data.videos[c]} for c in data.tracklets]
        self.service = make_frame_service(data, cameras)
        self.frame = None
        self.service.frame_ready.connect(lambda *_: self.frame is not None and self.frame.refresh())
        for cam in data.tracklets:               # a decoder needs a first request before it can run
            self.service.request(data.svid_by_cam[cam], 0)
        self.sheet = DopeSheet(data)
        self.refitter, why_not = None, ""
        if data.attachment is not None or data.placement_set is not None:
            try:
                self.refitter = data.refitter()
            except (ValueError, OSError, KeyError) as error:
                why_not = str(error)
        self.aids = DotAids(data, self.refitter)
        self.aids.background = True
        self.empties_thread: EmptiesThread | None = None
        self.empties_again = False                   # a decision was made while the outlines were being found
        self.mask_thread = None
        self.frame = CameraGrid(data, self.service, self.aids)
        for pane in self.frame.panes.values():
            pane.sheet = self.sheet
        self.transport = QWidget()
        transport = QHBoxLayout(self.transport)
        transport.setContentsMargins(0, 0, 0, 0)
        for text, frames, tip in (
            ("\u22ee\u25c0", -STEP_FRAMES_SHIFT, "Back 10 frames (Shift+Left)"),
            ("\u25c0", -STEP_FRAMES, "Previous frame (Left arrow)"),
            ("\u25b6", STEP_FRAMES, "Next frame (Right arrow)"),
            ("\u25b6\u22ee", STEP_FRAMES_SHIFT, "Forward 10 frames (Shift+Right)"),
        ):
            step_btn = QPushButton(text)
            step_btn.setToolTip(tip)
            step_btn.setFixedWidth(34)
            step_btn.setFocusPolicy(Qt.NoFocus)
            step_btn.clicked.connect(lambda _checked=False, n=frames: self.step(n))
            transport.addWidget(step_btn)
        self.play_btn = QPushButton(PLAY_TEXT)
        self.play_btn.setToolTip("Play on from the playhead at real-time speed (Enter); P loops the selected part")
        self.play_btn.setFocusPolicy(Qt.NoFocus)
        self.play_btn.clicked.connect(self.toggle_play_on)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(190)
        self.play_status = QLabel()
        transport.addWidget(self.play_btn)
        transport.addWidget(self.time_label)
        transport.addWidget(self.play_status)
        transport.addStretch()
        for text, tip, fn in (("\u2212", "Zoom out around the playhead (Ctrl+scroll)", lambda: self.sheet.zoom(ZOOM_OUT)),
                              ("+", "Zoom in around the playhead (Ctrl+scroll)", lambda: self.sheet.zoom(ZOOM_IN)),
                              ("Fit", "Show all of the camera's time", self.sheet.zoom_fit)):
            zoom_btn = QPushButton(text)
            zoom_btn.setToolTip(tip)
            zoom_btn.setFixedWidth(28)
            zoom_btn.setFocusPolicy(Qt.NoFocus)
            zoom_btn.clicked.connect(fn)
            transport.addWidget(zoom_btn)
        self.hscroll = QScrollBar(Qt.Horizontal)
        self.hscroll.valueChanged.connect(self._on_hscroll)
        self.sheet.view_changed.connect(self._sync_hscroll)
        self.strip = TimeStrip(self.sheet)
        self.strip.time_picked.connect(self._time)
        self.sheet.view_changed.connect(self.strip.update)
        bar, view_bar = QHBoxLayout(), QHBoxLayout()
        self.camera_box = QComboBox()
        for cam in data.tracklets:
            self.camera_box.addItem(data.labels.get(cam, cam), cam)
        none_box = QCheckBox("show unassigned")
        none_box.setChecked(True)
        none_box.setToolTip("Off: dots with no slot (unassigned, not a marker, another subject) are hidden, both "
                            "as rows in the dope sheet and as rings in the camera views")
        self.empties_box = QCheckBox("predicted places")
        self.empties_box.setChecked(str(_settings().value(EMPTIES_KEY, True)).lower() not in ("false", "0"))
        self.empties_box.setToolTip(
            "Dashed amber outlines: where a slot that has no tracklet there is expected to be. Clicking one in the "
            "dope sheet moves the playhead into the gap and centres the view on the expected place. They are "
            "informational: they cannot assign anything.")
        self.by_time_box = QCheckBox("all cameras by time")
        self.follow_box = QCheckBox("follow selection")
        self.follow_box.setToolTip("Keep the focused camera's view on the selected dot (Z: back to the whole frame)")
        reset_btn = QPushButton("Whole frame (Z)")
        self.mask_box = QComboBox()
        self.mask_box.addItems(["all dots", "on mask", "off mask"])
        self.mask_box.setEnabled(self.aids.has_mask)
        self.mask_box.setToolTip("Show the dots of the subject's mask, or those off it" if self.aids.has_mask else
                                 "The proposals were made without a mask")
        self.share_box = QSpinBox()
        self.share_box.setRange(1, 100)
        self.share_box.setSuffix(" %")
        self.share_box.setValue(round(100 * self.aids.mask_share))
        self.share_box.setEnabled(self.aids.has_mask)
        self.share_box.setToolTip(
            "A tracklet is on the mask when at least this share of its frames that have a mask lie on it; the "
            "whole tracklet is then on or off. The tracker's dot_seg_mask_tracklet_share is the same rule. "
            "A thin prop such as a bokken is on its mask in only part of the frames: about 33 %.")
        next_btn = QPushButton("Next undecided (N)")
        row_btn = QPushButton("Next slot (M)")
        check_btn = QPushButton("Next to check (C)")
        unassigned_btn = QPushButton("Next without slot (U)")
        accept_btn = QPushButton("Accept (A)")
        reject_btn = QPushButton("Not a marker (Del)")
        accept_all = QPushButton("Accept all high confidence")
        calibrate_btn = QPushButton("Calibrate markers…")
        calibrate_btn.setToolTip("Find where the subject's markers sit, from the dragged range if there is one")
        detect_btn = QPushButton("Detect dots…")
        detect_btn.setToolTip("Detect dots again with other settings, on the dragged range if there is one")
        mask_btn = QPushButton("Mask from pose…")
        mask_btn.setToolTip("Make a mask run from the tracked poses, over the dragged range if there is one")
        self.last_range: tuple[float, float] | None = None      # the range last dragged in the dope sheet
        calibrate_btn.clicked.connect(lambda: self.marker_job("calibrate"))
        detect_btn.clicked.connect(self.detect_dots)
        mask_btn.clicked.connect(lambda: self.marker_job("mask"))
        bar.addWidget(QLabel("<b>Tools</b>"))
        screens_btn = QPushButton("Placements ▾")
        screens_btn.setToolTip("Placements, freeze a range, refit from truth, scores")
        screens_menu = QMenu(screens_btn)
        from app.ui.truth_windows import SCREENS
        for which, text in SCREENS:
            screens_menu.addAction(text).triggered.connect(lambda _=False, which=which: self.marker_screen(which))
        screens_btn.setMenu(screens_menu)
        for w in (next_btn, row_btn, check_btn, unassigned_btn, self.by_time_box, accept_btn, reject_btn, accept_all,
                  detect_btn, calibrate_btn, mask_btn, screens_btn):
            w.setFocusPolicy(Qt.NoFocus)           # the keys belong to the review
            bar.addWidget(w)
        self.mask_status = QLabel()
        # "Showing": the one choice of what the cameras, the dope sheet and the box say. The host view puts it in its
        # top bar (see DotSwitch); on its own the view keeps it in the View row.
        self.showing_box = ShowingBox(self._sources)
        self.showing_box.currentIndexChanged.connect(self._showing_changed)
        view_bar.addWidget(QLabel("<b>View</b>"))
        self.showing = QWidget()
        showing_bar = QHBoxLayout(self.showing)
        showing_bar.setContentsMargins(0, 0, 0, 0)
        showing_bar.addWidget(QLabel("Showing:"))
        showing_bar.addWidget(self.showing_box)
        view_bar.addWidget(self.showing)
        view_bar.addWidget(QLabel("Camera:"))
        for w in (self.camera_box, none_box, self.empties_box, self.follow_box, reset_btn, self.mask_box,
                  self.share_box):
            w.setFocusPolicy(Qt.NoFocus)
            view_bar.addWidget(w)
        view_bar.addWidget(self.mask_status)
        view_bar.addStretch()
        self.layout_box = QComboBox()
        self.layout_box.addItem("Sheet below the cameras", LAYOUT_STACKED)
        self.layout_box.addItem("Sheet beside the cameras", LAYOUT_SIDE)
        self.layout_box.addItem("Sheet in its own window", LAYOUT_WINDOW)
        self.layout_box.setToolTip("Where the dope sheet is; the choice is remembered")
        self.layout_box.setFocusPolicy(Qt.NoFocus)
        view_bar.addWidget(QLabel("Layout:"))
        view_bar.addWidget(self.layout_box)
        bar.addStretch()
        refit_bar = QHBoxLayout()
        self.refit_box = QCheckBox("refit while reviewing")
        self.changed_btn, self.flags_btn = QPushButton(), QPushButton()
        self.clear_btn, self.save_btn = QPushButton("Clear settled"), QPushButton("Save placements")
        self.refit_label = QLabel()
        for w in (self.refit_box, self.changed_btn, self.flags_btn, self.clear_btn, self.save_btn):
            w.setFocusPolicy(Qt.NoFocus)
            refit_bar.addWidget(w)
        refit_bar.addWidget(self.refit_label, 1)
        self.found = QListWidget()                     # changed proposals or flags
        self.found.setFocusPolicy(Qt.NoFocus)
        self.found.setMaximumHeight(200)
        self.found.hide()
        self.listing: str | None = None                # "changed" | "flags"
        self.refit_thread: RefitThread | None = None
        self.refit_again = False                       # a decision was made while a pass was running
        self.unsaved = False                           # decisions made since the refit was last saved
        self.held: tuple[str, int] | None = None       # the selected tracklet, whose proposal stays
        self._flag: tuple | None = None                # id of the flag last picked in the list
        self.refit_box.setChecked(self.refitter is not None)
        self.refit_box.setEnabled(self.refitter is not None)
        self.refit_label.setText(why_not)
        if len(data.subject_names) > 1:
            view_bar.insertWidget(view_bar.count() - 3, QLabel("Subjects:"))
            for subject, name in data.subject_names.items():
                box = QCheckBox(name)
                box.setChecked(True)
                box.setFocusPolicy(Qt.NoFocus)
                box.toggled.connect(lambda on, subject=subject: self._show_subject(subject, on))
                view_bar.insertWidget(view_bar.count() - 3, box)
        self.hint, self.status, self.why_line = QLabel(), QLabel(), QLabel()
        self.selected_box = QLabel()                  # why the selected tracklet is what it is
        self.selected_box.setWordWrap(True)
        self.selected_box.setStyleSheet("QLabel { border: 1px solid palette(mid); padding: 3px 6px; }")
        self.selected_box.hide()
        self.run_outcomes: dot_outcomes.RunOutcomes | Exception | None = None
        self.run_threads: dict[str, RunLoadThread] = {}
        self.notice = ""                              # what the last action on several parts did
        self.hint.setWordWrap(True)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)         # the keys belong to the review
        self._cells: dict = {}                        # (row, column) -> progress cell
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(view_bar)
        lay.addLayout(bar)
        lay.addLayout(refit_bar)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.body, 1)
        lay.addWidget(self.found)
        lay.addWidget(self.table)
        lay.addWidget(self.selected_box)
        lay.addWidget(self.hint)
        lay.addWidget(self.why_line)
        lay.addWidget(self.status)
        self.walk: tuple | None = None              # (tracklet, part, slot row) N, M and C go on from
        # Playback as in the person view: a time is shown when every camera's frame for it has arrived.
        from app.setup.policy_scrub import PolicyPlayback
        self.playback = PolicyPlayback(self._request_play, self._present_play, self)
        self.playback.status.connect(self.play_status.setText)
        self.playback.stopped.connect(self._on_play_stopped)
        self.service.frame_ready.connect(lambda svid, frame: self.playback.arrived((svid, frame)))
        # A frame stored by a decoder's read-ahead is not announced again, so a step can wait for a
        # frame that is already held; the poll hands such frames to the playback.
        self.held_poll = QTimer(self)
        self.held_poll.setInterval(50)
        self.held_poll.timeout.connect(self._poll_held)
        self.held_poll.start()
        self.service.frame_missing.connect(lambda svid, frame: self.playback.arrived((svid, frame)))
        self.play_loop = False                       # the selected part plays again and again
        self.play_span = (0.0, 0.0)
        self.camera_box.currentIndexChanged.connect(self._camera_changed)
        none_box.toggled.connect(self._toggle_none)
        self.empties_box.toggled.connect(self._toggle_empties)
        next_btn.clicked.connect(lambda: self.go_next())
        row_btn.clicked.connect(lambda: self.go_next(next_row=True))
        check_btn.clicked.connect(lambda: self.go_next(check_only=True))
        unassigned_btn.clicked.connect(self.go_unassigned)
        reject_btn.clicked.connect(self.reject_selected)
        accept_btn.clicked.connect(self.accept_selected)
        accept_all.clicked.connect(self.accept_all_high)
        self.sheet.selected.connect(self._selected)
        self.sheet.time_picked.connect(self._time)
        self.sheet.context_requested.connect(self.context_menu)
        self.sheet.range_dragged.connect(self.range_dragged)
        self.sheet.range_menu_requested.connect(self.range_menu)
        self.sheet.section_menu_requested.connect(self.section_menu)
        self.table.cellClicked.connect(self.go_to_cell)
        self.refit_box.toggled.connect(self.refit_toggled)
        self.changed_btn.clicked.connect(lambda: self.show_list("changed"))
        self.flags_btn.clicked.connect(lambda: self.show_list("flags"))
        self.clear_btn.clicked.connect(self.clear_settled)
        self.save_btn.clicked.connect(self.save_placements)
        self.found.itemClicked.connect(self.go_to_entry)
        self.frame.tracklet_picked.connect(self._pick_from_frame)
        self.frame.camera_picked.connect(self._focus_camera)
        self.frame.view_changed.connect(self._refresh_hint)
        self.follow_box.toggled.connect(self._follow_toggled)
        reset_btn.clicked.connect(self.toggle_zoom)
        self.mask_box.currentIndexChanged.connect(self._mask_changed)
        self.share_box.valueChanged.connect(self._share_changed)
        self.sheet.outline_picked.connect(self._outline_picked)
        self.frame.context_requested.connect(self.context_menu)
        self.frame.hovered.connect(self.why_hover)
        self.frame.clicked.connect(self._hide_why)
        self.frame.dot_hovered.connect(self._hide_why)
        self.why_worker = None
        self._why_seq = 0                           # counts pointer moves; an answer shows only if none came since
        self._why_asked: tuple | None = None        # the question the worker is answering: camera, slot
        self._why_next: tuple | None = None         # the latest question that came while it was
        self.why_timer = QTimer(self)
        self.why_timer.setSingleShot(True)
        self.why_timer.setInterval(WHY_REST_MS)
        self.why_timer.timeout.connect(self._ask_hovered)
        keys = [("N", self.go_next), ("M", lambda: self.go_next(next_row=True)),
                ("C", lambda: self.go_next(check_only=True)), ("U", self.go_unassigned), ("A", self.accept_selected),
                ("Space", self.pick_slot), ("S", self.split_selected), ("P", self.toggle_play),
                ("W", self.assign_suspect_stretch), ("R", self.revert_selected), ("F", self.dismiss_selected),
                ("Delete", self.reject_selected), ("O", self.other_selected), ("Ctrl+Z", self.undo),
                ("Z", self.toggle_zoom), ("Left", lambda: self.step(-STEP_FRAMES)), ("Right", lambda: self.step(STEP_FRAMES)),
                ("Shift+Left", lambda: self.step(-STEP_FRAMES_SHIFT)), ("Shift+Right", lambda: self.step(STEP_FRAMES_SHIFT)),
                ("Return", self.toggle_play_on)]
        keys += [(str(n), lambda n=n: self.assign_likely(n)) for n in range(1, 9)]
        self.shortcuts = [QShortcut(QKeySequence(key), self, activated=fn, context=Qt.WidgetWithChildrenShortcut)
                          for key, fn in keys]
        self.sheet_window: SheetWindow | None = None
        self._holders: list[QWidget] = []
        self.sheet.show_empties = self.frame.show_empties = self.empties_box.isChecked()
        self.layout_box.setCurrentIndex(max(0, self.layout_box.findData(_settings().value(LAYOUT_KEY, LAYOUT_SIDE))))
        self.apply_layout()
        self.layout_box.currentIndexChanged.connect(self._layout_chosen)
        self.sheet.playhead = self.sheet.t_left + 0.5
        self.sheet.empties = self.aids.empties(self.camera)
        self.frame.set_focus(self.camera)
        self.frame.show_at(self.camera, self.sheet.playhead, None)
        self._start_empties()
        self._show(self.sheet.playhead)
        self._sync_hscroll()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_refit()
        self.request_refit(only_groups=not data.edits)

    @property
    def camera(self) -> str:
        return self.camera_box.currentData()

    def subject_ids(self) -> set:
        """capture_subjects.id of whose dots are reviewed."""
        return set(self.data.subject_names) or {self.data.subject_id}

    # --- the source shown ---------------------------------------------------------------------

    def _sources(self) -> list[tuple[str, tuple | None]]:
        """(text, source) of the choices under "Showing": the review, the tracking runs given these dots and the
        trial's truth sets of this detection run."""
        found: list = [(REVIEW_NAME, None)]
        data = self.data
        try:
            runs = dot_outcomes.runs_of(data.conn, data.detection_run_id, data.trial_id, self.subject_ids())
            sets = data.conn.execute("SELECT id, name FROM dot_truth_sets WHERE trial_id=? AND detection_run_id=?"
                                     " ORDER BY created_at DESC", (data.trial_id, data.detection_run_id)).fetchall()
        except (AttributeError, sqlite3.Error):       # no session behind the data, or one without the columns
            return found
        found += [(CALIBRATION_NAME, ("calibration", proposal_set))
                  for proposal_set in calibration_proposal_sets(data.conn, data.trial_id, data.detection_run_id)[:1]]
        found += [(f"Tracking run {name}", ("run", run_id)) for run_id, name in runs]
        return found + [(f"Truth set {name}", ("truth", truth_id)) for truth_id, name in sets]

    def show_source(self, kind: str) -> bool:
        """Choose the first source of *kind* (``calibration``, ``run``, ``truth``) under "Showing"; False if
        there is none."""
        box = self.showing_box
        box.fill()
        for i in range(box.count()):
            if box.itemData(i) is not None and box.itemData(i)[0] == kind:
                box.setCurrentIndex(i)
                return True
        return False

    def _showing_changed(self) -> None:
        source = self.showing_box.currentData()
        self.run_outcomes = None
        self._show_source()
        if source is not None and source[0] == "run" and source[1] not in self.run_threads:
            path = self.data.conn.execute("PRAGMA database_list").fetchone()[2]
            thread = self.run_threads[source[1]] = RunLoadThread(path, source[1], self.subject_ids(), self)
            thread.done.connect(self._run_loaded)
            thread.start()

    def _run_loaded(self, run_id: str, found) -> None:
        self.run_threads.pop(run_id).wait()
        if self.showing_box.currentData() == ("run", run_id):
            self.run_outcomes = found
            self._show_source()

    def _show_source(self) -> None:
        """Have the model say what the chosen source says, and every view draw it."""
        source, name = self.showing_box.currentData(), self.showing_box.currentText()
        model = self.sheet.model
        if source is None:
            model.show_review()
        elif source[0] == "run":
            model.show_run(name, self.run_outcomes)
        elif source[0] == "calibration":
            model.show_calibration(name, load_proposals(self.data.conn, self.data.detection_run_id, source[1]))
        else:
            try:
                model.show_truth(name, source[1])
            except (ValueError, sqlite3.Error) as error:
                self.showing_box.setCurrentIndex(0)
                self.notice = f"{name} cannot be read: {error}"
        self.empties_box.setEnabled(model.is_review)
        self.sheet.refresh()
        self.frame.refresh()
        self._refresh_hint()

    def _refresh_selected_box(self) -> None:
        t = self.sheet.selection
        self.selected_box.setVisible(t is not None)
        self.selected_box.setToolTip("")
        if t is None:
            return
        part = self.sheet.chosen_part()
        frame = min(max(self.data.frame_at(self.camera, self.sheet.playhead), part[0]), part[1])
        facts = self.sheet.model.facts(t, frame)
        if self.sheet.model.unavailable == NOT_RECORDED:
            self.selected_box.setToolTip("Track again with dot explanations on to see it")
        self.selected_box.setText("\n".join([self.sheet.source_label, self._screen_text(t), *facts]))

    def _screen_text(self, t: Tracklet) -> str:
        if not self.aids.has_mask:
            return "Screen: listed as a dot near the subject; no mask was used"
        if not self.aids.flags_ready:
            return "Screen: checking the mask…"
        hits, seen = self.aids._flags.get((t.camera_id, t.tracklet_id)) or (0, 0)
        if not seen:
            return "Screen: no mask on its frames"
        where = "on" if self.aids.on_mask(t) else "off"
        return f"Screen: {where} the subject's mask ({round(100 * hits / seen)} % of its frames on it)"

    def _start_empties(self) -> None:
        """Find the empty outlines of the cameras whose are out of date in a worker, the focused camera
        first; the ones shown stay until it has them."""
        if self.aids.states is None:
            return
        if self.empties_thread is not None:
            self.empties_again = True
            return
        cameras = sorted(self.aids.stale(), key=lambda c: c != self.camera)
        if not cameras:
            return
        thread = self.empties_thread = EmptiesThread(self.aids, cameras, self)
        thread.found.connect(self._empties_found)
        thread.finished.connect(self._empties_done)
        thread.start()

    def _empties_found(self, cam: str, spans: list, generation: int) -> None:
        if self.aids.store(cam, spans, generation):
            if cam == self.camera:
                self.sheet.empties = spans
                self.sheet.update()
            self.frame.refresh()

    def _empties_done(self) -> None:
        self.empties_thread = None
        if self.empties_again:
            self.empties_again = False
            self._start_empties()

    def wait_empties(self) -> None:
        """Return when the outlines follow the decisions (for callers that need them, such as tests)."""
        while self.empties_thread is not None or self.aids.stale():
            self.empties_thread is None and self._start_empties()
            QApplication.processEvents()
            QThread.msleep(5)

    def _layout_chosen(self) -> None:
        _settings().setValue(LAYOUT_KEY, self.layout_box.currentData())
        self.apply_layout()

    def apply_layout(self) -> None:
        """Arrange the camera views, the dope sheet and the timeline as the layout box says. Play controls and
        the timeline strip are always below the cameras; the strip is shown where the sheet's own ruler does
        not span the view, which is beside the cameras or in a window of its own."""
        mode = self.layout_box.currentData()
        parts = (self.frame, self.sheet, self.hscroll, self.transport, self.strip)
        for w in parts:
            w.setParent(None)
        while self.body.count():
            self.body.takeAt(0)
        for old in self._holders:
            old.deleteLater()
        self._holders = []
        if self.sheet_window is not None:
            self.sheet_window.hide()
            self.sheet_window.deleteLater()
            self.sheet_window = None

        def column(*widgets, stretch=1) -> QWidget:
            box = QWidget()
            lay = QVBoxLayout(box)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(2)
            for i, w in enumerate(widgets):
                lay.addWidget(w, stretch if w is self.sheet or w is self.frame else 0)
            self._holders.append(box)
            return box

        if mode == LAYOUT_STACKED:
            split = QSplitter(Qt.Vertical)
            split.addWidget(self.frame)
            split.addWidget(column(self.transport, self.sheet, self.hscroll))
            split.setSizes([620, 380])
            self.body.addWidget(split, 1)
        elif mode == LAYOUT_SIDE:
            split = QSplitter(Qt.Horizontal)
            split.addWidget(column(self.sheet, self.hscroll))
            split.addWidget(self.frame)
            split.setSizes([700, 800])
            self.body.addWidget(split, 1)
            self.body.addWidget(self.transport)
            self.body.addWidget(self.strip)
        else:
            self.sheet_window = SheetWindow(self, Qt.Window)
            self.sheet_window.setWindowTitle("Dope sheet")
            lay = QVBoxLayout(self.sheet_window)
            lay.addWidget(self.sheet, 1)
            lay.addWidget(self.hscroll)
            self.sheet_window.resize(1200, 600)
            self.sheet_window.closed.connect(lambda: self.layout_box.setCurrentIndex(0))
            split = column(self.frame)
            self.body.addWidget(split, 1)
            self.body.addWidget(self.transport)
            self.body.addWidget(self.strip)
            self.sheet_window.setVisible(self.isVisible())
        self._holders.append(split)
        for w in (*self._holders, *parts):
            w.show()
        self.strip.setVisible(mode != LAYOUT_STACKED)
        if self.sheet_window is not None:
            self.sheet_window.setVisible(self.isVisible())

    def hideEvent(self, e) -> None:
        if self.sheet_window is not None:
            self.sheet_window.hide()
        super().hideEvent(e)

    def showEvent(self, e) -> None:
        if self.sheet_window is not None:
            self.sheet_window.show()
        super().showEvent(e)

    def confirm_close(self) -> bool:
        """Ask whether to save refitted placements that are not saved; False if the user cancelled."""
        if self.unsaved and self.data.refit is not None:
            answer = QMessageBox.question(
                self, "Dot review", "Save the refitted placements and proposals?\nYour decisions are saved already.",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
            if answer == QMessageBox.Cancel or (answer == QMessageBox.Save and not self.save_placements()):
                return False
            self.unsaved = False
        return True

    def shutdown(self) -> None:
        """Stop the refit pass and the decoders."""
        self.why_timer.stop()
        if self.why_worker is not None:
            self.why_worker.stop()
            self.why_worker = None
        self.held_poll.stop()
        self.refit_again = self.empties_again = False
        if self.empties_thread is not None:
            self.empties_thread.finished.disconnect()
            self.empties_thread.found.disconnect()
            self.empties_thread.cancel()
            self.empties_thread.wait()
            self.empties_thread = None
        self._stop_play()
        if self.sheet_window is not None:
            self.sheet_window.hide()
        for thread in self.run_threads.values():
            thread.done.disconnect()
            thread.wait()
        self.run_threads = {}
        if self.mask_thread is not None:
            self.mask_thread.done.disconnect()
            self.mask_thread.progress.disconnect()
            self.mask_thread.cancel()
            self.mask_thread.wait()
            self.mask_thread = None
        if self.refit_thread is not None:
            self.refit_thread.done.disconnect()
            self.refit_thread.wait()
            self.refit_thread = None
        self.service.shutdown()

    def closeEvent(self, e) -> None:
        if not self.confirm_close():
            e.ignore()
            return
        self.shutdown()
        super().closeEvent(e)

    def _focus_camera(self, camera: str) -> None:
        """Another camera is made the large one; the time and the selected tracklet stay."""
        index = self.camera_box.findData(camera)
        if index >= 0 and index != self.camera_box.currentIndex():
            keep = self.sheet.selection
            self.camera_box.setCurrentIndex(index)
            if keep is not None and keep.camera_id == camera:
                self.sheet.select(keep)

    def _follow_toggled(self, on: bool) -> None:
        self.frame.follow = on
        self.frame.show_at(self.camera, self.sheet.playhead, self.sheet.selection)

    def _mask_changed(self) -> None:
        if self.mask_box.currentIndex() and not self.aids.flags_ready:
            self._start_mask_flags()
        self._apply_mask_filter()

    def _share_changed(self, percent: int) -> None:
        self.aids.mask_share = percent / 100
        self._apply_mask_filter()

    def _start_mask_flags(self) -> None:
        """Compute the flags in the background; until they are there every dot is shown."""
        if self.mask_thread is not None:
            return
        thread = self.mask_thread = MaskFlagThread(self.aids)
        thread.progress.connect(self._mask_progress)
        thread.done.connect(self._mask_flags_done)
        thread.start()

    def _mask_progress(self, done: int, total: int) -> None:
        self.mask_status.setText(f"mask flags: {done} of {total} frames")

    def _mask_flags_done(self, ok: bool) -> None:
        self.mask_thread.wait()
        self.mask_thread = None
        self.mask_status.setText("" if ok else "mask flags could not be computed")
        if ok:
            self._apply_mask_filter()
            self._refresh_selected_box()

    def _apply_mask_filter(self) -> None:
        keep = self.aids.keep(self.mask_box.currentIndex())
        self.sheet.keep = self.frame.keep = keep
        self.sheet.update()
        self.frame.refresh()

    def _outline_picked(self, slot: str, first: int, last: int) -> None:
        """An empty outline was clicked: the playhead is in it; show where the dot is expected."""
        self._stop_play()
        self.notice = (f"{slot} should be seen here and no tracklet is on it: look at the dashed ring in the "
                       f"frame (frames {first}-{last}).")
        self.frame.show_at(self.camera, self.sheet.playhead, self.sheet.selection)
        self.frame.look_for(self.camera, slot, self.data.frame_at(self.camera, self.sheet.playhead))
        self._refresh_hint()

    def _camera_changed(self) -> None:
        self.walk = None
        self._stop_play()
        self.sheet.selection = None
        self._hold(None)
        self.sheet.set_camera(self.camera)
        self.sheet.empties = self.aids.empties(self.camera)
        self.frame.set_focus(self.camera)
        self.frame.show_at(self.camera, self.sheet.playhead, None)
        self._show_time()
        self._refresh_status()
        self._refresh_hint()

    def _show_subject(self, subject: str, on: bool) -> None:
        self.data.show_subject(subject, on)
        self.walk = None
        self.sheet.refresh()
        self.frame.refresh()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()

    def _toggle_none(self, on: bool) -> None:
        self.sheet.show_none = self.frame.show_none = on
        self.sheet.refresh()
        self.frame.refresh()

    def _toggle_empties(self, on: bool) -> None:
        _settings().setValue(EMPTIES_KEY, on)
        self.sheet.show_empties = self.frame.show_empties = on
        self.sheet.update()
        self.frame.refresh()

    def _hold(self, t: Tracklet | None) -> None:
        """Keep the proposal of the selected tracklet as it is, and let the one left take the refit's."""
        key = None if t is None else (t.camera_id, t.tracklet_id)
        if key == self.held:
            return
        left, self.held = self.held, key
        if left is not None:
            self.data.release(left)
        self.sheet.refresh()
        self._refresh_refit()

    def _selected(self, t: Tracklet | None) -> None:
        if t is not None and self.aids.has_mask and not self.aids.flags_ready:
            self._start_mask_flags()
        self._stop_play()
        self.notice = ""
        self._hold(t)
        if t is not None:
            part = self.sheet.chosen_part()
            slot = self._slot_in(t, part) or self.data.walk_slot(t)
            # selecting the walked part again, say after giving it another slot, keeps the walk
            if slot is not None and slot not in SECTION_OF and (self.walk is None or self.walk[:2] != (t, part)):
                self.walk = (t, part, slot)
        self.frame.show_at(self.camera, self.sheet.playhead, t)
        self.frame.reveal(self.camera, self.sheet.playhead, t)
        self._refresh_hint()

    def _pick_from_frame(self, t: Tracklet) -> None:
        self.sheet.select(t)
        self.sheet.reveal(t)

    def _time(self, t: float) -> None:
        self._stop_play()
        self._show(t)
        self._refresh_hint()

    def _show(self, t: float) -> None:
        self.sheet.playhead = t
        self.frame.show_at(self.camera, t, self.sheet.selection)
        self.sheet.update()
        self.strip.update()
        self._show_time()
        self.time_changed.emit(t)

    def _show_time(self) -> None:
        """The playhead as seconds and as the frame of the focused camera, as the other views show time."""
        t = self.sheet.playhead
        frame = self.data.frame_at(self.camera, t)
        self.time_label.setText(f"{fmt_time(t)} · frame {frame}")
        self.time_label.setToolTip(f"{self.data.labels.get(self.camera, self.camera)}, frame {frame}")

    def _sync_hscroll(self) -> None:
        start, end = self.sheet.extent
        span = self.sheet.visible_span()
        self.hscroll.blockSignals(True)
        self.hscroll.setRange(0, max(0, int((end - start - span) * 1000)))
        self.hscroll.setPageStep(int(span * 1000))
        self.hscroll.setValue(int((self.sheet.t_left - start) * 1000))
        self.hscroll.blockSignals(False)

    def _on_hscroll(self, value: int) -> None:
        self.sheet.set_view_start(self.sheet.extent[0] + value / 1000.0)

    def _stop_play(self) -> None:
        self.play_loop = False
        self.playback.stop()

    def _start_play(self, start: float, end: float, loop: bool) -> None:
        self.play_loop, self.play_span = loop, (start, end)
        self.play_btn.setText(PAUSE_TEXT)
        self.frame.playing = True
        self._limit_width()
        self.playback.start(start, max(end, start + 1e-3))

    def _limit_width(self) -> None:
        """Decode at the width the panes show (a service of whole frames only)."""
        if hasattr(self.service, "set_max_width"):
            self.service.set_max_width(play_width([p.wanted_width() for p in self.frame.panes.values()]))

    def _request_play(self, t: float) -> set:
        """Ask every camera for its frame at *t*; the keys of those not held yet."""
        self._limit_width()                          # the panes may have been zoomed or resized
        waiting = set()
        for cam, svid in self.data.svid_by_cam.items():
            if cam not in self.data.tracklets or self.service.is_unavailable(svid):
                continue
            frame = self.data.frame_at(cam, t)
            if not self.service.is_missing(svid, frame) and not self.service.request(svid, frame):
                waiting.add((svid, frame))
        return waiting

    def _poll_held(self) -> None:
        for key in [k for k in self.playback._waiting if self.service.get(*k) is not None]:
            self.playback.arrived(key)

    def _present_play(self, t: float) -> None:
        self._show(t)

    def _on_play_stopped(self, reason: str) -> None:
        self.play_btn.setText(PLAY_TEXT)
        self.play_status.setText(f"Playback stopped: {reason}" if reason else "")
        self.frame.playing = False
        if self.play_loop and not reason:
            self._start_play(*self.play_span, loop=True)
        else:
            # Back to whole-resolution frames: a held reduced frame no longer counts as held, so asking
            # again decodes the shown time in full; until it arrives the reduced one is drawn.
            if hasattr(self.service, "set_max_width"):
                self.service.set_max_width(None)
            self.frame.show_at(self.camera, self.sheet.playhead, self.sheet.selection)

    def toggle_play_on(self) -> None:
        """Play on from the playhead at real-time speed to the end of the camera's tracklets, or stop."""
        if self.playback.is_playing and not self.play_loop:
            self._stop_play()
            return
        self._stop_play()
        self._start_play(self.sheet.playhead, self.sheet.extent[1], loop=False)

    def step(self, n: int) -> None:
        frame = self.data.frame_at(self.camera, self.sheet.playhead) + n
        self._time(self.data.time_of(self.camera, frame))

    def _target(self) -> tuple[Tracklet, tuple[int, int]] | None:
        """What the keys act on: the selected tracklet's part under the playhead."""
        t = self.sheet.selection
        return None if t is None else (t, self.sheet.chosen_part())

    def _slot_in(self, t: Tracklet, part: tuple[int, int]) -> str | None:
        frame = self.data.frame_at(self.camera, self.sheet.playhead)
        return self.data.slot_at(t, min(max(frame, part[0]), part[1]))[0]

    def likely(self) -> list[str]:
        target = self._target()
        return [] if target is None else self.data.likely_slots_of(target[0], self._slot_in(*target))

    def _changed(self) -> None:
        self.unsaved = True
        self.aids.invalidate()
        self._start_empties()
        self.request_refit()
        self.sheet.refresh()
        self.frame.refresh()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def _refresh_hint(self) -> None:
        self._refresh_selected_box()
        target = self._target()
        if target is None:
            marked = self.sheet.marked
            if marked:
                done = sum(self.data.decided(t, part) for (_, part), t in marked.items())
                self.hint.setText(f"{len(marked)} selected, {done} of them decided already     Delete: mark the "
                                  "undecided as not a marker     Ctrl+click: add or remove one     click: select one")
            else:
                self.hint.setText(self.notice or "Drag a box over bars, or Ctrl+click them, to select several.")
            return
        t, part = target
        found = self.data.parts_of(t)
        name = f"#{t.tracklet_id}" + (f" part {found.index(part) + 1} of {len(found)}" if len(found) > 1 else "")
        slots = "   ".join(f"{i}: {s}" for i, s in enumerate(self.likely(), 1))
        said = self.sheet.model.headline(t, min(max(self.data.frame_at(self.camera, self.sheet.playhead),
                                                     part[0]), part[1]))
        text = f"{name}   {said}     {slots}"
        if self._slot_in(t, part) is None and not self.data.decided(t, part):
            text += self._group_text(t) + "\nDelete: not a marker     U: next without a slot"
        stretch = self.data.suspect_stretch(t)
        if stretch:
            first, last, slot = stretch
            t0, t1 = self.data.time_of(t.camera_id, first), self.data.time_of(t.camera_id, last + 1)
            span = f"{t0:.2f}-{t1:.2f} s (frames {first}-{last})"
            text += (f"\nthe proposal pass found the dot clearly nearer {slot} than the proposed {t.proposal.slot}"
                     f" during {span}"
                     f"\nW: cut the tracklet at the ends of that stretch and assign those frames to {slot};"
                     " the other frames stay as they are")
        key = t.camera_id, t.tracklet_id
        change = self.data.changed.get(key) if self.sheet.model.is_review else None
        if change is not None:
            settled = self.data.settled_as(key)
            if settled is None:
                text += (f"\nthe refit changed this proposal from {change.previous or 'nothing'} to "
                         f"{t.proposal.slot or 'nothing'}     A: the change is right     R: revert")
            else:
                text += f"\nrefit change {change.previous or 'nothing'} → {change.new or 'nothing'}: {settled}"
        pending = None if self.data.refit is None else self.data.refit.proposals.get((t.camera_id, t.tracklet_id))
        if pending is not None and pending.slot != t.proposal.slot and not self.data.decided(t, part):
            text += f"\nthe refit now proposes {pending.slot or 'nothing'}; shown when you select another"
        found = self.data.flags_of(t, part)
        for flag in found:
            text += "".join(f"\nflag: {evidence}" for _, evidence in flag.reasons)
        if found:
            text += "\nF: clear the flag; the assignment stays"
        if self.walk and self.walk[2]:
            text += f"\nN goes on along {self.walk[2]}"
        self.hint.setText(text)

    def _group_text(self, t: Tracklet) -> str:
        g = self.data.group_for(t)
        if g is None:
            return ""
        section = self.data.section_for(t)
        away = "" if g.cost_px is None else f", {g.cost_px:.0f} px away"
        text = f"\n{section.lower()}"
        if section == MISSED:
            text += f": {g.slot}, free at this time{away}     1: assign it"
        elif section == FAR:
            text += "" if g.slot is None else f": the nearest slot is {g.slot}{away}"
        elif section != UNSEEN:
            text += f": the nearest slot is {g.slot}{away}"
        if g.cluster is not None:
            c = self.data.unassigned.clusters[g.cluster]
            text += (f"\ncluster {g.cluster + 1}: {len(c.members)} tracklets that move with {c.joint}, "
                     f"{100 * c.distance_m:.0f} cm from {c.slot}     right-click to assign them together")
        return text

    def run_menu(self, menu: QMenu, pos):
        """Show one of the view's menus at *pos* until it closes, with the view's keys off meanwhile.

        While a menu is open, Qt keeps the keyboard focus on the view's widget it was opened from, so the
        view's shortcuts (the digits, Space, Delete...) would act on the selection behind the menu and leave
        the menu open over a changed review, instead of choosing the menu's entry. The menus are made
        without a parent so that each is freed when its caller returns, not kept until the view goes.

        Args:
            menu: The menu to show.
            pos: Where, in global coordinates.

        Returns:
            The action chosen, or None.
        """
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)
        try:
            return menu.exec(pos)
        finally:
            for shortcut in self.shortcuts:
                shortcut.setEnabled(True)

    def section_menu(self, title: str, pos) -> None:
        if title != FAR:
            return
        menu = QMenu()                          # freed on return; see run_menu
        scopes = [("of this camera", None)] + [(f"of this camera in range {r.name}", r)
                                               for r in self.data.ranges if r.role == "learn"]
        for text, span in scopes:
            n = len(self.data.far_parts(self.camera, span)[0])
            action = menu.addAction(f"Mark all {n} {text} as not a subject's marker",
                                    lambda span=span: self.mark_far(span))
            action.setEnabled(n > 0)
        self.run_menu(menu, pos)

    def mark_far(self, span: Range | None = None) -> None:
        marked, left = self.data.mark_far(self.camera, span)
        self._changed()
        self.hint.setText(f"Marked {marked} as not a marker (Ctrl+Z undoes all of them)."
                          + (f" {left} in score ranges were left." if left else ""))

    def assign_cluster(self, cluster: int, slot: str, looked_at: Tracklet) -> None:
        self.data.assign_cluster(cluster, slot, looked_at)
        self._changed()

    # --- the refit -------------------------------------------------------------------------

    def request_refit(self, only_groups: bool = False) -> None:
        """Start a pass, or have one follow the pass that is running: decisions made meanwhile
        share it. With the refit switched off, or *only_groups*, the pass only groups the tracklets
        without a slot."""
        if self.refitter is None:
            return
        if self.refit_thread is not None:
            self.refit_again = True
            return
        self.refit_again = False
        self.refit_thread = RefitThread(self.refitter, self.data.edits_by_key(), list(self.data.ranges),
                                        dict(self.data.stored), only_groups or not self.refit_box.isChecked(), self)
        self.refit_thread.done.connect(self._refit_done)
        self.refit_thread.start()
        self._refresh_refit()

    def _refit_done(self, result) -> None:
        thread, self.refit_thread = self.refit_thread, None
        if thread is None:                      # the view was shut down after the pass ended
            return
        thread.wait()
        thread.deleteLater()
        if isinstance(result, Exception):
            self.refit_label.setText(f"refit failed: {result}")
            return
        if isinstance(result, Groups):
            self.data.unassigned = result
        elif not self.refit_box.isChecked():
            self.request_refit()                         # switched off while it ran: group what is shown
            return
        else:
            self.data.apply_refit(result, self.held)
        if self.refit_again:
            self.request_refit()
        self.sheet.refresh()
        self.frame.refresh()
        self._refresh_status()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def refit_toggled(self, on: bool) -> None:
        if on:
            self.request_refit()
        else:
            self.data.drop_refit(self.held)
            self.request_refit()
            self.sheet.refresh()
            self.frame.refresh()
            self._refresh_status()
            self._refresh_progress()
            self._refresh_hint()
        self._refresh_refit()

    def _refresh_refit(self) -> None:
        changes, flags = self.data.changes(), self.data.flags()
        waiting = sum(settled is None for _, _, settled in changes)
        self.changed_btn.setText(f"Changed ({waiting})")
        self.flags_btn.setText(f"Flags ({len(flags)})")
        self.save_btn.setEnabled(self.data.refit is not None)
        self.clear_btn.setVisible(self.listing == "changed")
        self.clear_btn.setEnabled(waiting < len(changes))
        if self.refitter is not None:
            if self.refit_thread is not None:
                self.refit_label.setText("refitting…" if self.data.refit else
                                         "first pass over the dots, this one takes a while…")
            elif self.data.refit is not None:
                self.refit_label.setText(f"refitted in {self.data.refit.seconds:.1f} s; "
                                         f"{waiting} changed proposals not settled")
            else:
                self.refit_label.setText("" if self.refit_box.isChecked() else "off: the stored proposals")
        if self.listing is None:
            return
        at = self.found.verticalScrollBar().value()
        self.found.clear()
        if self.listing == "changed":
            for key, change, settled in changes:
                t = self.data.tracklets[key[0]][key[1]]
                if settled is None:
                    text = f"{change.previous or 'nothing'} → {t.proposal.slot or 'nothing'} ({t.proposal.confidence})"
                    buttons = [("Right (A)", lambda k=key: self._on_change(k, self.accept_selected)),
                               ("Revert (R)", lambda k=key: self._on_change(k, self.revert_selected))]
                else:
                    mark = {"right": "✓ right", "reverted": "↩ reverted", "decided": "✓ decided otherwise"}[settled]
                    text, buttons = f"{change.previous or 'nothing'} → {change.new or 'nothing'}   {mark}", []
                self._list_entry(t, t.first_frame, t.last_frame, text, None, buttons, settled is not None)
        else:
            for f, cleared in [(f, False) for f in flags] + [(f, True) for f in self.data.cleared_flags()]:
                t = self.data.tracklets[f.camera_id][f.tracklet_id]
                text = f"{f.slot}: " + "; ".join(evidence for _, evidence in f.reasons)
                button = (("Restore", lambda f=f: self.restore_flag(f)) if cleared
                          else ("Clear flag (F)", lambda f=f: self.dismiss_flags([f])))
                self._list_entry(t, f.first_frame, f.last_frame, ("cleared   " if cleared else "") + text, f.id,
                                 [button], cleared)
        self.found.verticalScrollBar().setValue(at)

    def _list_entry(self, t: Tracklet, first: int, last: int, text: str, flag_id, buttons: list, done: bool) -> None:
        """A row of the list: its buttons first, so that long evidence does not push them out of view."""
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(4, 1, 4, 1)
        for name, fn in buttons:
            button = QPushButton(name)
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda _=False, fn=fn: fn())
            lay.addWidget(button)
        label = QLabel(f"{self.data.labels.get(t.camera_id, t.camera_id)} #{t.tracklet_id} "
                       f"{self.data.time_of(t.camera_id, first):.2f} s   {text}")
        label.setEnabled(not done)                   # greyed
        lay.addWidget(label)
        lay.addStretch()
        item = QListWidgetItem()
        item.setToolTip(text.replace("; ", "\n"))
        item.setData(Qt.UserRole, (t.camera_id, t.tracklet_id, first, last, flag_id))
        item.setSizeHint(row.sizeHint())
        self.found.addItem(item)
        self.found.setItemWidget(item, row)
        if t is self.sheet.selection and flag_id in (None, self._flag):
            self.found.setCurrentItem(item)

    def show_list(self, which: str) -> None:
        """Show the changed proposals or the flags; again to hide."""
        self.listing = None if self.listing == which else which
        self.found.setVisible(self.listing is not None)
        self._refresh_refit()

    def go_to_entry(self, item: QListWidgetItem) -> None:
        camera, tracklet_id, first, last, self._flag = item.data(Qt.UserRole)
        self._go_to_stretch(self.data.tracklets[camera][tracklet_id], first, last)

    def _go_to_stretch(self, t: Tracklet, first: int, last: int) -> None:
        """Select the part in the middle of the stretch; from the changed list, an undecided part."""
        part = self.data.part_at(t, (first + last) // 2)
        if self.listing == "changed" and self.data.decided(t, part):
            part = next((p for p in self.data.parts_of(t) if not self.data.decided(t, p)), part)
        self.go_to(t, part)
        self._refresh_refit()

    def _on_change(self, key: tuple[str, int], action) -> None:
        """A button of a changed entry: select its tracklet, then do what its key does."""
        t = self.data.tracklets[key[0]][key[1]]
        self._go_to_stretch(t, t.first_frame, t.last_frame)
        action()

    def clear_settled(self) -> None:
        self.data.clear_settled()
        self._refresh_refit()
        self._refresh_hint()

    def _flags_changed(self) -> None:
        """After a flag was cleared or restored: the decisions are as they were, nothing to refit."""
        self.sheet.refresh()
        self._refresh_progress()
        self._refresh_hint()
        self._refresh_refit()

    def dismiss_flags(self, flags: list) -> None:
        if self.data.dismiss(flags):
            self._flags_changed()

    def dismiss_selected(self) -> None:
        target = self._target()
        if target is not None:
            self.dismiss_flags(self.data.flags_of(*target))

    def restore_flag(self, flag) -> None:
        self.data.restore(flag)
        self._flags_changed()

    def save_placements(self) -> bool:
        """Store the refitted placements and proposals; False if not done."""
        if self.data.refit is None:
            return False
        running = " A refit was still running: the last decisions are not in them." if self.refit_thread else ""
        try:
            set_id, proposal_set = self.data.save_refit(self.held)
        except (ValueError, OSError, sqlite3.Error) as error:
            QMessageBox.warning(self, "Save placements", str(error))
            return False
        self.unsaved = bool(running)
        sets = ", ".join(s[:8] for s in set_id.split(", "))
        self.hint.setText(f"Saved placement set {sets} and proposal set {proposal_set[:8]}; the next review "
                          f"starts from them.{running}")
        return True

    def _refresh_status(self) -> None:
        mine = list(self.data.tracklets[self.camera].values())
        found = [(t, p) for t in mine for p in self.data.parts_of(t)]
        done = sum(1 for t, p in found if self.data.decided(t, p))
        todo = sum(1 for t, p in found if self.data.needs_review(t, p))
        missed = sum(1 for t, p in found if t.proposal.slot is None and self.data.needs_review(t, p))
        check = sum(1 for t, p in found if self.data.needs_review(t, p, check_only=True))
        self.status.setText(f"{self.camera_box.currentText()}: {len(mine)} tracklets in {len(found)} parts, "
                            f"{done} decided, {todo - missed} undecided with a proposal and {missed} possibly "
                            f"missed ({check} to check), "
                            f"{len(self.sheet._dups)} slot overlaps")

    def _refresh_progress(self) -> None:
        ranges, cameras = self.data.ranges, list(self.data.tracklets)
        self.table.setVisible(bool(ranges))
        self.table.setRowCount(len(ranges))
        self.table.setColumnCount(len(cameras))
        self.table.setHorizontalHeaderLabels([self.data.labels.get(c, c) for c in cameras])
        self.table.setVerticalHeaderLabels(
            [f"{r.name} {r.role} {r.time_start_s:g}-{r.time_end_s:g} s" for r in ranges])
        self._cells = {}
        for i, cell in enumerate(self.data.progress()):
            if self.data.refit is not None:       # the refit's checks, not just two dots on one slot
                cell.flagged = sum(f.camera_id == cell.camera_id and cell.range.meets(
                    self.data.time_of(f.camera_id, f.first_frame), self.data.time_of(f.camera_id, f.last_frame + 1))
                    for f in self.data.flags())
            row, col = divmod(i, len(cameras))
            self._cells[row, col] = cell
            share = f" · {int(100 * cell.decided_s / cell.proposed_s)}% time" if cell.proposed_s else ""
            item = QTableWidgetItem(f"{cell.decided}/{cell.proposed}{share}\n"
                                    f"check {cell.to_check} · bulk {cell.bulk} · flags {cell.flagged}")
            item.setToolTip(f"Decided, of the tracklets or parts with a proposal: {cell.decided} of {cell.proposed}\n"
                            f"Decided without a proposal: {cell.other_decided}\n"
                            "check: undecided and not high; flags: decisions that disagree with the geometry "
                            "(without a refit, only a slot that another dot holds at the same time)\n"
                            "Click: the first undecided one")
            self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.table.resizeRowsToContents()
        rows = sum(self.table.rowHeight(i) for i in range(min(len(ranges), 4)))     # more ranges scroll
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + rows
                                  + self.table.horizontalScrollBar().sizeHint().height() + 4)

    def go_to_cell(self, row: int, col: int) -> None:
        cell = self._cells[row, col]
        if cell.first_undecided is None:
            self.hint.setText(f"Nothing undecided with a proposal in range {cell.range.name} of this camera.")
            return
        tid, first, last = cell.first_undecided
        t = self.data.tracklets[cell.camera_id][tid]
        # the middle of the part's time inside the range
        a = max(first, self.data.frame_at(cell.camera_id, cell.range.time_start_s))
        b = min(last, self.data.frame_at(cell.camera_id, cell.range.time_end_s))
        self.go_to(t, (first, last), at_frame=(a + max(a, b)) // 2)

    def marker_job(self, which: str, time_range: tuple[float, float] | None = None) -> None:
        """Open the calibrate or the mask-from-pose dialog for this run; the range is the one given or
        the one last dragged."""
        from app.ui import marker_windows as jobs
        conn = self.data.conn
        capture = conn.execute("SELECT capture_id FROM trials WHERE id=?", (self.data.trial_id,)).fetchone()[0]
        preset = {"subject_id": self.data.subject_id, "time_range": time_range or self.last_range,
                  "trial_id": self.data.trial_id}
        if which == "calibrate":
            self.job_window = jobs.open_calibrate(conn, capture, self, dot_run=self.data.detection_run_id, **preset)
        else:
            self.job_window = jobs.open_mask_from_pose(conn, capture, self, **preset)

    def marker_screen(self, which: str) -> None:
        """Open the placements, freeze, refit or scores screen for this run's subject."""
        from app.ui.truth_windows import marker_screen
        conn = self.data.conn
        capture = conn.execute("SELECT capture_id FROM trials WHERE id=?", (self.data.trial_id,)).fetchone()[0]
        self.screen_window = marker_screen(which, conn, capture, self.data.trial_id, self.window(),
                                           subject_id=self.data.subject_id, detection_run=self.data.detection_run_id)
        if which == "freeze" and self.screen_window is not None:
            self.screen_window.show_tracklet.connect(self.show_tracklet)

    def show_tracklet(self, detection_run_id: str, camera_id: str, tracklet_id: int, first: int, last: int) -> None:
        t = self.data.tracklets.get(camera_id, {}).get(tracklet_id)
        if detection_run_id == self.data.detection_run_id and t is not None:
            self.go_to(t, (first, last))
            self.window().raise_()

    def detect_dots(self, time_range: tuple[float, float] | None = None) -> None:
        """Open the dot detection window on this run's trial, at the dragged range (else the run's own), the playhead
        and the focused camera."""
        from app.ui.dot_detection_window import open_dot_detection

        run = self.data.conn.execute("SELECT time_start_s, time_end_s FROM detection_runs WHERE id = ?",
                                     (self.data.detection_run_id,)).fetchone()
        path = self.data.conn.execute("PRAGMA database_list").fetchone()[2]
        t0, t1 = time_range or self.last_range or (run[0], run[1])
        self.detect_window = open_dot_detection(self.data.conn, path, self.data.trial_id, self, (t0, t1),
                                                self.frame.t, self.data.labels.get(self.camera, self.camera))

    def range_dragged(self, t0: float, t1: float, pos) -> None:
        self.last_range = (t0, t1)
        menu = QMenu()                          # freed on return; see run_menu
        roles = {menu.addAction(f"New {role} range, {t0:g}-{t1:g} s"): role for role in RANGE_COLOURS}
        menu.addSeparator()
        detect = menu.addAction(f"Detect dots in {t0:g}-{t1:g} s…")
        calibrate = menu.addAction(f"Calibrate markers in {t0:g}-{t1:g} s…")
        mask = menu.addAction(f"Mask from the tracked pose in {t0:g}-{t1:g} s…")
        chosen = self.run_menu(menu, pos)
        if chosen is detect:
            self.detect_dots((t0, t1))
            return
        if chosen is calibrate or chosen is mask:
            self.marker_job("calibrate" if chosen is calibrate else "mask", (t0, t1))
            return
        role = roles.get(chosen)
        if role is None:
            return
        used = {r.name for r in self.data.ranges}
        suggested = next((n for n in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if n not in used), "")
        name, ok = QInputDialog.getText(self, f"New {role} range", "Name:", text=suggested)
        if not ok:
            return
        try:
            self.data.add_range(name, t0, t1, role)
        except ValueError as error:
            QMessageBox.warning(self, "New range", str(error))
            return
        self._changed()

    def rest_menu(self, menu: QMenu, r: Range) -> QMenu:
        """Offer to mark what is left of the camera in the learn range *r*, sparing the proposals of
        one or more subjects; each entry says how many tracklets it marks."""
        names = self.data.spared_by()
        sub = menu.addMenu(f"Mark the rest of {self.camera_box.currentText()} in range {r.name} as not a marker")
        for n in range(1, len(names) + 1):
            for spared in combinations(names, n):
                count = len({t.tracklet_id for t, _ in self.data.rest_parts(self.camera, r, set(spared))})
                action = sub.addAction(
                    f"{count} tracklets: all undecided ones wholly inside, except those proposed for "
                    + " or ".join(names[s] for s in spared),
                    lambda spared=set(spared): self.mark_rest(r, spared))
                action.setEnabled(count > 0)
        return sub

    def mark_rest(self, r: Range, spared: set) -> None:
        found = self.data.rest_parts(self.camera, r, spared)
        self.sheet.mark({(t.tracklet_id, part): t for t, part in found})
        self.reject_marked()

    def range_menu(self, r: Range, pos) -> None:
        menu = QMenu()                          # freed on return; see run_menu
        if r.role == "learn":
            self.rest_menu(menu, r)
        delete = menu.addAction(f"Delete range {r.name} ({r.role}); decisions stay")
        if self.run_menu(menu, pos) is delete:
            self.data.remove_range(r.id)
            self._changed()

    def toggle_zoom(self) -> None:
        """Back to the whole frame in the focused camera, and stop following the selection."""
        self.follow_box.setChecked(False)
        self.frame.reset_view(self.camera)

    def go_to(self, t: Tracklet, part: tuple[int, int], at_frame: int | None = None) -> None:
        """Select the tracklet with the playhead on *at_frame*, by default the middle of *part*."""
        if t.camera_id != self.camera:
            self.camera_box.setCurrentIndex(self.camera_box.findData(t.camera_id))
        frame = (part[0] + part[1]) // 2 if at_frame is None else at_frame
        self.sheet.playhead = self.data.time_of(t.camera_id, frame)
        self.sheet.select(t)
        self.walk = (t, part, self.data.walk_slot(t))
        self.sheet.reveal(t)
        self._refresh_hint()

    def go_next(self, check_only: bool = False, next_row: bool = False) -> None:
        walk = self.walk
        nxt = self.data.next_part(self.camera, None if walk is None else walk[:2], check_only,
                                  self.by_time_box.isChecked(), None if walk is None else walk[2], next_row)
        if nxt is not None:
            self.go_to(*nxt)

    def go_unassigned(self) -> None:
        target = self._target()
        at = ((self.data.frame_at(self.camera, self.sheet.playhead), -1) if target is None
              else (target[1][0], target[0].tracklet_id))
        nxt = self.data.next_unassigned(self.camera, at)
        if nxt is None:
            self.hint.setText("No undecided tracklet without a slot is left in this camera.")
            return
        walk = self.walk
        self.go_to(*nxt)
        self.walk = walk
        self._refresh_hint()

    def _assign(self, target, slot: str) -> None:
        self.data.decide(*target, "assign", slot)
        self._changed()

    def _each(self, act) -> None:
        """Apply *act* (tracklet, part) -> bool to every selected part, as one undo step; the parts selected
        together when there are several, else the single selection."""
        if self.sheet.marked:
            targets = [(t, part) for (_, part), t in self.sheet.marked.items() if part in self.data.parts_of(t)]
        else:
            target = self._target()
            targets = [] if target is None else [target]
        start = len(self.data.undo)
        changed = [act(t, part) for t, part in targets]
        self.data._as_one_action(start)
        if any(changed):
            self._changed()

    def accept_selected(self) -> None:
        self._each(self.data.accept)

    def revert_selected(self) -> None:
        self._each(self.data.revert)

    def assign_likely(self, n: int) -> None:
        target, likely = self._target(), self.likely()
        if target is not None and n <= len(likely):
            self._assign(target, likely[n - 1])

    def pick_slot(self) -> None:
        target = self._target()
        if target is None:
            return
        self._stop_play()
        picker = SlotPicker(self, self.likely(), self.data.groups, self.data.not_placed)
        if picker.exec() and picker.slot:
            self._assign(target, picker.slot)

    def split_selected(self) -> None:
        t = self.sheet.selection
        if t is None:
            return
        self._stop_play()
        if self.data.split(t, self.data.frame_at(self.camera, self.sheet.playhead)):
            self._changed()
        else:
            self.hint.setText("To split, put the playhead inside the selected tracklet, after its first frame.")

    def assign_suspect_stretch(self) -> None:
        t = self.sheet.selection
        if t is None:
            return
        self._stop_play()
        if self.data.assign_suspect_stretch(t):
            self._changed()

    def toggle_play(self) -> None:
        if self.playback.is_playing:
            self._stop_play()
        elif self.sheet.selection is not None:
            part = self.sheet.chosen_part()
            self._start_play(self.data.time_of(self.camera, part[0]), self.data.time_of(self.camera, part[1] + 1), loop=True)

    def reject_selected(self) -> None:
        if self.sheet.marked:
            self.reject_marked()
        else:
            self._decide_selected("reject")

    def reject_marked(self) -> None:
        marked, done, scored = self.data.reject_parts([(t, part) for (_, part), t in self.sheet.marked.items()])
        self.sheet.marked = {}
        self.notice = (f"Marked {marked} as not a marker" + (" (Ctrl+Z undoes all of them)." if marked else ".")
                       + (f" {done} decided already were left as they are." if done else "")
                       + (f" {scored} in score ranges were left." if scored else ""))
        if marked:
            self._changed()
        else:
            self.sheet.update()
            self._refresh_hint()

    def other_selected(self) -> None:
        self._decide_selected("other")

    def _decide_selected(self, kind: str) -> None:
        def act(t, part) -> bool:
            self.data.decide(t, part, kind, None)
            return True
        self._each(act)

    def accept_all_high(self) -> None:
        left = self.data.accept_all_high(self.camera)
        self._changed()
        if left:
            self.hint.setText(f"{left} in score ranges were left to be decided one by one.")

    def undo(self) -> None:
        self._stop_play()
        self.notice = ""
        flags_only = bool(self.data.undo) and all(a in ("dismiss", "restore") for a, _ in self.data.undo[-1])
        if self.data.undo_last():
            self._flags_changed() if flags_only else self._changed()

    def why_hover(self, camera: str, x: float, y: float, slot: str | None) -> None:
        """The pointer moved over a place of a picture: drop the answer shown and, once it rests, ask the
        detector about the area under it."""
        self._hide_why()
        self._why_next = (camera, x, y, slot)
        self.why_timer.start()

    def _hide_why(self) -> None:
        self._why_seq += 1
        self.why_timer.stop()
        self._why_next = None
        QToolTip.hideText()
        self.why_line.clear()

    def _ask_hovered(self) -> None:
        if self._why_next is not None and self._why_asked is None:
            camera, x, y, slot = self._why_next
            self._why_next = None
            self.ask_why(camera, x, y, slot)

    def ask_why(self, camera: str, x: float, y: float, slot: str | None = None) -> None:
        """The detector's reason for a missing dot at (x, y) of the camera's picture at the playhead, from the settings the
        run recorded, as one line (:class:`app.pose.dot_detection.DotCheckWorker`; the details are its tooltip)."""
        from app.pose.dot_detection import DotCheckWorker

        if self.why_worker is None:
            run = self.data.conn.execute(
                "SELECT shot_id, sync_config_id, time_start_s, time_end_s FROM detection_runs WHERE id = ?",
                (self.data.detection_run_id,)).fetchone()
            path = self.data.conn.execute("PRAGMA database_list").fetchone()[2]
            labels = [self.data.labels.get(c, c) for c in self.data.tracklets]
            self.why_worker = DotCheckWorker(path, run[0], run[1], run[2], run[3], labels,
                                             run_id=self.data.detection_run_id)
            self.why_worker.verdict.connect(self._show_why)
            self.why_worker.failed.connect(self._why_failed)
            self.why_worker.start()
        label = self.data.labels.get(camera, camera)
        radius = self.frame.panes[camera].query_radius()
        extra = {} if radius is None else {"radius": radius}
        self._why_asked = (camera, slot, self._why_seq)
        self.why_worker.why(label, self.data.frame_at(camera, self.frame.t), (x, y), **extra)

    def _why_answered(self) -> str | None:
        asked, self._why_asked = self._why_asked, None
        if self._why_next is not None:
            self._ask_hovered()
        return asked

    def _show_why(self, result: dict) -> None:
        line, details = result["why"]
        asked = self._why_answered()
        if asked and asked[2] != self._why_seq:            # the pointer has moved on since the question
            return
        slot = asked[1] if asked else None
        text = f"{slot}: {line}"[:WHY_LINE_CHARS] if slot else line
        self.why_line.setText(text)
        self.why_line.setToolTip(details)
        if asked and self.frame.underMouse():
            QToolTip.showText(QCursor.pos(), text, self.frame)

    def _why_failed(self, message: str) -> None:
        self._why_answered()
        self.why_line.setText(f"Cannot say: {message.splitlines()[0]}"[:WHY_LINE_CHARS])
        self.why_line.setToolTip(message)

    def context_menu(self, t: Tracklet, pos) -> None:
        if t is not self.sheet.selection:
            self.sheet.select(t)
        part = self.sheet.chosen_part()
        current = self._slot_in(t, part)
        split_apart = len(self.data.parts_of(t)) > 1
        menu = QMenu()                          # freed on return; see run_menu

        def act(to: QMenu, text: str, fn) -> None:
            to.addAction(text, lambda: (fn(), self._changed()))

        def add_slot(to: QMenu, text: str, s: str) -> None:
            act(to, text, lambda: self.data.decide(t, part, "assign", s))

        if t.proposal.slot and not self.data.decided(t, part):
            add_slot(menu, f"Accept {t.proposal.slot}", t.proposal.slot)
        assign = menu.addMenu("Assign to")
        for i, s in enumerate(self.likely(), 1):
            add_slot(assign, f"&{i}  {s}", s)
        assign.addAction("Find a slot… (Space)", self.pick_slot)
        assign.addSeparator()
        for g, slots in self.data.groups.items():
            sub = assign.addMenu(g)
            for s in slots:
                add_slot(sub, s, s)
        menu.addAction("Split here (S)", self.split_selected)
        stretch = self.data.suspect_stretch(t)
        if stretch:
            menu.addAction(f"Split here and give that part to {stretch[2]} (W)", self.assign_suspect_stretch)
        g = self.data.group_for(t)
        if current is None and g is not None and g.cluster is not None:
            n, members = g.cluster, len(self.data.unassigned.clusters[g.cluster].members)
            together = menu.addMenu(f"Assign its cluster ({members} tracklets) to")
            for s in self.likely():
                together.addAction(s, lambda s=s: self.assign_cluster(n, s, t))
            together.addSeparator()
            for bone, slots in self.data.groups.items():
                sub = together.addMenu(bone)
                for s in slots:
                    sub.addAction(s, lambda s=s: self.assign_cluster(n, s, t))
        if split_apart:
            act(menu, "Join parts", lambda: self.data.join(t))
        if current and current not in SECTION_OF:
            act(menu, f"Not {current} (forbid)", lambda: self.data.decide(t, part, "forbid", current))
        act(menu, "Not a marker (clutter) (Delete)", lambda: self.data.decide(t, part, "reject", None))
        act(menu, "Marker of another subject", lambda: self.data.decide(t, part, "other", None))
        if split_apart:
            act(menu, "Clear my edits on this part", lambda: self.data.clear(t, part))
        if any(e.kind != "split" for e in self.data.edits_of(t)):
            act(menu, "Clear my edits on all parts" if split_apart else "Clear my edits", lambda: self.data.clear(t))
        self.run_menu(menu, pos)



class DotSwitch(QWidget):
    """Host of the dot view in a person or object view: a switch "Person tracks | Dots" above the
    host's own widget. The dot view is made when first shown; where the capture has no dot proposals
    the switch says so instead. The run box lists the capture's dot runs by name, range and proposals;
    choosing one without proposals offers "Make dot proposals" for it."""

    time_changed = Signal(float)         # the dot view's playhead, for the host's panels that follow time

    def __init__(self, conn: sqlite3.Connection, capture_id: str, own: QWidget, own_title: str,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.conn, self.own, self.capture_id = conn, own, capture_id
        self.view: DotView | None = None
        self.runs: list[tuple[str, str, int, str]] = []
        self._inputs: dict | None = None
        self._job = None
        self._fine_timing = FineTiming()
        self._fine_timing.waiting.connect(self._show_fine_timing)
        self._made_run: str | None = None           # detection run the proposals being made are for
        self.own_button, self.dots_button = QPushButton(own_title), QPushButton("Dots")
        for b in (self.own_button, self.dots_button):
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
        self.own_button.setChecked(True)
        self.run_box = QComboBox()
        self.make_button = QPushButton("Make dot proposals")
        self.make_button.setFocusPolicy(Qt.NoFocus)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)            # the pass reports no steps
        self.progress.setMaximumWidth(120)
        self.progress.hide()
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.hide()
        bar = QHBoxLayout()
        bar.setContentsMargins(4, 2, 4, 2)
        for w in (self.own_button, self.dots_button, self.run_box, self.make_button, self.progress):
            bar.addWidget(w)
        self.top_bar = bar
        bar.addWidget(self.notice, 1)
        bar.addWidget(SkipButton(self._fine_timing, "Go on with quick timing"))
        bar.addStretch()
        self.stack = QStackedWidget()
        self.stack.addWidget(own)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(bar)
        lay.addWidget(self.stack, 1)
        self.own_button.clicked.connect(lambda: self.show_dots(False))
        self.dots_button.clicked.connect(lambda: self.show_dots(True))
        self.run_box.currentIndexChanged.connect(self._run_changed)
        self.make_button.clicked.connect(self.make_proposals)
        self.refresh_runs()

    def _chosen(self) -> tuple[str, str, int, str] | None:
        """The run chosen in the run box: (trial id, detection run id, proposals, label)."""
        data = self.run_box.currentData()
        return next((r for r in self.runs if (r[0], r[1]) == data), None)

    def refresh_runs(self) -> None:
        """Read the dot runs and their proposals, and whether the chosen run (where it has no proposals), else the
        newest dot run, can be given some."""
        runs = dot_runs(self.conn, self.capture_id)
        if runs != self.runs:
            current = self.run_box.currentData()
            self.runs = runs
            self.run_box.blockSignals(True)
            self.run_box.clear()
            for trial, run, _n, label in runs:
                self.run_box.addItem(label, (trial, run))
            if current is not None:
                self.run_box.setCurrentIndex(max(0, self.run_box.findData(current)))
            self.run_box.blockSignals(False)
        self.run_box.setVisible(len(runs) > 1)
        chosen = self._chosen()
        target = chosen[1] if chosen is not None and not chosen[2] else None
        busy = self._job is not None
        self._inputs, why = (None, "") if self.conn is None else proposal_inputs(self.conn, self.capture_id, target)
        self.make_button.setVisible(self._inputs is not None)
        self.make_button.setEnabled(not busy)
        with_proposals = any(n for _t, _r, n, _l in runs)
        self.dots_button.setEnabled(with_proposals and (chosen is None or bool(chosen[2])))
        if not with_proposals:
            self.dots_button.setToolTip("This capture has no dot proposals" + (f": {why}" if why else ""))
        elif chosen is not None and not chosen[2]:
            self.dots_button.setToolTip(f"{chosen[3]}: make its proposals first" + (f" ({why})" if why else ""))
        else:
            self.dots_button.setToolTip("")

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_runs()             # proposals or a calibration may have been made meanwhile

    def make_proposals(self) -> None:
        """Propose the slots of the chosen dot run (where it has none, else of the newest) on a worker thread, then
        open the dot view on it."""
        from app.ui.marker_windows import JobThread, session_path_of
        from posetrak.markers.proposals import propose_from_sets

        if self._inputs is None or self._job is not None:
            return
        args = dict(self._inputs)
        self._made_run = args["detection_run"]

        fine_timing = self._fine_timing

        def job(conn, _progress, cancelled):
            fine_timing.of_dots(conn, args["detection_run"], args["t0"], args["t1"], cancelled)
            propose_from_sets(conn, args.pop("set_ids"), args.pop("detection_run"), args.pop("pose_runs"),
                              args.pop("t0"), args.pop("t1"))

        self._job = thread = JobThread(session_path_of(self.conn), job)
        _proposal_jobs.add(thread)
        thread.finished.connect(lambda: _proposal_jobs.discard(thread))
        thread.done.connect(self._proposals_made)
        thread.failed.connect(self._proposals_failed)
        self.make_button.setEnabled(False)
        self.progress.show()
        self.notice.setText("Making dot proposals…")
        self.notice.show()
        thread.start()

    def _show_fine_timing(self, text: str, _share: float) -> None:
        if self._job is not None:
            self.notice.setText(text or "Making dot proposals…")

    def _proposals_made(self, _result) -> None:
        self._job = None
        self.progress.hide()
        self.notice.hide()
        self.refresh_runs()
        made = next(((t, r) for t, r, _n, _l in self.runs if r == self._made_run), None)
        self.run_box.setCurrentIndex(max(0, self.run_box.findData(made)))     # the run just given proposals
        if self.view is not None and self.view.data.detection_run_id != self._made_run:
            self._run_changed()
        self.show_dots(True)

    def _proposals_failed(self, message: str) -> None:
        self._job = None
        self.progress.hide()
        self.refresh_runs()
        self.notice.setText(f"No proposals were made: {message}")
        self.notice.show()

    def show_dots(self, on: bool) -> bool:
        """Switch to the dot view (made on first use) or back; False if the dot view could not be made."""
        if on and self.view is None and not self._make():
            on = False
        if not on and self.view is not None and self.stack.currentWidget() is self.view \
                and not self.view.confirm_close():
            on = True
        if self.view is not None:
            if on:
                self.view.showing_box.fill()        # a tracking run or truth set may have been made meanwhile
            self.view.showing.setVisible(on and self.view.showing_box.count() > 1)     # hidden with one choice
        self._carry_time(on)
        self.stack.setCurrentWidget(self.view if on else self.own)
        self.own_button.setChecked(not on)
        self.dots_button.setChecked(on)
        if on:
            self.view.frame.panes[self.view.camera].setFocus(Qt.OtherFocusReason)    # keys work without a click
        return on

    def _show_preparing(self, done: int, total: int) -> None:
        """Say that the cameras' time maps are being prepared, and let the window repaint."""
        self.notice.setText(f"Preparing the cameras' time maps ({done} of {total})…" if done < total else "")
        self.notice.setVisible(done < total)
        QApplication.processEvents()

    def _carry_time(self, to_dots: bool) -> None:
        """The view switched to starts where the one left was, where that time is in it."""
        if self.view is None:
            return
        if to_dots:
            t = getattr(self.own, "_current_t", None)
            start, end = self.view.sheet.extent
            if t is not None and start <= t <= end:
                self.view._time(t)
        else:
            seek = getattr(self.own, "seek", None)
            if seek is not None:
                seek(self.view.sheet.playhead)
                self.view.time_changed.emit(self.view.sheet.playhead)

    def _make(self) -> bool:
        chosen = self._chosen()
        if chosen is not None and not chosen[2]:
            self.notice.setText(f"{chosen[3].split(' · ')[0]} has no proposals yet"
                                + (": Make dot proposals" if self._inputs is not None else ""))
            self.notice.show()
            return False
        trial, run = self.run_box.currentData()
        try:
            data = data_for(self.conn, trial, run)
            warm_clock(data, self._show_preparing)
            view = DotView(data)
        except (ValueError, OSError, KeyError, sqlite3.Error) as error:
            self.notice.setText(f"The dot view cannot be opened: {error}")
            self.notice.show()
            return False
        self.notice.hide()
        self.view = view
        self.top_bar.insertWidget(self.top_bar.indexOf(self.run_box) + 1, view.showing)
        view.time_changed.connect(self.time_changed)
        self.stack.addWidget(view)
        return True

    def _run_changed(self) -> None:
        self.refresh_runs()                         # what Make dot proposals and Dots act on
        if self.view is None:
            chosen = self._chosen()
            if chosen is not None and not chosen[2]:
                self._make()                        # says the run has no proposals yet
            else:
                self.notice.hide()
            return
        showing = self.stack.currentWidget() is self.view
        if not self.view.confirm_close():
            return
        self.stack.removeWidget(self.view)
        self.view.showing.deleteLater()
        self.view.shutdown()
        self.view.deleteLater()
        self.view = None
        self.show_dots(showing)

    def shutdown(self) -> None:
        if self._job is not None:
            self._job.cancel()          # nobody waits for the fine timing now; proposals being made are finished
        if self.view is not None:
            self.view.shutdown()
