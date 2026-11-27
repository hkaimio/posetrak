# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""page_extrinsics.py — Extrinsic calibration import and auto-calibration.

Public classes
--------------
ExtrinsicsStatusDialog
    Status-first entry point (UX Phase 2): a per-camera solved/not-solved
    summary, with "Calibrate…" (opens ExtrinsicsAutoCalibDialog) and
    "Calibrate from box video…" (opens BoxVideoDialog) and "Import TOML…"
    (opens ExtrinsicsImportDialog) actions. This is what
    CapturePanel's "Extrinsics…" button opens.

ExtrinsicsImportWidget
    Reusable core widget for TOML import only (as of UX Phase 3 — the
    GUI-native workflow routes through ExtrinsicsStatusDialog instead).
    Call ``set_session(conn, session_id, shot_ids)`` before showing. Emits
    ``imported(str)`` with the new calibration ID on success.

ExtrinsicsAutoCalibDialog
    Semi-automatic extrinsics dialog.  Takes a list of CamCalibState objects
    (with images loaded), runs SIFT matching + bundle adjustment in a background
    thread, lets the user add manual control points, then writes the result
    directly to the session DB.

ExtrinsicsPage
    QWizardPage hosting ExtrinsicsImportWidget.  Reads conn / session_id from
    ``wizard.session_conn`` / ``wizard.session_id`` on initializePage().
    Always completable — extrinsics are optional at wizard time.

ExtrinsicsImportDialog
    Standalone QDialog wrapping ExtrinsicsImportWidget (TOML import only),
    for use from ExtrinsicsStatusDialog's "Import TOML…" button, the pose
    extraction window, or any other context needing just a TOML import.
"""
from __future__ import annotations

import datetime
import logging
import re
import sqlite3
import struct
import threading
import tomllib
from pathlib import Path

_log = logging.getLogger(__name__)

import cv2
import numpy as np
from PySide6.QtCore import QLocale, QRect, QThread, Qt, Signal
from PySide6.QtGui import QColor, QDoubleValidator, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from app.setup.extrinsics_solver import (
    CalibResult,
    CamCalibState,
    CamPosObs,
    ControlPoint,
    MarkerGroup,
    ObsPoint,
    _Cancelled,
    _proj_matrix,
    _undistort_pts,
    load_control_points,
    marker_local_corners,
    run_calibration,
    save_control_points,
    write_extrinsics_to_db,
)
from app.setup.fiducial_markers import (
    ArucoDetector,
    CharucoBoardDetection,
    CharucoDetector,
    MarkerRigConfig,
    MarkerRigDetector,
    anchor_from_charuco_board,
    anchor_from_marker_rig,
    load_marker_body_yaml,
    load_marker_body_yaml_file,
    merge_detections_into_groups,
)
from app.setup.video_scrub_bar import VideoScrubBar
from posetrak.db.import_extrinsics import import_extrinsics
from posetrak.db.manage_marker_body import (
    delete_marker_body,
    delete_scene_marker_body,
    import_marker_body,
    list_marker_bodies,
    list_scene_marker_bodies,
    list_scene_marker_bodies_by_group,
    list_scene_marker_group_names,
    upsert_scene_marker_body,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CP_COLORS = [
    QColor(220, 80, 80),
    QColor(80, 200, 80),
    QColor(80, 120, 220),
    QColor(220, 180, 0),
    QColor(200, 80, 200),
    QColor(0, 200, 200),
]

# Curated subset of cv2.aruco's dictionaries -- the full ARUCO_DICTIONARIES
# map (fiducial_markers.py) has ~20 entries; these are the ones actually
# common in printed calibration markers.
_ARUCO_DICTIONARY_CHOICES = [
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250",
    "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250",
    "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250",
    "DICT_ARUCO_ORIGINAL",
]

# Gold, distinct from _CP_COLORS, for drawn ArUco marker corner overlays.
_ARUCO_MARKER_COLOR = QColor(255, 200, 40)

# Cyan, distinct from both _CP_COLORS and _ARUCO_MARKER_COLOR, for drawn
# ChArUco board corner overlays.
_CHARUCO_CORNER_COLOR = QColor(0, 210, 230)

# Magenta, distinct from all of the above, for drawn portable-rig marker
# corner overlays (Phase 8).
_RIG_MARKER_COLOR = QColor(230, 60, 220)

# Matches a rig/loaded-marker-config corner ControlPoint's name, as built
# by anchor_from_marker_rig: f"rig_{marker_id}_c{corner_index}". Used to
# recover (marker_id, corner_index) for per-row Data table tracking
# (selection highlighting, per-corner/per-marker removal -- 2026-08-15
# follow-up) without re-deriving it from _rig_detections_by_camera.
_RIG_CORNER_NAME_RE = re.compile(r"^rig_(.+)_c(\d+)$")


_EXTRINSIC_SOLVE_RANGE_SQL = (
    "(SELECT printf(' [%g, %g) s', w.start_s, w.end_s) "
    "FROM wand_extrinsic_candidates w "
    "WHERE w.extrinsic_calibration_id=extrinsic_calibrations.id "
    "AND w.start_s IS NOT NULL) AS solve_range"
)


def _parse_rig_corner_name(name: str) -> tuple[str, int] | None:
    m = _RIG_CORNER_NAME_RE.match(name)
    if m is None:
        return None
    return m.group(1), int(m.group(2))


def _lighten_color(color: QColor, amount: float = 0.45) -> QColor:
    """Blend *color* toward white by *amount* (0 = unchanged, 1 = white)
    -- used for the Data table's selected-row highlight in camera views
    (2026-08-15 follow-up), alongside the existing thicker white-ring
    treatment ``_ClickableImageWidget.paintEvent`` already draws for
    ``selected=True`` markers."""
    return QColor(
        int(color.red() + (255 - color.red()) * amount),
        int(color.green() + (255 - color.green()) * amount),
        int(color.blue() + (255 - color.blue()) * amount),
    )


def _centered_cell_widget(inner: QWidget) -> QWidget:
    """Wrap *inner* (typically a bare, unlabelled QCheckBox) in a
    zero-margin, centered container -- a checkbox added directly via
    ``QTableWidget.setCellWidget`` otherwise sits left-aligned with its
    own built-in indent, off-center under a centered column header. Used
    by the per-camera results table's Refine/Lock/Excl columns (UX
    Phase 4)."""
    wrapper = QWidget()
    layout = QHBoxLayout(wrapper)
    layout.addWidget(inner)
    layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.setContentsMargins(0, 0, 0, 0)
    return wrapper


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------


def _resolve_intrinsics(ic: sqlite3.Row) -> dict:
    """Build the K/K_orig/dist/fisheye dict used by CamCalibState from an
    intrinsics_calibrations row."""
    fx, fy, cx, cy = ic["fx"], ic["fy"], ic["cx"], ic["cy"]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    K_orig = K.copy()
    if ic["matrix_original"]:
        vals = struct.unpack("<9d", bytes(ic["matrix_original"]))
        K_orig = np.array(vals).reshape(3, 3)
    if ic["dist_coeffs"]:
        n = len(bytes(ic["dist_coeffs"])) // 8
        dist = np.array(struct.unpack(f"<{n}d", bytes(ic["dist_coeffs"]))).reshape(1, -1)
    else:
        dist = np.zeros((1, 4))
    return {
        "K": K, "K_orig": K_orig, "dist": dist,
        "fisheye": ic["distortion_model"] == "fisheye",
    }


def _load_states_from_capture(
    conn: sqlite3.Connection,
    shot_id: str,
) -> list[CamCalibState]:
    """Load CamCalibState list directly from this capture's video files.

    ``capture_videos.camera_instance_id`` already links each video file
    directly to its camera instance, so intrinsics resolve without going
    through a camera label round-trip.

    ``CamCalibState.image`` is left ``None`` — the caller is expected to
    populate it by scrubbing to an initial frame per camera (see
    ``ExtrinsicsAutoCalibDialog``, which wires a ``VideoScrubBar`` per camera
    using the ``file_path``/``first_frame``/``last_frame`` fields set here).

    Priority for picking the intrinsics calibration:
      1. Per-video override in capture_videos.intrinsics_calibration_id
      2. Mode default (camera_modes.default_intrinsics_calibration_id)
      3. Latest calibration for the camera's mode
    """
    old_factory = conn.row_factory
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT cv.file_path, cv.first_video_frame, cv.last_video_frame,
                   cv.intrinsics_calibration_id AS cv_calib_id,
                   ci.label AS cam_label,
                   cm.id AS camera_mode_id,
                   cm.default_intrinsics_calibration_id AS mode_default_calib_id
            FROM capture_videos cv
            JOIN camera_instances ci ON ci.id = cv.camera_instance_id
            LEFT JOIN camera_modes cm ON cm.id = cv.camera_mode_id
            WHERE cv.shot_id = ?
            ORDER BY ci.label
            """,
            (shot_id,),
        ).fetchall()

        states: list[CamCalibState] = []
        for r in rows:
            calib_id = r["cv_calib_id"] or r["mode_default_calib_id"]
            if calib_id is None and r["camera_mode_id"] is not None:
                latest = conn.execute(
                    "SELECT id FROM intrinsics_calibrations WHERE camera_mode_id = ?"
                    " ORDER BY calibrated_at DESC LIMIT 1",
                    (r["camera_mode_id"],),
                ).fetchone()
                calib_id = latest["id"] if latest else None
            if calib_id is None:
                _log.warning(
                    "  SKIP %s — no intrinsics calibration available", r["cam_label"]
                )
                continue

            ic = conn.execute(
                "SELECT * FROM intrinsics_calibrations WHERE id = ?", (calib_id,)
            ).fetchone()
            if ic is None:
                continue

            states.append(CamCalibState(
                video_id=r["cam_label"],
                label=r["cam_label"],
                calib_id=calib_id,
                file_path=r["file_path"],
                first_frame=r["first_video_frame"],
                last_frame=r["last_video_frame"],
                **_resolve_intrinsics(ic),
            ))
        return states
    finally:
        conn.row_factory = old_factory


def _open_auto_calibrate_dialog(
    parent: QWidget,
    conn: sqlite3.Connection,
    session_id: str,
    shot_ids: list[str],
    on_imported,
) -> None:
    """Shared launcher for the GUI-native, video-scrubbing calibration
    workflow -- both ``ExtrinsicsImportWidget``'s "Auto-calibrate…" button
    and ``ExtrinsicsStatusDialog``'s "Calibrate…" button (UX Phase 2, see
    docs/roadmap/features/extrinsics-improvements/
    extrinsics-ux-redesign.md) open the exact same
    ``ExtrinsicsAutoCalibDialog`` this way, so the "no shot"/"no cameras"
    guard messages and camera-state loading only exist once.

    *on_imported* is connected to the dialog's ``imported`` signal --
    callers differ only in what they do afterward (refresh a label,
    refresh a status screen).
    """
    if not shot_ids:
        QMessageBox.warning(
            parent, "No shot", "No capture/shot ID available — cannot look up camera video files."
        )
        return

    states = _load_states_from_capture(conn, shot_ids[0])
    if not states:
        QMessageBox.warning(
            parent, "No cameras",
            "No cameras with both a video file and an intrinsics calibration "
            "were found for this capture.\n\n"
            "Make sure video files are registered for this capture and "
            "intrinsics are calibrated for its cameras.",
        )
        return

    dlg = ExtrinsicsAutoCalibDialog(states, conn, session_id, shot_ids, parent=parent)
    dlg.imported.connect(on_imported)
    dlg.exec()


# ---------------------------------------------------------------------------
# Clickable camera thumbnail with zoom-on-drag
# ---------------------------------------------------------------------------


class _ClickableImageWidget(QWidget):
    """Camera image widget with zoom-on-drag for precise control-point placement.

    Press-drag-release workflow
    ---------------------------
    Mouse press  → enter zoom mode (image shown at 1:1 pixel ratio, clicked
                   image coordinate stays under cursor)
    Mouse drag   → move placement crosshair; image pans if point goes near edge
    Mouse release→ finalise point, emit ``point_set``, return to fit view

    Any press on the image records/updates the point for the currently selected
    control point (managed by the parent dialog).  Right-click has no effect.

    After calibration, call ``set_calib_status`` to show a per-camera badge.
    """

    point_set = Signal(float, float)        # original image coords on mouse release
    cam_pos_set = Signal(str, float, float) # subject_label, image_x, image_y on cam-marker drag
    hovered = Signal(bool)                  # True = mouse entered, False = left
    sift_feature_hovered = Signal(int)      # index in _sift_pts nearest mouse, -1 = none

    def __init__(self, cam_label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cam_label = cam_label
        self._img_bgr: np.ndarray | None = None
        self._markers: list[tuple[float, float, QColor, str, bool]] = []  # x,y,color,label,selected
        # Image-space position of the currently-selected CP in this camera (if any).
        # Used to initialise _drag_img on press so releasing immediately keeps old position.
        self._selected_marker_pos: tuple[float, float] | None = None

        # Fit-mode display rect (set during paintEvent, used for coord mapping)
        self._fit_rect = QRect()
        self._fit_scale: float = 1.0

        # Full-res image cache (kept alive so QImage data pointer stays valid)
        self._full_rgb: np.ndarray | None = None
        self._full_qimage: QImage | None = None

        # Fit-scale thumbnail cache
        self._thumb_size: tuple[int, int] | None = None
        self._thumb_data: np.ndarray | None = None
        self._thumb_qimage: QImage | None = None

        # Zoom-on-drag state
        self._zoom_active: bool = False
        self._zoom_scale: float = 1.0
        self._zoom_ox: float = 0.0   # image-space origin of display_rect top-left
        self._zoom_oy: float = 0.0
        self._drag_img: tuple[float, float] | None = None  # current drag position

        # Calibration status badge
        self._status_text: str | None = None
        self._status_error: bool = False

        # SIFT feature overlay (set by parent dialog on hover)
        self._sift_pts: np.ndarray | None = None  # Nx2 undistorted image coords
        self._near_sift_idx: int = -1             # index of nearest SIFT pt to cursor

        # Per-feature highlight (set by parent on feature hover)
        self._sift_hi_obs: np.ndarray | None = None   # (1, 2) observed position
        self._sift_hi_proj: np.ndarray | None = None  # (1, 2) projected position

        # Reprojection markers for control points (open circle+cross, same color as CP)
        self._proj_markers: list[tuple[float, float, QColor, bool]] = []

        # Camera-position markers: projected world position of other cameras (auto, gold)
        self._cam_pos_markers: list[tuple[float, float, str]] = []  # x, y, label
        # User-placed camera-position markers (cyan) — persists across solves
        self._user_cam_pos_markers: dict[str, tuple[float, float]] = {}  # label → (x, y)
        # Which subject label's cam-pos marker is the currently-selected
        # Data table row (2026-08-15 follow-up) -- draws an extra
        # highlight ring, same idea as _markers' own selected=True.
        self._selected_cam_pos_subject: str | None = None
        # Label of camera currently being dragged (None = normal CP drag)
        self._dragging_cam: str | None = None

        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)  # needed for smooth drag

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, img_bgr: np.ndarray) -> None:
        self._img_bgr = img_bgr
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self._full_rgb = np.ascontiguousarray(rgb)
        h, w = img_bgr.shape[:2]
        self._full_qimage = QImage(
            self._full_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888
        )
        self._thumb_size = None  # invalidate thumbnail cache
        self.update()

    def add_marker(self, x: float, y: float, color: QColor, label: str = "",
                   selected: bool = False) -> None:
        self._markers.append((x, y, color, label, selected))
        self.update()

    def set_selected_marker(self, pos: tuple[float, float] | None) -> None:
        """Set existing image-space position of the selected CP for this camera."""
        self._selected_marker_pos = pos

    def set_selected_cam_pos_subject(self, label: str | None) -> None:
        """Which of this widget's user-placed cam-pos markers (if any) is
        the currently-selected "Cam pos obs" Data table row -- draws an
        extra highlight ring around just that one (2026-08-15 follow-up).
        """
        self._selected_cam_pos_subject = label
        self.update()

    def add_proj_marker(self, x: float, y: float, color: QColor, selected: bool = False) -> None:
        """Add a reprojection marker (open circle + crosshair) at image position (x, y)."""
        self._proj_markers.append((x, y, color, selected))
        self.update()

    def add_cam_pos_marker(self, x: float, y: float, label: str) -> None:
        self._cam_pos_markers.append((x, y, label))
        self.update()

    def set_user_cam_pos_marker(self, label: str, x: float, y: float) -> None:
        """Record a user-placed camera-position marker (cyan).  Persists across solves."""
        self._user_cam_pos_markers[label] = (x, y)
        self.update()

    def remove_user_cam_pos_marker(self, label: str) -> None:
        """Remove one user-placed camera-position marker by its subject
        label, leaving any others this widget still has (e.g. an observer
        that marked several subject cameras) untouched -- see
        _on_remove_cam_pos_obs (2026-08-14 follow-up)."""
        self._user_cam_pos_markers.pop(label, None)
        self.update()

    def clear_user_cam_pos_markers(self) -> None:
        self._user_cam_pos_markers.clear()
        self.update()

    def clear_markers(self) -> None:
        self._markers.clear()
        self._proj_markers.clear()
        self._cam_pos_markers.clear()
        self._selected_marker_pos = None
        self.update()

    def set_calib_status(self, text: str | None, error: bool = False) -> None:
        self._status_text = text
        self._status_error = error
        self.update()

    def set_sift_overlay(self, pts: np.ndarray | None) -> None:
        """Set SIFT match points to overlay (Nx2 undistorted image coords, or None)."""
        self._sift_pts = pts
        self._near_sift_idx = -1
        self._sift_hi_obs = None
        self._sift_hi_proj = None
        self.update()

    def set_sift_highlight(
        self, obs: np.ndarray | None, proj: np.ndarray | None
    ) -> None:
        """Highlight one SIFT feature: observed position (orange) and/or projected (magenta)."""
        self._sift_hi_obs = obs
        self._sift_hi_proj = proj
        self.update()

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    def _widget_to_img(self, wx: float, wy: float) -> tuple[float, float]:
        if self._zoom_active:
            return (
                self._zoom_ox + wx / self._zoom_scale,
                self._zoom_oy + wy / self._zoom_scale,
            )
        r = self._fit_rect
        if r.width() <= 0 or self._img_bgr is None:
            return 0.0, 0.0
        h, w = self._img_bgr.shape[:2]
        return (wx - r.x()) * w / r.width(), (wy - r.y()) * h / r.height()

    def _img_to_widget(self, ix: float, iy: float) -> tuple[float, float]:
        if self._zoom_active:
            return (
                (ix - self._zoom_ox) * self._zoom_scale,
                (iy - self._zoom_oy) * self._zoom_scale,
            )
        r = self._fit_rect
        if r.width() <= 0 or self._img_bgr is None:
            return 0.0, 0.0
        h, w = self._img_bgr.shape[:2]
        return r.x() + ix / w * r.width(), r.y() + iy / h * r.height()

    # ------------------------------------------------------------------
    # Paint
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ww, wh = self.width(), self.height()
        label_h = 22
        avail_h = wh - label_h

        if self._img_bgr is None:
            painter.setPen(QColor(150, 150, 150))
            painter.drawText(
                QRect(0, 0, ww, avail_h),
                Qt.AlignmentFlag.AlignCenter,
                self._cam_label + "\n(no image)",
            )
        elif self._zoom_active:
            self._paint_zoomed(painter, ww, avail_h)
        else:
            self._paint_fit(painter, ww, avail_h)

        # Camera label bar
        painter.fillRect(0, wh - label_h, ww, label_h, QColor(0, 0, 0, 200))
        painter.setPen(QColor(240, 240, 240))
        painter.drawText(
            QRect(0, wh - label_h, ww, label_h),
            Qt.AlignmentFlag.AlignCenter,
            self._cam_label,
        )

        # Calibration status badge (top-right)
        if self._status_text:
            badge_w, badge_h = 110, 20
            bx = ww - badge_w
            color = QColor(180, 40, 40) if self._status_error else QColor(40, 160, 60)
            painter.fillRect(bx, 0, badge_w, badge_h, color)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(
                QRect(bx, 0, badge_w, badge_h),
                Qt.AlignmentFlag.AlignCenter,
                self._status_text,
            )
            if self._status_error:
                painter.setPen(QPen(QColor(200, 40, 40), 3))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(2, 2, ww - 4, wh - 4)

    def _paint_fit(self, painter: QPainter, ww: int, avail_h: int) -> None:
        """Draw image scaled to fit, update _fit_rect and thumbnail cache."""
        h, w = self._img_bgr.shape[:2]
        scale = min(ww / w, avail_h / h)
        self._fit_scale = scale
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        x0 = (ww - dw) // 2
        y0 = (avail_h - dh) // 2
        self._fit_rect = QRect(x0, y0, dw, dh)

        if (dw, dh) != self._thumb_size:
            self._thumb_data = np.ascontiguousarray(
                cv2.resize(self._full_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
            )
            self._thumb_qimage = QImage(
                self._thumb_data.data, dw, dh, dw * 3, QImage.Format.Format_RGB888
            )
            self._thumb_size = (dw, dh)

        painter.drawImage(x0, y0, self._thumb_qimage)
        self._draw_markers(painter)

    def _paint_zoomed(self, painter: QPainter, ww: int, avail_h: int) -> None:
        """Draw image at zoom scale, showing the region around the drag point."""
        h_img, w_img = self._img_bgr.shape[:2]
        scale = self._zoom_scale

        # Visible region in image coordinates
        src_x0 = max(0.0, self._zoom_ox)
        src_y0 = max(0.0, self._zoom_oy)
        src_x1 = min(float(w_img), self._zoom_ox + ww / scale)
        src_y1 = min(float(h_img), self._zoom_oy + avail_h / scale)
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return

        src_rect = QRect(
            int(src_x0), int(src_y0),
            int(src_x1 - src_x0), int(src_y1 - src_y0),
        )
        dst_x = int((src_x0 - self._zoom_ox) * scale)
        dst_y = int((src_y0 - self._zoom_oy) * scale)
        dst_rect = QRect(
            dst_x, dst_y,
            int((src_x1 - src_x0) * scale),
            int((src_y1 - src_y0) * scale),
        )
        painter.drawImage(dst_rect, self._full_qimage, src_rect)

        # Permanent markers
        self._draw_markers(painter)

        # Drag crosshair
        if self._drag_img is not None:
            ix, iy = self._drag_img
            wx, wy = self._img_to_widget(ix, iy)
            arm = 16
            painter.setPen(QPen(QColor(255, 255, 0), 2))
            painter.drawLine(int(wx) - arm, int(wy), int(wx) + arm, int(wy))
            painter.drawLine(int(wx), int(wy) - arm, int(wx), int(wy) + arm)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 0), 2))
            painter.drawEllipse(int(wx) - 9, int(wy) - 9, 18, 18)

        # Zoom indicator
        painter.fillRect(0, 0, 52, 18, QColor(0, 0, 0, 160))
        painter.setPen(QColor(255, 220, 0))
        pct = int(round(scale * 100))
        painter.drawText(2, 13, f"{pct}%")

    def _draw_markers(self, painter: QPainter) -> None:
        # SIFT match overlay (small cyan diamonds)
        if self._sift_pts is not None and len(self._sift_pts) > 0:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            r = 5
            for i, (ix, iy) in enumerate(self._sift_pts):
                wx, wy = self._img_to_widget(float(ix), float(iy))
                # Hovered feature drawn larger in a brighter colour
                if i == self._near_sift_idx:
                    painter.setPen(QPen(QColor(0, 255, 255), 2))
                    r2 = 7
                else:
                    painter.setPen(QPen(QColor(0, 200, 200), 1.5))
                    r2 = r
                diamond = [
                    (int(wx), int(wy) - r2),
                    (int(wx) + r2, int(wy)),
                    (int(wx), int(wy) + r2),
                    (int(wx) - r2, int(wy)),
                ]
                for j in range(4):
                    painter.drawLine(diamond[j][0], diamond[j][1],
                                     diamond[(j + 1) % 4][0], diamond[(j + 1) % 4][1])

        # Per-feature highlight: observed (orange crosshair) and projected (magenta X)
        # with a dashed line connecting them
        wx_o = wy_o = wx_p = wy_p = None
        if self._sift_hi_obs is not None and len(self._sift_hi_obs) > 0:
            ox, oy = float(self._sift_hi_obs[0, 0]), float(self._sift_hi_obs[0, 1])
            wx_o, wy_o = self._img_to_widget(ox, oy)
            ro = 9
            painter.setPen(QPen(QColor(255, 160, 0), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(int(wx_o) - ro, int(wy_o) - ro, ro * 2, ro * 2)
            painter.drawLine(int(wx_o) - ro, int(wy_o), int(wx_o) + ro, int(wy_o))
            painter.drawLine(int(wx_o), int(wy_o) - ro, int(wx_o), int(wy_o) + ro)

        if self._sift_hi_proj is not None and len(self._sift_hi_proj) > 0:
            px_, py_ = float(self._sift_hi_proj[0, 0]), float(self._sift_hi_proj[0, 1])
            wx_p, wy_p = self._img_to_widget(px_, py_)
            rp = 7
            painter.setPen(QPen(QColor(255, 60, 220), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(int(wx_p) - rp, int(wy_p) - rp, int(wx_p) + rp, int(wy_p) + rp)
            painter.drawLine(int(wx_p) - rp, int(wy_p) + rp, int(wx_p) + rp, int(wy_p) - rp)

        if wx_o is not None and wx_p is not None:
            painter.setPen(QPen(QColor(255, 120, 120), 1, Qt.PenStyle.DashLine))
            painter.drawLine(int(wx_o), int(wy_o), int(wx_p), int(wy_p))

        # Reprojection markers (open circle + inner crosshair, same CP colour)
        for mx, my, color, sel in self._proj_markers:
            wx, wy = self._img_to_widget(mx, my)
            r = 10 if sel else 8
            arm = 6 if sel else 5
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if sel:
                painter.setPen(QPen(QColor(255, 255, 255), 3.0))
                painter.drawEllipse(int(wx) - r, int(wy) - r, r * 2, r * 2)
            painter.setPen(QPen(color, 2.0 if sel else 1.5))
            painter.drawEllipse(int(wx) - r, int(wy) - r, r * 2, r * 2)
            painter.drawLine(int(wx) - arm, int(wy), int(wx) + arm, int(wy))
            painter.drawLine(int(wx), int(wy) - arm, int(wx), int(wy) + arm)

        # Camera-position markers: small camera-body icon + label
        cam_bg = QColor(0, 0, 0, 160)
        painter.setFont(painter.font())

        def _draw_cam_icon(wx, wy, color, clabel):
            r = 6
            painter.setBrush(color)
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            painter.drawRect(int(wx) - r, int(wy) - r + 2, r * 2, r * 2 - 2)
            painter.drawRect(int(wx) - r // 2, int(wy) - r, r, 3)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(clabel)
            lx, ly = int(wx) + r + 3, int(wy) + 4
            painter.setBrush(cam_bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(lx - 1, ly - fm.ascent(), tw + 2, fm.height())
            painter.setPen(color)
            painter.drawText(lx, ly, clabel)

        # Auto-computed (gold) — drawn first (below user markers)
        for mx, my, clabel in self._cam_pos_markers:
            wx, wy = self._img_to_widget(mx, my)
            _draw_cam_icon(wx, wy, QColor(255, 210, 0), clabel)

        # User-placed (cyan) — drawn on top with a white ring to distinguish.
        # A second, bigger/thicker ring plus a lighter icon color marks
        # whichever one is the selected "Cam pos obs" Data table row
        # (2026-08-15 follow-up), same treatment as _markers' selected=True.
        for clabel, (mx, my) in self._user_cam_pos_markers.items():
            wx, wy = self._img_to_widget(mx, my)
            is_sel = clabel == self._selected_cam_pos_subject
            if is_sel:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(255, 255, 255), 2.5))
                painter.drawEllipse(int(wx) - 13, int(wy) - 13, 26, 26)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255), 1.5))
            painter.drawEllipse(int(wx) - 10, int(wy) - 10, 20, 20)
            icon_color = _lighten_color(QColor(0, 220, 220)) if is_sel else QColor(0, 220, 220)
            _draw_cam_icon(wx, wy, icon_color, clabel)

        # Control point / detected marker overlays (solid colored circles)
        # — drawn on top. selected=True (2026-08-15 follow-up: extended
        # from CP-only to whichever row is selected in the Data table,
        # any type) gets a lighter fill color, a bigger radius, a
        # thicker white ring and border -- so the corresponding point(s)
        # stand out in the camera views, not just in the table.
        for mx, my, color, mlabel, is_sel in self._markers:
            wx, wy = self._img_to_widget(mx, my)
            if is_sel:
                # White outer ring to make the selected marker(s) visually distinct
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(255, 255, 255), 2.5))
                painter.drawEllipse(int(wx) - 12, int(wy) - 12, 24, 24)
            r = 9 if is_sel else 7
            painter.setBrush(_lighten_color(color) if is_sel else color)
            painter.setPen(QPen(QColor(255, 255, 255), 2.5 if is_sel else 1.5))
            painter.drawEllipse(int(wx) - r, int(wy) - r, r * 2, r * 2)
            if mlabel:
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(int(wx) + r + 3, int(wy) + 5, mlabel)

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._img_bgr is None:
            return
        pos = event.position()
        wx, wy = pos.x(), pos.y()

        # Convert click from fit view to image coords
        ix, iy = self._widget_to_img(wx, wy)
        h_img, w_img = self._img_bgr.shape[:2]
        if not (0 <= ix < w_img and 0 <= iy < h_img):
            return

        # Check if press is within HIT_RADIUS (widget pixels) of any camera marker.
        # User-placed markers take priority over auto-computed ones.
        _HIT_RADIUS_W = 18.0  # widget pixels
        self._dragging_cam = None
        cam_drag_start: tuple[float, float] | None = None
        all_cam_markers: list[tuple[float, float, str]] = [
            (mx, my, lbl)
            for lbl, (mx, my) in self._user_cam_pos_markers.items()
        ] + self._cam_pos_markers
        for mx, my, clabel in all_cam_markers:
            mwx, mwy = self._img_to_widget(mx, my)
            if ((mwx - wx) ** 2 + (mwy - wy) ** 2) ** 0.5 <= _HIT_RADIUS_W:
                self._dragging_cam = clabel
                cam_drag_start = (mx, my)
                break

        # Enter zoom mode: compute scale and pan so clicked point stays fixed
        ww, wh = self.width(), self.height()
        avail_h = wh - 22
        fit_scale = min(ww / w_img, avail_h / h_img)
        # Zoom to 1:1 for large images, 2× for smaller images
        self._zoom_scale = max(1.0, fit_scale * 2.0)
        # Pan: set origin so img coord (ix, iy) maps to widget coord (wx, wy)
        self._zoom_ox = ix - wx / self._zoom_scale
        self._zoom_oy = iy - wy / self._zoom_scale
        self._clamp_zoom_origin()

        self._zoom_active = True
        if self._dragging_cam is not None:
            # Camera-marker drag: start from the marker's current position so a
            # release without movement leaves it in the original spot.
            self._drag_img = cam_drag_start
        else:
            # Normal CP drag: start from existing observation or click position.
            self._drag_img = self._selected_marker_pos if self._selected_marker_pos is not None else (ix, iy)
        self.setCursor(Qt.CursorShape.BlankCursor)
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        # SIFT feature proximity detection (fit-view only, not during zoom/drag)
        if not self._zoom_active and self._sift_pts is not None and len(self._sift_pts) > 0:
            wx, wy = pos.x(), pos.y()
            threshold = 15.0
            nearest = -1
            best = threshold
            for i, (ix_, iy_) in enumerate(self._sift_pts):
                sx, sy = self._img_to_widget(float(ix_), float(iy_))
                d = ((sx - wx) ** 2 + (sy - wy) ** 2) ** 0.5
                if d < best:
                    best = d
                    nearest = i
            if nearest != self._near_sift_idx:
                self._near_sift_idx = nearest
                self.sift_feature_hovered.emit(nearest)
                self.update()

        if not self._zoom_active or self._img_bgr is None:
            return
        ix, iy = self._widget_to_img(pos.x(), pos.y())
        h_img, w_img = self._img_bgr.shape[:2]
        ix = max(0.0, min(float(w_img - 1), ix))
        iy = max(0.0, min(float(h_img - 1), iy))

        # Pan when point approaches widget edge (keep crosshair within 20% of edges)
        ww, wh = self.width(), self.height()
        avail_h = wh - 22
        margin = 0.2
        wx_cur = (ix - self._zoom_ox) * self._zoom_scale
        wy_cur = (iy - self._zoom_oy) * self._zoom_scale
        if wx_cur < ww * margin:
            self._zoom_ox = ix - ww * margin / self._zoom_scale
        elif wx_cur > ww * (1 - margin):
            self._zoom_ox = ix - ww * (1 - margin) / self._zoom_scale
        if wy_cur < avail_h * margin:
            self._zoom_oy = iy - avail_h * margin / self._zoom_scale
        elif wy_cur > avail_h * (1 - margin):
            self._zoom_oy = iy - avail_h * (1 - margin) / self._zoom_scale
        self._clamp_zoom_origin()

        self._drag_img = (ix, iy)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._zoom_active:
            return
        final = self._drag_img
        dragging_cam = self._dragging_cam
        self._zoom_active = False
        self._drag_img = None
        self._dragging_cam = None
        self.unsetCursor()
        self.update()
        if final is not None:
            if dragging_cam is not None:
                self.cam_pos_set.emit(dragging_cam, float(final[0]), float(final[1]))
            else:
                self.point_set.emit(float(final[0]), float(final[1]))

    def enterEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(True)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(False)
        if self._near_sift_idx != -1:
            self._near_sift_idx = -1
            self.sift_feature_hovered.emit(-1)

    def _clamp_zoom_origin(self) -> None:
        """Keep zoom pan within image bounds."""
        if self._img_bgr is None:
            return
        h_img, w_img = self._img_bgr.shape[:2]
        ww, wh = self.width(), self.height()
        avail_h = wh - 22
        max_ox = w_img - ww / self._zoom_scale
        max_oy = h_img - avail_h / self._zoom_scale
        self._zoom_ox = max(0.0, min(max_ox, self._zoom_ox))
        self._zoom_oy = max(0.0, min(max_oy, self._zoom_oy))


# ---------------------------------------------------------------------------
# Background solve thread
# ---------------------------------------------------------------------------


class _SolveThread(QThread):
    finished = Signal(object)      # CalibResult
    error_occurred = Signal(str)
    progress = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        states: list[CamCalibState],
        control_points: list[ControlPoint],
        cam_pos_obs: list[CamPosObs] | None = None,
        marker_groups: list[MarkerGroup] | None = None,
        refine_intrinsics: set[str] | None = None,
        locked_cameras: set[str] | None = None,
        cp_only: bool = False,
        pnp_ransac_px: float = 8.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._states = states
        self._control_points = control_points
        self._cam_pos_obs = cam_pos_obs or []
        self._marker_groups = marker_groups or []
        self._refine_intrinsics = refine_intrinsics or set()
        self._locked_cameras = locked_cameras or set()
        self._cp_only = cp_only
        self._pnp_ransac_px = pnp_ransac_px
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            result = run_calibration(
                self._states, self._control_points,
                cam_pos_obs=self._cam_pos_obs or None,
                marker_groups=self._marker_groups or None,
                refine_intrinsics=self._refine_intrinsics or None,
                locked_cameras=self._locked_cameras or None,
                progress_cb=lambda msg: self.progress.emit(msg),
                cancel_event=self._cancel_event,
                cp_only=self._cp_only,
                pnp_ransac_px=self._pnp_ransac_px,
            )
        except _Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001
            import traceback
            _log.error("Calibration failed: %s\n%s", exc, traceback.format_exc())
            if not self._cancel_event.is_set():
                self.error_occurred.emit(str(exc))
            else:
                self.cancelled.emit()
            return
        if not self._cancel_event.is_set():
            self.finished.emit(result)
        else:
            self.cancelled.emit()



# ---------------------------------------------------------------------------
# Scene marker group picker -- "Load Markers…" needs to know *which*
# named group (e.g. a room) to load once more than one exists for the
# session, rather than loading every stored marker from every room
# indiscriminately. See status.md's 2026-08-12 "how do I select which
# scene markers" entry.
# ---------------------------------------------------------------------------


class _SceneMarkerGroupPickerDialog(QDialog):
    """Picker listing named scene-marker groups for a session. Always-
    named as of UX Phase 5 (see docs/roadmap/features/
    extrinsics-improvements/extrinsics-ux-redesign.md) -- there is no
    ungrouped save target to fall back to anymore, so every row here is a
    real name a user gave a "Save Markers…" configuration."""

    def __init__(self, groups: list[sqlite3.Row], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pick Scene Marker Group")
        self.setMinimumSize(480, 280)
        self._selected_group_name: str | None = None

        rows: list[tuple[str, str, str]] = [
            (g["group_name"], str(g["n_markers"]), (g["last_updated"] or "")[:19]) for g in groups
        ]
        self._row_names = [r[0] for r in rows]

        self._table = QTableWidget(len(rows), 3)
        self._table.setHorizontalHeaderLabels(["Name", "Markers", "Last updated"])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, (name, n_markers, updated) in enumerate(rows):
            self._table.setItem(i, 0, QTableWidgetItem(name))
            self._table.setItem(i, 1, QTableWidgetItem(n_markers))
            self._table.setItem(i, 2, QTableWidgetItem(updated))
        self._table.doubleClicked.connect(self.accept)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._table)
        layout.addWidget(buttons)

    def accept(self) -> None:
        row_idx = self._table.currentRow()
        if row_idx < 0:
            return
        self._selected_group_name = self._row_names[row_idx]
        super().accept()

    def selected_group_name(self) -> str | None:
        return self._selected_group_name


# ---------------------------------------------------------------------------
# Scene marker manager (view + delete scene_marker_bodies rows) -- for
# pruning stale entries, e.g. a portable rig's own anchor row once it has
# been physically removed from the scene, or a scattered tag whose position
# has moved (see status.md's 2026-08-12 "moved rig" entry). "From Scene
# Markers…" itself keeps loading everything unfiltered by default -- this
# is the escape hatch for when that default needs correcting, not a picker
# shown on every load.
# ---------------------------------------------------------------------------


class _SceneMarkerManagerDialog(QDialog):
    """Table of every ``scene_marker_bodies`` row for a session, with a
    Delete button for pruning stale ones. Mirrors the registry pickers'
    table-widget shape above, but is read/write (delete) rather than a
    single-selection picker -- there is no "OK" result to return, changes
    take effect immediately in the DB, same as ``manage_marker_body``'s
    CLI equivalent (`extrinsics scene-marker delete`).
    """

    def __init__(self, conn: sqlite3.Connection, session_id: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage Markers")
        self.setMinimumSize(640, 360)
        self._conn = conn
        self._session_id = session_id

        self._table = QTableWidget(0, 9)
        self._table.setHorizontalHeaderLabels(
            ["Label", "Group", "Source", "Dictionary", "Marker ID", "Size (m)",
             "Primary anchor", "Updated", "Rig match?"]
        )
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 9):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        delete_btn = QPushButton("Delete Selected")
        delete_btn.clicked.connect(self._on_delete_selected)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row = QHBoxLayout()
        btn_row.addWidget(delete_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._table)
        layout.addLayout(btn_row)

        self._refresh()

    def _refresh(self) -> None:
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            rows = list_scene_marker_bodies(self._conn, self._session_id)
            body_rows = list_marker_bodies(self._conn)
        finally:
            self._conn.row_factory = old_factory

        # (dictionary, marker_id) -> owning rig's name, decoded from every
        # marker_body_definitions row this session knows about -- lets a
        # "tag:<id>" row that's actually a rig's own marker (leaked in
        # before the "Detect ArUco" exclusion fix, or from before that fix
        # existed) be spotted even though nothing marks it as such in the
        # row itself. Best-effort: an unparseable YAML is skipped, not
        # fatal to the rest of the table.
        rig_marker_owners: dict[tuple[str, str], str] = {}
        for body in body_rows:
            try:
                config = load_marker_body_yaml(body["yaml_content"])
            except Exception:  # noqa: BLE001
                continue
            for mid in config.marker_corners:
                dict_name = config.marker_dictionaries.get(mid, "DICT_4X4_50")
                rig_marker_owners[(dict_name, mid)] = body["name"] or config.rig_id

        self._rows = rows
        self._table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            source = "rig anchor" if r["marker_body_definition_id"] else (r["marker_type"] or "")
            rig_match = ""
            if not r["marker_body_definition_id"] and r["dictionary"] and r["marker_id"]:
                rig_match = rig_marker_owners.get((r["dictionary"], r["marker_id"]), "")
            self._table.setItem(i, 0, QTableWidgetItem(r["label"]))
            self._table.setItem(i, 1, QTableWidgetItem(r["group_name"] or "(ungrouped)"))
            self._table.setItem(i, 2, QTableWidgetItem(source))
            self._table.setItem(i, 3, QTableWidgetItem(r["dictionary"] or ""))
            self._table.setItem(i, 4, QTableWidgetItem(r["marker_id"] or ""))
            size = r["marker_size"]
            self._table.setItem(i, 5, QTableWidgetItem(f"{size:.4f}" if size is not None else ""))
            self._table.setItem(i, 6, QTableWidgetItem("yes" if r["is_primary_anchor"] else ""))
            self._table.setItem(i, 7, QTableWidgetItem((r["updated_at"] or "")[:19]))
            match_item = QTableWidgetItem(f"possibly \"{rig_match}\"" if rig_match else "")
            self._table.setItem(i, 8, match_item)
            if rig_match:
                match_item.setToolTip(
                    "This marker's (dictionary, id) matches a marker belonging to rig "
                    f"\"{rig_match}\" -- likely leaked in via \"Detect ArUco\" before it "
                    "was excluded, and will go stale whenever that rig moves. Consider "
                    "deleting it."
                )
                for col in range(9):
                    item = self._table.item(i, col)
                    item.setBackground(QColor(255, 232, 191))

    def _on_delete_selected(self) -> None:
        row_idxs = sorted({idx.row() for idx in self._table.selectedIndexes()}, reverse=True)
        if not row_idxs:
            return
        # (label, group_name) pairs, not labels alone -- two different
        # groups may share a label since this feature's group_name
        # addition (2026-08-12), and deleting must target only the
        # selected row's own group.
        targets = [(self._rows[i]["label"], self._rows[i]["group_name"]) for i in row_idxs]
        reply = QMessageBox.question(
            self, "Delete Scene Marker(s)",
            f"Permanently delete {len(targets)} scene marker(s)?\n\n"
            + "\n".join(f"{label} ({group or '(ungrouped)'})" for label, group in targets),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        for label, group in targets:
            delete_scene_marker_body(self._conn, self._session_id, label, group_name=group)
        self._refresh()


# ---------------------------------------------------------------------------
# Rig registry manager (view + delete marker_body_definitions rows, plus
# import a new one) -- the "Calibration rig setup" section's counterpart
# to "Manage markers…"/_SceneMarkerManagerDialog above (2026-08-15
# follow-up, Harri: "we have calibration rigs and named saved scene
# marker sets, so I think adding 'Manage...' buttons to those sections
# would be the logical UI"). Distinct table from _SceneMarkerManagerDialog's
# -- this one is the YAML-imported rig *registry* (marker_body_definitions,
# what "Calib rig…"'s Physical Rig tab lists), not a session's saved
# marker positions (scene_marker_bodies, including a file-sourced rig's
# own saved anchor-pose row).
# ---------------------------------------------------------------------------


class _RigRegistryManagerDialog(QDialog):
    """Table of every ``marker_body_definitions`` row (rigs imported via
    `posetrak marker-body import`, a prior "Calib rig…" load, or "From
    file…" here), with Delete + an import shortcut that doesn't require
    running a full detect/anchor cycle to add a rig to the registry."""

    def __init__(self, conn: sqlite3.Connection, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Manage Calibration Rigs")
        self.setMinimumSize(560, 320)
        self._conn = conn

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Name", "Source", "Created"])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        from_file_btn = QPushButton("From file…")
        from_file_btn.setToolTip(
            "Import a marker body YAML file into this session's rig "
            "registry, without detecting/anchoring it -- use \"Calib "
            "rig…\" for that."
        )
        from_file_btn.clicked.connect(self._on_from_file)
        delete_btn = QPushButton("Delete Selected")
        delete_btn.clicked.connect(self._on_delete_selected)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_row = QHBoxLayout()
        btn_row.addWidget(from_file_btn)
        btn_row.addWidget(delete_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._table)
        layout.addLayout(btn_row)

        self._refresh()

    def _refresh(self) -> None:
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            self._rows = list_marker_bodies(self._conn)
        finally:
            self._conn.row_factory = old_factory
        self._table.setRowCount(len(self._rows))
        for i, r in enumerate(self._rows):
            self._table.setItem(i, 0, QTableWidgetItem(r["name"] or ""))
            self._table.setItem(i, 1, QTableWidgetItem(r["source"] or ""))
            self._table.setItem(i, 2, QTableWidgetItem((r["created_at"] or "")[:10]))

    def _on_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Rig Config", "", "Marker body YAML (*.yaml *.yml);;All files (*)"
        )
        if not path:
            return
        try:
            config = load_marker_body_yaml_file(path)
            import_marker_body(self._conn, Path(path), name=config.rig_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Import Rig Config", f"Could not import rig config: {exc}")
            return
        self._refresh()

    def _on_delete_selected(self) -> None:
        row_idxs = sorted({idx.row() for idx in self._table.selectedIndexes()}, reverse=True)
        if not row_idxs:
            return
        targets = [self._rows[i] for i in row_idxs]
        reply = QMessageBox.question(
            self, "Delete Rig(s)",
            f"Permanently delete {len(targets)} rig(s) from the registry?\n\n"
            + "\n".join(r["name"] for r in targets)
            + "\n\nA past calibration or saved marker config that referenced one keeps "
            "working -- it just won't resolve back to a rig name/config anymore.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        for r in targets:
            delete_marker_body(self._conn, r["id"])
        self._refresh()


# ---------------------------------------------------------------------------
# Save Markers dialog -- explicit, always-named save action (UX Phase 5,
# see docs/roadmap/features/extrinsics-improvements/
# extrinsics-ux-redesign.md), replacing the old implicit
# save-on-Accept-if-a-name-happened-to-be-typed-in flow.
# ---------------------------------------------------------------------------


class _SaveMarkersDialog(QDialog):
    """Checklist of this session's currently anchored/solved items (a
    file-sourced rig's own anchor, sized ArUco/ChArUco marker poses),
    default all-checked, plus a required configuration name. Manually-
    anchored control points are out of scope until UX Phase 8/D2 lands
    (no reference-image mechanism yet to make them useful on reload --
    see the design doc's D2 section)."""

    def __init__(self, items: list[tuple[str, str]], parent=None) -> None:
        """*items*: (label, note) pairs, e.g. ("rig:aikido-calib-box",
        "primary anchor") or ("tag:12", "only 1 camera — check pose")."""
        super().__init__(parent)
        self.setWindowTitle("Save Markers")
        self.setMinimumSize(420, 320)
        self._checks: dict[str, QCheckBox] = {}

        list_layout = QVBoxLayout()
        for label, note in items:
            text = f"{label}   ({note})" if note else label
            cb = QCheckBox(text)
            cb.setChecked(True)
            self._checks[label] = cb
            list_layout.addWidget(cb)
        list_layout.addStretch()
        list_widget = QWidget()
        list_widget.setLayout(list_layout)
        scroll = QScrollArea()
        scroll.setWidget(list_widget)
        scroll.setWidgetResizable(True)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Configuration name:"))
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("required, e.g. room7")
        name_row.addWidget(self._name_edit, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self._save_btn = buttons.addButton("Save", QDialogButtonBox.ButtonRole.AcceptRole)
        self._save_btn.setEnabled(False)
        self._name_edit.textChanged.connect(
            lambda text: self._save_btn.setEnabled(bool(text.strip()))
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(scroll, 1)
        layout.addLayout(name_row)
        layout.addWidget(buttons)

    def group_name(self) -> str:
        return self._name_edit.text().strip()

    def selected_labels(self) -> set[str]:
        return {label for label, cb in self._checks.items() if cb.isChecked()}


# ---------------------------------------------------------------------------
# Detect Markers dialog -- bulk ArUco detection across every camera at
# once (2026-08-14 follow-up, see docs/roadmap/features/
# extrinsics-improvements/extrinsics-ux-redesign.md), the button-bar
# counterpart to the per-camera "Detect ArUco" button. Owns the same
# dictionary/default-size/min-marker-% settings that used to live in a
# permanently-visible "ArUco Markers" sidebar section -- see
# ExtrinsicsAutoCalibDialog._init_aruco_detect_settings/
# _on_detect_markers_bulk.
# ---------------------------------------------------------------------------


class _DetectMarkersDialog(QDialog):
    """Marker type (dictionary) + optional default size + min-marker-%,
    confirmed once, then applied to a bulk detect-across-every-camera
    pass. Pre-filled from whatever the dialog's caller currently has set
    (so repeated opens remember the last choice); the caller writes the
    accepted values back onto its own state after ``exec()``."""

    def __init__(
        self, dictionary: str, default_size: float, min_marker_pct: float, parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detect Markers")
        self.setMinimumWidth(360)

        dict_row = QHBoxLayout()
        dict_row.addWidget(QLabel("Dictionary:"))
        self._dict_combo = QComboBox()
        self._dict_combo.addItems(_ARUCO_DICTIONARY_CHOICES)
        self._dict_combo.setCurrentText(dictionary)
        dict_row.addWidget(self._dict_combo, 1)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Default size:"))
        self._size_spin = QDoubleSpinBox()
        self._size_spin.setRange(0.0, 5.0)
        self._size_spin.setDecimals(4)
        self._size_spin.setSingleStep(0.005)
        self._size_spin.setSuffix(" m")
        self._size_spin.setValue(default_size)
        self._size_spin.setToolTip(
            "0 = unknown size: marker corners still contribute as free "
            "control points, but no rigid pose is solved for it, so it "
            "won't be saved as a reusable scene marker either."
        )
        size_row.addWidget(self._size_spin, 1)

        min_size_row = QHBoxLayout()
        min_size_row.addWidget(QLabel("Min marker size:"))
        self._min_pct_spin = QDoubleSpinBox()
        self._min_pct_spin.setRange(0.1, 10.0)
        self._min_pct_spin.setDecimals(2)
        self._min_pct_spin.setSingleStep(0.1)
        self._min_pct_spin.setSuffix(" %")
        self._min_pct_spin.setValue(min_marker_pct)
        self._min_pct_spin.setToolTip(
            "Smallest marker cv2.aruco will accept, as a percentage of "
            "the frame's larger dimension. OpenCV's own default is 3%, "
            "which misses markers photographed from across a room in a "
            "full 4K/similar frame -- lower this if nothing is found "
            "despite a marker clearly being visible. Going too low is "
            "not always better -- past a point it starts accepting "
            "false-positive/misdecoded quads."
        )
        min_size_row.addWidget(self._min_pct_spin, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(dict_row)
        layout.addLayout(size_row)
        layout.addLayout(min_size_row)
        layout.addWidget(buttons)

    def dictionary(self) -> str:
        return self._dict_combo.currentText()

    def default_size(self) -> float:
        return self._size_spin.value()

    def min_marker_pct(self) -> float:
        return self._min_pct_spin.value()


# ---------------------------------------------------------------------------
# Calibration Rig dialog -- anchor from a physical rig (file/registry) or
# a ChArUco board, tabbed (2026-08-14 follow-up, Harri: "charuco board is
# closer to a calibration rig so I'd add charuco boards as an option to
# the rig dialog... maybe it could be another tab in the dialog"). The
# button-bar counterpart to "Load Config…"/"From Registry…" (removed from
# the sidebar) and to per-camera "Detect ChArUco" + "Set origin & axes"
# (which stay, for redoing one camera or re-anchoring after scrubbing).
# ---------------------------------------------------------------------------


class _CalibRigDialog(QDialog):
    """Two tabs, one result kind each:

    - **Physical Rig**: a table of rigs already imported into this
      session's DB (the sidebar's old "From Registry…" picker,
      inlined) plus a "From file…" button. Picking a row and clicking OK yields
      ``RESULT_REGISTRY``; "From file…" opens a file picker immediately
      and, if a file is chosen, yields ``RESULT_FILE`` without needing a
      separate OK click.
    - **ChArUco Board**: the board settings that used to live in the
      sidebar's "ChArUco Board" section (dictionary/squares/lengths/
      face-up/legacy-pattern/min-marker-%), pre-filled from the caller's
      current headless state. OK yields ``RESULT_CHARUCO``.

    The caller (``_on_calib_rig_bulk``) dispatches on ``result_kind()``
    and does the actual loading/detecting/anchoring -- this dialog only
    collects a choice, same division of responsibility as
    ``_DetectMarkersDialog``.
    """

    RESULT_NONE = 0
    RESULT_FILE = 1
    RESULT_REGISTRY = 2
    RESULT_CHARUCO = 3

    def __init__(
        self,
        conn: sqlite3.Connection,
        charuco_settings: dict,
        parent=None,
        physical_min_marker_pct: float = 1.0,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Calibration Rig")
        self.setMinimumSize(560, 420)
        self._result_kind = self.RESULT_NONE
        self._file_path: str | None = None
        self._registry_id: str | None = None
        self._registry_yaml: str | None = None

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_physical_tab(conn, physical_min_marker_pct), "Physical Rig")
        self._tabs.addTab(self._build_charuco_tab(charuco_settings), "ChArUco Board")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_ok)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._tabs)
        layout.addWidget(buttons)

    def _build_physical_tab(self, conn: sqlite3.Connection, min_marker_pct: float) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        hint = QLabel(
            "Pick a rig already imported into this session's DB, or load "
            "one from a file. Either way it's immediately detected in "
            "every camera's current frame and anchored if found anywhere."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666; font-size: 10px;")

        old_factory = conn.row_factory
        conn.row_factory = sqlite3.Row
        try:
            self._registry_rows = list_marker_bodies(conn)
        finally:
            conn.row_factory = old_factory
        self._registry_table = QTableWidget(len(self._registry_rows), 3)
        self._registry_table.setHorizontalHeaderLabels(["Name", "Source", "Created"])
        hdr = self._registry_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._registry_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._registry_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._registry_table.verticalHeader().setVisible(False)
        self._registry_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, r in enumerate(self._registry_rows):
            self._registry_table.setItem(i, 0, QTableWidgetItem(r["name"] or ""))
            self._registry_table.setItem(i, 1, QTableWidgetItem(r["source"] or ""))
            self._registry_table.setItem(i, 2, QTableWidgetItem((r["created_at"] or "")[:10]))
        # Not self.accept directly -- must go through _on_ok so a
        # double-click also populates registry_id()/registry_yaml()/
        # result_kind(), same as clicking OK with a row selected.
        self._registry_table.doubleClicked.connect(self._on_ok)

        from_file_btn = QPushButton("From file…")
        from_file_btn.clicked.connect(self._on_from_file)

        min_size_row = QHBoxLayout()
        min_size_row.addWidget(QLabel("Min marker size:"))
        self._physical_min_pct_spin = QDoubleSpinBox()
        self._physical_min_pct_spin.setRange(0.1, 10.0)
        self._physical_min_pct_spin.setDecimals(2)
        self._physical_min_pct_spin.setSingleStep(0.1)
        self._physical_min_pct_spin.setSuffix(" %")
        self._physical_min_pct_spin.setValue(min_marker_pct)
        self._physical_min_pct_spin.setToolTip(
            "Smallest marker cv2.aruco will accept, as a percentage of "
            "the frame's larger dimension. Lower this if nothing is "
            "found despite the rig clearly being visible."
        )
        min_size_row.addWidget(self._physical_min_pct_spin, 1)

        layout.addWidget(hint)
        layout.addWidget(self._registry_table)
        layout.addWidget(from_file_btn)
        layout.addLayout(min_size_row)
        return tab

    def _build_charuco_tab(self, settings: dict) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        dict_row = QHBoxLayout()
        dict_row.addWidget(QLabel("Dictionary:"))
        self._charuco_dict_combo = QComboBox()
        self._charuco_dict_combo.addItems(_ARUCO_DICTIONARY_CHOICES)
        self._charuco_dict_combo.setCurrentText(settings["dictionary"])
        dict_row.addWidget(self._charuco_dict_combo, 1)

        squares_row = QHBoxLayout()
        squares_row.addWidget(QLabel("Squares X/Y:"))
        self._charuco_squares_x_spin = QSpinBox()
        self._charuco_squares_x_spin.setRange(2, 50)
        self._charuco_squares_x_spin.setValue(settings["squares_x"])
        self._charuco_squares_y_spin = QSpinBox()
        self._charuco_squares_y_spin.setRange(2, 50)
        self._charuco_squares_y_spin.setValue(settings["squares_y"])
        squares_row.addWidget(self._charuco_squares_x_spin)
        squares_row.addWidget(self._charuco_squares_y_spin)

        length_row = QHBoxLayout()
        length_row.addWidget(QLabel("Square/marker (m):"))
        self._charuco_square_length_spin = QDoubleSpinBox()
        self._charuco_square_length_spin.setRange(0.001, 5.0)
        self._charuco_square_length_spin.setDecimals(4)
        self._charuco_square_length_spin.setSingleStep(0.005)
        self._charuco_square_length_spin.setValue(settings["square_length"])
        self._charuco_marker_length_spin = QDoubleSpinBox()
        self._charuco_marker_length_spin.setRange(0.001, 5.0)
        self._charuco_marker_length_spin.setDecimals(4)
        self._charuco_marker_length_spin.setSingleStep(0.005)
        self._charuco_marker_length_spin.setValue(settings["marker_length"])
        length_row.addWidget(self._charuco_square_length_spin)
        length_row.addWidget(self._charuco_marker_length_spin)

        self._charuco_face_up_cb = QCheckBox("Board face up (+Z is world up)")
        self._charuco_face_up_cb.setChecked(settings["face_up"])
        self._charuco_face_up_cb.setToolTip(
            "Unchecked: the board is mounted face-down; Y and Z are "
            "negated together so the world frame stays right-handed."
        )

        self._charuco_legacy_pattern_cb = QCheckBox("Legacy pattern (calib.io / older boards)")
        self._charuco_legacy_pattern_cb.setChecked(settings["legacy_pattern"])
        self._charuco_legacy_pattern_cb.setToolTip(
            "Boards generated before OpenCV 4.7's ChArUco marker-placement "
            "change (calib.io's generator among them) need this checked. "
            "If nothing is found, try toggling this before suspecting the "
            "board itself."
        )

        min_size_row = QHBoxLayout()
        min_size_row.addWidget(QLabel("Min marker size:"))
        self._charuco_min_marker_pct_spin = QDoubleSpinBox()
        self._charuco_min_marker_pct_spin.setRange(0.1, 10.0)
        self._charuco_min_marker_pct_spin.setDecimals(2)
        self._charuco_min_marker_pct_spin.setSingleStep(0.1)
        self._charuco_min_marker_pct_spin.setValue(settings["min_marker_pct"])
        self._charuco_min_marker_pct_spin.setSuffix(" %")
        self._charuco_min_marker_pct_spin.setToolTip(
            "Smallest marker cv2.aruco will accept, as a percentage of the "
            "frame's larger dimension. Lower this if nothing is found "
            "despite the board clearly being visible -- but going too low "
            "starts accepting false-positive/misdecoded quads instead."
        )
        min_size_row.addWidget(self._charuco_min_marker_pct_spin, 1)

        layout.addLayout(dict_row)
        layout.addLayout(squares_row)
        layout.addLayout(length_row)
        layout.addWidget(self._charuco_face_up_cb)
        layout.addWidget(self._charuco_legacy_pattern_cb)
        layout.addLayout(min_size_row)
        layout.addStretch()
        return tab

    def _on_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Rig Config", "", "Marker body YAML (*.yaml *.yml);;All files (*)"
        )
        if not path:
            return
        self._file_path = path
        self._result_kind = self.RESULT_FILE
        self.accept()

    def _on_ok(self) -> None:
        if self._tabs.currentWidget() is self._tabs.widget(0):
            row_idx = self._registry_table.currentRow()
            if row_idx < 0:
                QMessageBox.warning(
                    self, "Calibration Rig",
                    "Select a rig from the table, or use \"From file…\".",
                )
                return
            self._registry_id = self._registry_rows[row_idx]["id"]
            self._registry_yaml = self._registry_rows[row_idx]["yaml_content"]
            self._result_kind = self.RESULT_REGISTRY
        else:
            self._result_kind = self.RESULT_CHARUCO
        self.accept()

    def result_kind(self) -> int:
        return self._result_kind

    def file_path(self) -> str | None:
        return self._file_path

    def registry_id(self) -> str | None:
        return self._registry_id

    def registry_yaml(self) -> str | None:
        return self._registry_yaml

    def physical_min_marker_pct(self) -> float:
        return self._physical_min_pct_spin.value()

    def charuco_settings(self) -> dict:
        return {
            "dictionary": self._charuco_dict_combo.currentText(),
            "squares_x": self._charuco_squares_x_spin.value(),
            "squares_y": self._charuco_squares_y_spin.value(),
            "square_length": self._charuco_square_length_spin.value(),
            "marker_length": self._charuco_marker_length_spin.value(),
            "face_up": self._charuco_face_up_cb.isChecked(),
            "legacy_pattern": self._charuco_legacy_pattern_cb.isChecked(),
            "min_marker_pct": self._charuco_min_marker_pct_spin.value(),
        }


# ---------------------------------------------------------------------------
# Auto-calibration dialog
# ---------------------------------------------------------------------------


class ExtrinsicsAutoCalibDialog(QDialog):
    """Semi-automatic extrinsics calibration dialog.

    Shows camera thumbnails (with zoom-on-drag for precise control point
    placement), runs SIFT matching + BA in a background thread, shows per-
    camera reprojection error / disconnection badges, and writes the result
    to the session DB on Accept.
    """

    imported = Signal(str)  # extrinsic_calibration_id

    def __init__(
        self,
        states: list[CamCalibState],
        conn: sqlite3.Connection,
        session_id: str,
        shot_ids: list[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._states = states
        self._conn = conn
        self._session_id = session_id
        self._shot_ids = shot_ids or []
        self._result: CalibResult | None = None
        self._solve_thread: _SolveThread | None = None
        self._control_points: list[ControlPoint] = []
        self._selected_cp_idx: int | None = None
        # Data table (UX Phase 7) row -> self._control_points index, for
        # CP-type rows only -- see _refresh_data_table.
        self._data_table_cp_rows: dict[int, int] = {}
        # Data table (2026-08-14 follow-up) row -> (kind, payload) for
        # EVERY row, driving the per-row-type detail pane -- see
        # _refresh_data_table/_refresh_detail_pane.
        self._data_table_row_info: dict[int, tuple[str, object]] = {}
        self._detail_marker_id: str | None = None
        self._detail_group_clear_fn = None
        self._detail_rig_corner_key: tuple[str, int] | None = None
        self._detail_camobs_payload: tuple[str, str] | None = None
        # (marker_id, corner_index)/marker_id exclusions for a "Loaded
        # marker corner" config's per-corner/per-marker removal
        # (2026-08-15 follow-up) -- filtered out of _rig_control_points()'s
        # output; reset whenever a new rig/config is loaded or cleared.
        self._rig_excluded_corners: set[tuple[str, int]] = set()
        self._rig_excluded_markers: set[str] = set()
        self._intrinsics_combos: dict[str, QComboBox] = {}
        self._cam_pos_row_by_vid: dict[str, int] = {}
        self._last_calib_id: str | None = None
        self._cam_pos_obs: list[CamPosObs] = []
        self._refine_intrinsics: set[str] = set()
        self._locked_cameras: set[str] = set()
        self._lock_cbs: dict[str, QCheckBox] = {}
        self._excluded_cameras: set[str] = set()

        self.setWindowTitle("Auto Extrinsics Calibration")
        self.setMinimumSize(960, 640)
        self.resize(1200, 760)

        self._sift_matches: dict[tuple[str, str], object] | None = None
        self._hov_vid: str | None = None
        self._hov_3d_pts: list[tuple[np.ndarray, dict]] = []
        self._hov_cam_pt_idx: dict[str, list[int]] = {}
        self._cp_3d: dict[str, np.ndarray] = {}
        self._states_by_id = {s.video_id: s for s in states}

        self._cam_widgets: dict[str, _ClickableImageWidget] = {}
        self._scrub_bars: dict[str, VideoScrubBar] = {}
        self._cam_panes: dict[str, QWidget] = {}
        self._marker_groups: dict[str, MarkerGroup] = {}
        self._charuco_detections: dict[str, CharucoBoardDetection] = {}
        self._charuco_anchored: bool = False
        self._charuco_board_face_up: bool = True
        # Portable non-planar calibration rig (Phase 8, design doc section 9
        # Tier A / section 10).
        self._rig_config: MarkerRigConfig | None = None
        self._rig_definition_id: str | None = None  # marker_body_definitions.id, once loaded
        self._rig_detector: MarkerRigDetector | None = None
        self._rig_detections_by_camera: dict[str, list] = {}
        self._rig_anchored: bool = False
        # "file" (a real marker_body_definitions-backed rig -- persist an
        # is_primary_anchor scene_marker_bodies row on Accept) or
        # "scene_markers" (a virtual config reconstructed from already-
        # persisted scattered tags, Tier B/section 9 -- those rows already
        # exist, nothing new to persist for the config itself on Accept).
        self._rig_source: str | None = None
        for state in states:
            w = _ClickableImageWidget(state.label)
            if state.image is not None:
                w.set_image(state.image)
            vid = state.video_id
            w.point_set.connect(lambda x, y, v=vid: self._on_cam_click(v, x, y))
            w.cam_pos_set.connect(lambda lbl, x, y, v=vid: self._on_cam_pos_set(v, lbl, x, y))
            w.hovered.connect(lambda entered, v=vid: self._on_cam_hover(v, entered))
            w.sift_feature_hovered.connect(
                lambda idx, v=vid: self._on_sift_feature_hovered(v, idx)
            )
            w.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            w.customContextMenuRequested.connect(
                lambda pos, v=vid: self._on_cam_context_menu(v, pos)
            )
            self._cam_widgets[vid] = w

            pane = QWidget()
            pane_layout = QVBoxLayout(pane)
            pane_layout.setContentsMargins(0, 0, 0, 0)
            pane_layout.addWidget(w, 1)

            if state.file_path:
                # Video-sourced camera (see docs/roadmap/features/
                # extrinsics-improvements/extrinsics-improvements-design.md,
                # "Frame source & scrubbing"): add a scrub bar below the
                # image and refresh both the widget and the CamCalibState's
                # `image` as the user scrubs, so control-point placement and
                # the SIFT/BA solve both see whatever frame is displayed.
                scrub = VideoScrubBar()
                scrub.frame_ready.connect(
                    lambda idx, frame, v=vid, widget=w: self._on_scrub_frame_ready(
                        v, widget, frame
                    )
                )
                total_frames = max(state.last_frame - state.first_frame + 1, 1)
                scrub.load(state.file_path, total_frames, initial_frame=0)
                self._scrub_bars[vid] = scrub
                pane_layout.addWidget(scrub)

            # Fiducial detection (Phases 3/4), works on video- and
            # image-sourced cameras alike since it just needs the currently
            # displayed frame: one row of buttons per camera, each acting
            # on that camera only.
            detect_row = QHBoxLayout()
            aruco_btn = QPushButton("Detect ArUco")
            aruco_btn.clicked.connect(lambda _checked, v=vid: self._on_detect_aruco_clicked(v))
            charuco_btn = QPushButton("Detect ChArUco")
            charuco_btn.clicked.connect(lambda _checked, v=vid: self._on_detect_charuco_clicked(v))
            rig_btn = QPushButton("Detect Rig")
            rig_btn.clicked.connect(lambda _checked, v=vid: self._on_detect_rig_clicked(v))
            detect_row.addWidget(aruco_btn)
            detect_row.addWidget(charuco_btn)
            detect_row.addWidget(rig_btn)
            pane_layout.addLayout(detect_row)

            self._cam_panes[vid] = pane

        self._build_ui()

    def _on_scrub_frame_ready(
        self, video_id: str, widget: "_ClickableImageWidget", frame: np.ndarray
    ) -> None:
        widget.set_image(frame)
        state = self._states_by_id.get(video_id)
        if state is not None:
            state.image = frame

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        # Camera grid — fills available space
        n = len(self._cam_panes)
        ncols = 1 if n == 1 else (2 if n <= 4 else 3)

        cam_container = QWidget()
        from PySide6.QtWidgets import QGridLayout
        grid = QGridLayout(cam_container)
        grid.setSpacing(4)
        grid.setContentsMargins(4, 4, 4, 4)
        for col in range(ncols):
            grid.setColumnStretch(col, 1)
        for i, (vid, pane) in enumerate(self._cam_panes.items()):
            row, col = divmod(i, ncols)
            grid.addWidget(pane, row, col)
            grid.setRowStretch(row, 1)

        cam_scroll = QScrollArea()
        cam_scroll.setWidget(cam_container)
        cam_scroll.setWidgetResizable(True)
        cam_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # Right panel: control points
        cp_panel = self._build_cp_panel()

        # Splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(cam_scroll)
        splitter.addWidget(cp_panel)
        splitter.setSizes([900, 300])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)

        # Per-camera results/settings table -- always kept populated (not
        # just after a solve/DB load, though its own tab (see _build_ui)
        # only shows when selected): position/CP-error start at "—" until
        # solved.
        # Columns 5-10 (Intrinsics/Calib Date/Calib RMS/Refine/Lock/Excl)
        # used to be a separate "Camera Intrinsics" sidebar section; UX
        # Phase 4 (see docs/roadmap/features/extrinsics-improvements/
        # extrinsics-ux-redesign.md) folded them in here instead, so
        # everything about one camera lives in one row. Calib Date/RMS
        # show whichever intrinsics calibration is currently selected in
        # the Intrinsics combo for that row (2026-08-14 follow-up: date/
        # RMS moved from the combo's tooltip to their own columns).
        self._cam_pos_table = QTableWidget(0, 11)
        self._cam_pos_table.setHorizontalHeaderLabels(
            ["Camera", "X (m)", "Y (m)", "Z (m)", "CP error",
             "Intrinsics", "Calib Date", "Calib RMS", "Refine", "Lock", "Excl"]
        )
        self._cam_pos_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self._cam_pos_table.horizontalHeader().setSectionResizeMode(
            5, QHeaderView.ResizeMode.Stretch
        )
        for col in (1, 2, 3, 4, 6, 7, 8, 9, 10):
            self._cam_pos_table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        self._cam_pos_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._cam_pos_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._cam_pos_table.setAlternatingRowColors(True)

        self._data_table = self._build_data_table()

        # Data tab: the table plus a per-row-type detail pane beside it
        # (2026-08-14 follow-up) -- see _build_detail_pane/_refresh_detail_pane.
        data_tab = QWidget()
        # A plain QWidget doesn't paint its own background by default,
        # relying on whatever's already in the window's backing store
        # underneath -- fine normally, but switching QTabWidget pages can
        # occasionally leave the *previous* tab's pixels (the Cameras
        # table) showing through until something else forces a repaint,
        # reported as this pane looking transparent with the Cameras tab
        # as its background (2026-08-22 e2e testing). Forcing an opaque
        # paint here is the standard fix for that class of Qt glitch.
        data_tab.setAutoFillBackground(True)
        data_tab_layout = QHBoxLayout(data_tab)
        data_tab_layout.setContentsMargins(0, 0, 0, 0)
        data_tab_layout.addWidget(self._data_table, 1)
        data_tab_layout.addWidget(self._build_detail_pane())

        # Cameras / Data tables share one tab container instead of
        # stacking on top of each other -- both used fixed setMaximumHeight
        # caps before (2026-08-14 follow-up); now the container sits in
        # its own pane of a vertical QSplitter below the camera grid, so
        # its height is user-adjustable by dragging the splitter handle
        # instead of a fixed guess neither table's row count may match.
        self._tables_tabs = QTabWidget()
        self._tables_tabs.addTab(self._cam_pos_table, "Cameras")
        self._tables_tabs.addTab(data_tab, "Data")

        main_splitter = QSplitter(Qt.Orientation.Vertical)
        main_splitter.addWidget(splitter)
        main_splitter.addWidget(self._tables_tabs)
        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 0)
        main_splitter.setSizes([600, 220])

        # Dialog buttons
        btn_box = QDialogButtonBox()
        self._accept_btn = btn_box.addButton("Accept", QDialogButtonBox.ButtonRole.AcceptRole)
        btn_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._accept_btn.setEnabled(False)
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(main_splitter, 1)
        root.addWidget(btn_box)

        self._populate_cam_pos_table_rows()
        self._refresh_cam_pos_table()
        self._refresh_data_table()

    def _build_data_table(self) -> QTableWidget:
        """Unified Data table (UX Phase 7, see docs/roadmap/features/
        extrinsics-improvements/extrinsics-ux-redesign.md): one row per
        data point currently contributing to (or available to) the solve,
        replacing the sidebar's old _cp_list/_marker_table as the place to
        see and select control points/markers -- ChArUco/rig corners and
        camera-position observations get list representation here for the
        first time too, previously only visible as image overlays.

        Built as its own method (unlike ``_cam_pos_table``, still inline
        in ``_build_ui``) so relocating it -- e.g. back into the sidebar,
        per Harri's own "I might want to transfer the data point table
        back to the side bar" heads-up -- only means changing who calls
        this and where the returned widget gets added to a layout, not
        touching its construction.

        Full rebuild on every refresh (``_refresh_data_table``), same
        pattern ``_refresh_marker_table`` used -- rows are cheap to
        recreate and there's no per-row identity to preserve across
        refreshes the way ``_cam_pos_table``'s combo/checkbox cells need.

        Deviation from the design doc's literal column list (Type/Label/
        Cameras/World position/Source): adds a "Size (m)" column so
        markers keep the per-marker size-override editing ``_marker_table``
        used to provide -- dropping that editing capability entirely
        would have been a real regression, not just a display change.
        Similarly adds "Board corner" as its own Type alongside the doc's
        marker/CP/rig-corner/cam-pos-obs -- ChArUco corners are a genuine
        fifth data source, symmetrical with rig corners. Splits "Rig
        corner" further by ``_rig_source``: a "Load Markers…" config
        (Tier B, no physical rig) shows as "Loaded marker corner" instead
        -- both come from the same ``_rig_control_points()`` detector/
        anchor mechanism, but showing "Rig corner" regardless of source
        was confusing (2026-08-14, Harri: saved only sized ArUco markers,
        no rig, then loading that config into another capture showed
        "Rig corner" rows, looking like a rig had been saved/loaded too).
        """
        table = QTableWidget(0, 6)
        table.setHorizontalHeaderLabels(
            ["Type", "Label", "Cameras", "World position", "Source", "Size (m)"]
        )
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (0, 2, 3, 4, 5):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        # No setMaximumHeight -- the tab container sits in its own pane of
        # a vertical QSplitter (see _build_ui), so its height is user-
        # adjustable by dragging the splitter handle instead.
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setAlternatingRowColors(True)
        table.itemSelectionChanged.connect(self._on_data_table_selection_changed)
        table.cellDoubleClicked.connect(self._on_data_table_double_clicked)
        return table

    def _build_detail_pane(self) -> QWidget:
        """Per-row-type detail pane beside the Data table (2026-08-14
        follow-up): different controls depending on the selected row's
        Type.

        - **CP**: World position controls -- moved here from the
          sidebar's old standalone "World position (optional)" groupbox
          (removed as redundant once every CP's controls live with its
          row). Same widgets/wiring as before (``_xyz_enabled``/
          ``_xyz_x``/``_xyz_y``/``_xyz_z``/``_xyz_apply_btn``,
          ``_on_xyz_toggle``/``_apply_xyz``), just relocated.
        - **Marker**: "Clear" removes just that one marker
          (``_on_clear_single_marker``) -- unlike the ArUco panel's
          "Clear markers", which clears all of them.
        - **Rig corner** / **Loaded marker corner** / **Board corner**:
          "Clear" removes the whole detected rig/config/board
          (``_on_clear_rig``/``_on_clear_charuco``) -- individual corners
          aren't independently removable, so this is a shortcut to the
          same action as the rig/board's own Clear button, reachable
          from wherever the row happens to be selected. "Rig corner" vs.
          "Loaded marker corner" both come from ``_rig_control_points()``
          (the same detector/anchor mechanism, see ``_rig_source`` --
          only the label differs, by source: a genuine physical rig vs.
          a "Load Markers…" config with no physical rig involved).
        - **Cam pos obs**: "Remove" deletes just that one observation
          (``_on_remove_cam_pos_obs``) -- previously there was no way to
          remove one at all, only overwrite it by dragging again.
        - Nothing selected: a placeholder label.

        Built once as a ``QStackedWidget`` with one page per row-type
        (``_refresh_detail_pane`` only ever calls ``setCurrentIndex`` and
        updates a page's own label/stored payload) rather than rebuilt on
        every selection change -- keeps the World Position fields'
        identity, and the existing wiring into them, stable.
        """
        pane = QWidget()
        pane.setFixedWidth(220)
        # See data_tab's own setAutoFillBackground(True) in _build_ui() for
        # why: without it, this pane can show a stale, unrelated tab's
        # pixels (the Cameras table) as its background until something
        # else forces a repaint (2026-08-22 e2e testing).
        pane.setAutoFillBackground(True)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)

        self._detail_stack = QStackedWidget()

        empty_page = QLabel("Select a row above to see details.")
        empty_page.setWordWrap(True)
        empty_page.setStyleSheet("color: #666; font-size: 10px;")
        empty_page.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._detail_stack.addWidget(empty_page)  # index 0

        cp_page = QGroupBox("World position (optional)")
        cp_layout = QVBoxLayout(cp_page)
        self._xyz_enabled = QCheckBox("Fix 3-D position in BA")
        self._xyz_enabled.stateChanged.connect(self._on_xyz_toggle)
        # Plain numeric QLineEdits, not QDoubleSpinBox: the detail pane is
        # only 220px wide, and a spinbox's up/down buttons ate so much of
        # that width the number itself was invisible (caught in e2e
        # testing, 2026-08-21). A QLineEdit + QDoubleValidator has no
        # buttons to steal the space.
        self._xyz_x = QLineEdit("0.0000")
        self._xyz_y = QLineEdit("0.0000")
        self._xyz_z = QLineEdit("0.0000")
        for le in (self._xyz_x, self._xyz_y, self._xyz_z):
            validator = QDoubleValidator(-1e6, 1e6, 4, le)
            validator.setNotation(QDoubleValidator.Notation.StandardNotation)
            # Pin to the "C" locale (decimal point ".") regardless of the
            # system locale -- QDoubleValidator otherwise validates against
            # the OS locale's decimal separator (e.g. "," on a Finnish
            # Windows install), silently swallowing every "." keystroke,
            # while _xyz_field_value() parses the result with Python's
            # locale-independent float(), which only ever accepts ".".
            # Reported as "keyboard does nothing" in e2e testing
            # (2026-08-21) -- disabled fields (unchecked "Fix 3-D position
            # in BA") look identical and also ignore all keys, but the
            # dropped "." reproduced independently of that.
            validator.setLocale(QLocale.c())
            le.setValidator(validator)
            le.setAlignment(Qt.AlignmentFlag.AlignRight)
            le.setEnabled(False)
        # One field per row (not three side by side) -- the detail pane is
        # only 220px wide, and even without spin buttons three fields
        # abreast left each too narrow to read a full coordinate.
        xyz_form = QFormLayout()
        for lbl, le in [("X", self._xyz_x), ("Y", self._xyz_y), ("Z", self._xyz_z)]:
            xyz_form.addRow(lbl, le)
        self._xyz_apply_btn = QPushButton("Apply")
        self._xyz_apply_btn.setEnabled(False)
        self._xyz_apply_btn.clicked.connect(self._apply_xyz)
        cp_layout.addWidget(self._xyz_enabled)
        cp_layout.addLayout(xyz_form)
        cp_layout.addWidget(self._xyz_apply_btn)
        cp_layout.addStretch()
        self._detail_stack.addWidget(cp_page)  # index 1

        marker_page = QWidget()
        marker_layout = QVBoxLayout(marker_page)
        self._detail_marker_label = QLabel()
        self._detail_marker_label.setWordWrap(True)
        marker_clear_btn = QPushButton("Clear")
        marker_clear_btn.setToolTip("Remove just this marker (keeps the others).")
        marker_clear_btn.clicked.connect(
            lambda: self._on_clear_single_marker(self._detail_marker_id)
        )
        marker_layout.addWidget(self._detail_marker_label)
        marker_layout.addWidget(marker_clear_btn)
        marker_layout.addStretch()
        self._detail_stack.addWidget(marker_page)  # index 2

        group_page = QWidget()
        group_layout = QVBoxLayout(group_page)
        self._detail_group_label = QLabel()
        self._detail_group_label.setWordWrap(True)
        # "Loaded marker corner" rows only (2026-08-15 follow-up, Harri:
        # "add to the side pane option to remove individual corner ...
        # or whole marker"): a physical rig's/board's corners still only
        # get the blanket Clear below -- individually pruning a genuine
        # rig's own geometry isn't a normal workflow the way pruning a
        # stale/misdetected corner from a *loaded* marker config is.
        self._detail_remove_corner_btn = QPushButton("Remove Corner")
        self._detail_remove_corner_btn.setToolTip(
            "Remove just this one corner from the loaded config for this "
            "session -- e.g. a corner that's badly detected in some "
            "camera. Keeps the marker's other 3 corners and every other "
            "loaded marker."
        )
        self._detail_remove_corner_btn.clicked.connect(self._on_remove_rig_corner)
        self._detail_remove_marker_btn = QPushButton("Remove Marker")
        self._detail_remove_marker_btn.setToolTip(
            "Remove this marker's own 4 corners from the loaded config "
            "for this session -- e.g. a marker that's moved since it was "
            "saved. Keeps every other loaded marker."
        )
        self._detail_remove_marker_btn.clicked.connect(self._on_remove_rig_marker)
        self._detail_group_clear_btn = QPushButton("Clear")
        self._detail_group_clear_btn.clicked.connect(
            lambda: self._detail_group_clear_fn() if self._detail_group_clear_fn else None
        )
        group_layout.addWidget(self._detail_group_label)
        group_layout.addWidget(self._detail_remove_corner_btn)
        group_layout.addWidget(self._detail_remove_marker_btn)
        group_layout.addWidget(self._detail_group_clear_btn)
        group_layout.addStretch()
        self._detail_stack.addWidget(group_page)  # index 3

        camobs_page = QWidget()
        camobs_layout = QVBoxLayout(camobs_page)
        self._detail_camobs_label = QLabel()
        self._detail_camobs_label.setWordWrap(True)
        camobs_remove_btn = QPushButton("Remove")
        camobs_remove_btn.clicked.connect(
            lambda: self._on_remove_cam_pos_obs(*self._detail_camobs_payload)
            if self._detail_camobs_payload else None
        )
        camobs_layout.addWidget(self._detail_camobs_label)
        camobs_layout.addWidget(camobs_remove_btn)
        camobs_layout.addStretch()
        self._detail_stack.addWidget(camobs_page)  # index 4

        layout.addWidget(self._detail_stack)
        return pane

    def _refresh_detail_pane(self) -> None:
        row = self._data_table.currentRow()
        info = self._data_table_row_info.get(row)
        if info is None:
            self._detail_stack.setCurrentIndex(0)
            return
        kind, payload = info
        if kind == "CP":
            self._detail_stack.setCurrentIndex(1)
        elif kind == "Marker":
            self._detail_marker_id = payload
            self._detail_marker_label.setText(f"Marker {payload}")
            self._detail_stack.setCurrentIndex(2)
        elif kind in ("Rig corner", "Loaded marker corner", "Board corner"):
            self._detail_group_label.setText(kind)
            self._detail_group_clear_fn = (
                self._on_clear_charuco if kind == "Board corner" else self._on_clear_rig
            )
            is_loaded = kind == "Loaded marker corner"
            self._detail_rig_corner_key = payload if is_loaded else None
            self._detail_remove_corner_btn.setVisible(is_loaded)
            self._detail_remove_marker_btn.setVisible(is_loaded)
            self._detail_group_clear_btn.setToolTip(
                "Removes every marker in this loaded config at once -- "
                "use Remove Corner/Remove Marker above for just one."
                if is_loaded else
                "Individual corners aren't independently removable -- "
                "clears the whole detected rig/board."
            )
            self._detail_stack.setCurrentIndex(3)
        elif kind == "Cam pos obs":
            observer, subject = payload
            self._detail_camobs_payload = (observer, subject)
            self._detail_camobs_label.setText(f"{subject} seen by {observer}")
            self._detail_stack.setCurrentIndex(4)

    def _on_clear_single_marker(self, marker_id: str | None) -> None:
        if marker_id is None:
            return
        self._marker_groups.pop(marker_id, None)
        self._refresh_data_table()
        self._refresh_markers()

    def _on_remove_cam_pos_obs(self, observer: str, subject: str) -> None:
        self._cam_pos_obs = [
            o for o in self._cam_pos_obs
            if not (o.observer == observer and o.subject == subject)
        ]
        w = self._cam_widgets.get(observer)
        if w is not None:
            w.remove_user_cam_pos_marker(subject)
        self._refresh_data_table()

    def _on_remove_rig_corner(self) -> None:
        """"Remove Corner" (2026-08-15 follow-up, "Loaded marker corner"
        rows only): drops just this one corner from ``_rig_control_points()``'s
        output -- e.g. a corner that's badly detected in some camera --
        keeping the marker's other 3 corners and every other loaded
        marker. See ``_rig_excluded_corners``."""
        if self._detail_rig_corner_key is None:
            return
        self._rig_excluded_corners.add(self._detail_rig_corner_key)
        self._refresh_data_table()
        self._refresh_markers()

    def _on_remove_rig_marker(self) -> None:
        """"Remove Marker" (2026-08-15 follow-up, "Loaded marker corner"
        rows only): drops this marker's own 4 corners from
        ``_rig_control_points()``'s output -- e.g. a marker that's moved
        since it was saved -- keeping every other loaded marker. See
        ``_rig_excluded_markers``."""
        if self._detail_rig_corner_key is None:
            return
        marker_id, _corner_idx = self._detail_rig_corner_key
        self._rig_excluded_markers.add(marker_id)
        self._refresh_data_table()
        self._refresh_markers()

    def _build_cp_group(self) -> QGroupBox:
        cp_group = QGroupBox("Control Points")
        cp_layout = QVBoxLayout(cp_group)

        hint = QLabel(
            "Add a point, then press and drag on camera images to place it precisely. "
            "Select its row in the Data table below the camera grid to arm it for "
            "placement, or double-click that row to rename it. "
            "Right-click a camera to remove just that camera's observation. "
            "Set World position to fix scale / origin in BA."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666; font-size: 10px;")

        add_del = QHBoxLayout()
        add_btn = QPushButton("Add")
        del_btn = QPushButton("Delete")
        load_btn = QPushButton("Load…")
        save_btn = QPushButton("Save…")
        add_btn.clicked.connect(self._add_control_point)
        del_btn.clicked.connect(self._delete_control_point)
        load_btn.clicked.connect(self._load_cp_file)
        save_btn.clicked.connect(self._save_cp_file)
        add_del.addWidget(add_btn)
        add_del.addWidget(del_btn)
        add_del.addStretch()
        add_del.addWidget(load_btn)
        add_del.addWidget(save_btn)

        cp_layout.addWidget(hint)
        cp_layout.addLayout(add_del)
        return cp_group

    def _build_cp_panel(self) -> QWidget:
        """The sidebar: 4 always-visible top-level sections (2026-08-15
        follow-up, Harri's second sidebar-cleanup round -- replacing the
        Actions/Anchoring split from the round before, and moving the
        button bar's buttons back here): Control Points, "Calibration
        rig setup", "Markers", "Solve". No tabs, no collapse-by-default,
        same steer against progressive disclosure as every prior round of
        this sidebar. ChArUco has no section of its own anymore -- per
        Harri, close enough to a calibration rig that "Calibration rig
        setup"'s own "Calib rig…" button (its ChArUco Board tab) covers
        it; see ``_init_charuco_detect_settings``'s docstring.
        """
        panel = QWidget()
        panel.setFixedWidth(280)

        cp_group = self._build_cp_group()
        self._init_aruco_detect_settings()
        self._init_charuco_detect_settings()
        self._init_rig_detect_settings()
        rig_setup_group = self._build_rig_setup_group()
        markers_group = self._build_markers_group()
        solve_group = self._build_solve_group()

        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(cp_group)
        v.addWidget(rig_setup_group)
        v.addWidget(markers_group)
        v.addWidget(solve_group, 1)

        # Vertical scroll fallback: covers the case where all 4 sections
        # together don't fit a short window -- scroll rather than
        # silently clip/squish widgets.
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(300)
        return scroll

    def _init_aruco_detect_settings(self) -> None:
        """ArUco detection settings (dictionary/default size/min-marker-%)
        -- headless state, not shown directly in the sidebar anymore
        (2026-08-14 follow-up removed the standalone "ArUco Markers"
        settings section, redundant once "Detect markers…" existed).

        The "Detect markers…" button-bar dialog (``_DetectMarkersDialog``/
        ``_on_detect_markers_bulk``) is where a user actually edits these
        now: it pre-fills itself from whatever's here and writes back on
        OK, so the per-camera "Detect ArUco" buttons under each camera
        thumbnail keep using whatever was last chosen there (or these
        constructor defaults, if the dialog has never been opened).
        """
        self._aruco_dict_combo = QComboBox()
        self._aruco_dict_combo.addItems(_ARUCO_DICTIONARY_CHOICES)
        self._aruco_default_size_spin = QDoubleSpinBox()
        self._aruco_default_size_spin.setRange(0.0, 5.0)
        self._aruco_default_size_spin.setDecimals(4)
        self._aruco_default_size_spin.setSingleStep(0.005)
        self._aruco_min_marker_pct_spin = QDoubleSpinBox()
        self._aruco_min_marker_pct_spin.setRange(0.1, 10.0)
        self._aruco_min_marker_pct_spin.setDecimals(2)
        self._aruco_min_marker_pct_spin.setSingleStep(0.1)
        self._aruco_min_marker_pct_spin.setValue(1.0)

    def _init_charuco_detect_settings(self) -> None:
        """ChArUco board settings (dictionary/squares/lengths/face-up/
        legacy-pattern/min-marker-%) -- headless state, not shown
        directly in the sidebar anymore (2026-08-14 follow-up removed
        the standalone "ChArUco Board" settings section, folded into the
        button bar's "Calib rig…" dialog's ChArUco Board tab instead;
        mirrors ``_init_aruco_detect_settings``' reasoning exactly).

        The per-camera "Detect ChArUco" buttons under each camera
        thumbnail keep using whatever was last confirmed in that dialog
        (or these constructor defaults, if it's never been opened) --
        see ``_on_calib_rig_bulk``/``_CalibRigDialog``.

        ``_charuco_status_label`` is headless here too (2026-08-15
        follow-up, sidebar reorg): the "ChArUco Anchor" section that used
        to show it is gone entirely -- per Harri, ChArUco is "close
        enough to a calibration rig" that the "Calibration rig setup"
        section's own "Calib rig…" button (its ChArUco Board tab) is the
        only anchor entry point now, with no separate manual "Set origin
        & axes"/"Clear board detections" buttons anywhere; the shared
        Solve section's status label reports the outcome instead. The
        attribute stays because ``_refresh_charuco_status()`` still
        writes to it unconditionally.
        """
        self._charuco_dict_combo = QComboBox()
        self._charuco_dict_combo.addItems(_ARUCO_DICTIONARY_CHOICES)
        self._charuco_squares_x_spin = QSpinBox()
        self._charuco_squares_x_spin.setRange(2, 50)
        self._charuco_squares_x_spin.setValue(5)
        self._charuco_squares_y_spin = QSpinBox()
        self._charuco_squares_y_spin.setRange(2, 50)
        self._charuco_squares_y_spin.setValue(7)
        self._charuco_square_length_spin = QDoubleSpinBox()
        self._charuco_square_length_spin.setRange(0.001, 5.0)
        self._charuco_square_length_spin.setDecimals(4)
        self._charuco_square_length_spin.setSingleStep(0.005)
        self._charuco_square_length_spin.setValue(0.04)
        self._charuco_marker_length_spin = QDoubleSpinBox()
        self._charuco_marker_length_spin.setRange(0.001, 5.0)
        self._charuco_marker_length_spin.setDecimals(4)
        self._charuco_marker_length_spin.setSingleStep(0.005)
        self._charuco_marker_length_spin.setValue(0.02)
        self._charuco_face_up_cb = QCheckBox("Board face up (+Z is world up)")
        self._charuco_face_up_cb.setChecked(True)
        self._charuco_legacy_pattern_cb = QCheckBox("Legacy pattern (calib.io / older boards)")
        self._charuco_min_marker_pct_spin = QDoubleSpinBox()
        self._charuco_min_marker_pct_spin.setRange(0.1, 10.0)
        self._charuco_min_marker_pct_spin.setDecimals(2)
        self._charuco_min_marker_pct_spin.setSingleStep(0.1)
        self._charuco_min_marker_pct_spin.setValue(1.0)
        self._charuco_status_label = QLabel("No board detected yet.")

    def _init_rig_detect_settings(self) -> None:
        """Rig detection settings (min-marker-%) -- headless state, not
        shown directly in the sidebar anymore (2026-08-14 follow-up
        removed the standalone "Marker Rig / Scene Markers" loading
        section; rig loading -- file, registry, or a saved marker
        configuration -- moved to the button bar's "Calib rig…" dialog).
        Mirrors ``_init_aruco_detect_settings``/``_init_charuco_detect_settings``.
        """
        self._rig_min_marker_pct_spin = QDoubleSpinBox()
        self._rig_min_marker_pct_spin.setRange(0.1, 10.0)
        self._rig_min_marker_pct_spin.setDecimals(2)
        self._rig_min_marker_pct_spin.setSingleStep(0.1)
        self._rig_min_marker_pct_spin.setValue(1.0)
        self._rig_min_marker_pct_spin.valueChanged.connect(self._on_rig_min_marker_pct_changed)

    def _build_rig_setup_group(self) -> QGroupBox:
        """"Calibration rig setup" -- one of the sidebar's 4 top-level
        sections (2026-08-15 follow-up, replacing the Actions/Anchoring
        split from the round before): the button-bar's "Calib rig…"
        (moved back here) plus the rig-anchoring status/actions that
        used to be "Rig Anchor"'s own section, plus a new "Manage
        rigs…" -- Harri: "we have calibration rigs and named saved
        scene marker sets, so I think adding 'Manage...' buttons to
        those sections would be the logical UI." "Save Markers…" stays
        on the button bar (Markers section instead, see
        ``_build_markers_group``) -- it isn't rig-specific, a saved
        config can be sized ArUco/ChArUco markers with no rig involved
        at all.
        """
        group = QGroupBox("Calibration rig setup")
        layout = QVBoxLayout(group)

        self._calib_rig_btn = QPushButton("Calib rig…")
        self._calib_rig_btn.setToolTip(
            "Anchor the world coordinate system from a physical "
            "calibration rig (file or already imported into this "
            "session's DB) or a ChArUco board. Either way, immediately "
            "detected and anchored across every camera with an image "
            "loaded."
        )
        self._calib_rig_btn.clicked.connect(self._on_calib_rig_bulk)

        self._rig_status_label = QLabel("No rig config loaded.")
        self._rig_status_label.setWordWrap(True)
        self._rig_status_label.setStyleSheet("color: #666; font-size: 10px;")

        min_cams_row = QHBoxLayout()
        min_cams_row.addWidget(QLabel("Min cameras to anchor:"))
        self._rig_min_cameras_spin = QSpinBox()
        self._rig_min_cameras_spin.setRange(1, 20)
        self._rig_min_cameras_spin.setValue(2)
        self._rig_min_cameras_spin.setToolTip(
            "A physical rig set up to anchor this capture is normally "
            "visible to several cameras at once; one glimpsed by only a "
            "single stray camera is often left-over clutter from an "
            "earlier capture instead (see status.md's 2026-08-12 "
            "\"moved rig\" entry) -- auto-anchor (on load, and \"Anchor "
            "Rig\" below) refuses below this count (clamped to however "
            "many cameras this dialog actually has). Lower it if a single "
            "camera genuinely is this capture's only view of the rig. "
            "Doesn't apply to \"Load Markers…\" -- re-anchoring from "
            "just one already-known tag there is the expected case."
        )
        min_cams_row.addWidget(self._rig_min_cameras_spin, 1)

        anchor_btn = QPushButton("Anchor Rig")
        anchor_btn.setToolTip(
            "Redetect the rig in every camera's current frame and anchor "
            "the world coordinate system from it -- the same thing "
            "loading a rig config already does once; use this to redo it "
            "after scrubbing cameras to better frames."
        )
        anchor_btn.clicked.connect(self._on_anchor_from_rig)
        clear_btn = QPushButton("Clear")
        clear_btn.setToolTip("Clear rig detections (keeps the loaded config).")
        clear_btn.clicked.connect(self._on_clear_rig)
        btn_row = QHBoxLayout()
        btn_row.addWidget(anchor_btn)
        btn_row.addWidget(clear_btn)

        manage_rigs_btn = QPushButton("Manage rigs…")
        manage_rigs_btn.setToolTip(
            "View every rig imported into this session's registry and "
            "delete stale ones, or import one from a file without "
            "detecting/anchoring it yet."
        )
        manage_rigs_btn.clicked.connect(self._on_manage_rigs)

        layout.addWidget(self._calib_rig_btn)
        layout.addWidget(self._rig_status_label)
        layout.addLayout(min_cams_row)
        layout.addLayout(btn_row)
        layout.addWidget(manage_rigs_btn)
        return group

    def _build_markers_group(self) -> QGroupBox:
        """"Markers" -- one of the sidebar's 4 top-level sections
        (2026-08-15 follow-up): the button-bar's "Detect markers…"/
        "Load markers…"/"Save markers…" (moved back here) plus a new
        "Manage markers…" (relocated from "Rig Anchor", where it was
        confusing -- Harri: "the 'manage scene markers' is bit odd - I
        don't really understand what it does" -- since it lived
        alongside rig-specific controls despite managing this session's
        saved marker positions generally, rig-anchor snapshot rows
        included). ``_on_save_markers``/``_on_load_rig_from_scene_markers``/
        ``_on_manage_scene_markers`` themselves are unchanged -- only
        where their buttons live.
        """
        group = QGroupBox("Markers")
        layout = QVBoxLayout(group)

        self._detect_markers_btn = QPushButton("Detect markers…")
        self._detect_markers_btn.setToolTip(
            "Pick a marker dictionary and optional default size, then "
            "detect ArUco markers across every camera with an image "
            "loaded at once. A marker's 4 corners act as one control-"
            "point group; give it a size (its row's \"Size (m)\" column "
            "in the Data table) to also recover its rigid world pose "
            "once ≥2 cameras have seen it. Use \"Save Markers…\" to "
            "persist a sized marker's solved pose to this session's "
            "scene markers, so a later capture can re-anchor from it "
            "without a physical rig (\"Load Markers…\")."
        )
        self._detect_markers_btn.clicked.connect(self._on_detect_markers_bulk)

        self._load_markers_btn = QPushButton("Load markers…")
        self._load_markers_btn.setToolTip(
            "Re-anchor from a named configuration saved with \"Save "
            "Markers…\" in an earlier capture -- no physical rig or "
            "config file needed. See design doc section 9 Tier B."
        )
        self._load_markers_btn.clicked.connect(self._on_load_rig_from_scene_markers)

        self._save_markers_btn = QPushButton("Save markers…")
        self._save_markers_btn.setToolTip(
            "Save the current anchor (a file-sourced rig, and/or any "
            "sized ArUco/ChArUco markers from the last solve) under a "
            "name, so a later capture can reuse it via \"Load markers…\" "
            "without a physical rig. Disabled until something is "
            "anchored or solved."
        )
        self._save_markers_btn.setEnabled(False)
        self._save_markers_btn.clicked.connect(self._on_save_markers)

        manage_markers_btn = QPushButton("Manage markers…")
        manage_markers_btn.setToolTip(
            "View every scene marker stored for this session (including "
            "a file-sourced rig's own saved anchor row) and delete "
            "stale/wrong ones -- e.g. a tag whose physical position has "
            "moved."
        )
        manage_markers_btn.clicked.connect(self._on_manage_scene_markers)

        layout.addWidget(self._detect_markers_btn)
        layout.addWidget(self._load_markers_btn)
        layout.addWidget(self._save_markers_btn)
        layout.addWidget(manage_markers_btn)
        return group

    def _build_solve_group(self) -> QGroupBox:
        """"Solve" -- one of the sidebar's 4 top-level sections
        (2026-08-15 follow-up): SIFT/RANSAC settings, the Solve/Cancel
        buttons, "Load from DB…", and the shared status label reporting
        on the latest action (solve or otherwise -- every bulk
        action/detect/anchor writes its own outcome here too, unchanged)."""
        group = QGroupBox("Solve")
        layout = QVBoxLayout(group)

        self._sift_check = QCheckBox("SIFT matching")
        self._sift_check.setChecked(True)
        self._sift_check.setToolTip(
            "Use SIFT feature matching to initialise camera poses.\n"
            "Uncheck to use only control points (requires ≥4 world-xyz CPs per camera)."
        )

        ransac_row = QHBoxLayout()
        ransac_row.addWidget(QLabel("RANSAC:"))
        self._ransac_px_spin = QDoubleSpinBox()
        self._ransac_px_spin.setRange(1.0, 500.0)
        self._ransac_px_spin.setSingleStep(1.0)
        self._ransac_px_spin.setValue(8.0)
        self._ransac_px_spin.setDecimals(1)
        self._ransac_px_spin.setSuffix(" px")
        self._ransac_px_spin.setToolTip(
            "PnP RANSAC reprojection error threshold.\n"
            "Increase if cameras with bad intrinsics or coplanar CPs fail to solve.\n"
            "Large values allow wrong poses — use only for diagnosis."
        )
        ransac_row.addWidget(self._ransac_px_spin, 1)

        self._solve_btn = QPushButton("Match && Solve")
        self._solve_btn.clicked.connect(self._on_solve)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel_solve)
        self._cancel_btn.setVisible(False)
        solve_btn_row = QHBoxLayout()
        solve_btn_row.addWidget(self._solve_btn)
        solve_btn_row.addWidget(self._cancel_btn)

        self._load_db_btn = QPushButton("Load from DB…")
        self._load_db_btn.clicked.connect(self._on_load_from_db)
        self._load_db_btn.setToolTip(
            "Load a previously saved calibration to inspect camera positions and CP errors."
        )

        self._status_label = QLabel(
            "Click 'Match & Solve' to run SIFT matching and bundle adjustment.  "
            "Optionally add control points first (press a camera image to place one)."
        )
        self._status_label.setWordWrap(True)

        layout.addWidget(self._sift_check)
        layout.addLayout(ransac_row)
        layout.addLayout(solve_btn_row)
        layout.addWidget(self._load_db_btn)
        layout.addWidget(self._status_label)
        return group

    def _populate_cam_pos_table_rows(self) -> None:
        """Build the per-camera results table's Intrinsics/Refine/Lock/Excl
        cell widgets once, at dialog build time (UX Phase 4 -- see
        docs/roadmap/features/extrinsics-improvements/
        extrinsics-ux-redesign.md; this replaces the old "Camera
        Intrinsics" sidebar section, ``_build_intrinsics_group``).

        Unlike the plain-text Camera/Position/CP-error columns
        (``_refresh_cam_pos_table``, re-run after every solve/DB load),
        these don't need to be recreated on refresh: their own signal
        handlers update the underlying state directly, and the camera set
        itself never changes after the dialog is built.
        """
        self._cam_pos_table.setRowCount(len(self._states))
        for row, state in enumerate(self._states):
            vid = state.video_id
            self._cam_pos_row_by_vid[vid] = row

            combo = QComboBox()
            self._populate_intrinsics_combo(state, combo)
            self._intrinsics_combos[vid] = combo
            self._refresh_intrinsics_detail(vid)
            combo.currentIndexChanged.connect(
                lambda _idx, v=vid, c=combo: self._on_intrinsics_changed(v, c.currentData())
            )
            combo.currentIndexChanged.connect(
                lambda _idx, v=vid: self._refresh_intrinsics_detail(v)
            )
            self._cam_pos_table.setCellWidget(row, 5, combo)

            refine_cb = QCheckBox()
            refine_cb.setToolTip("Optimise fx/fy for this camera during bundle adjustment")
            refine_cb.toggled.connect(
                lambda checked, v=vid: (
                    self._refine_intrinsics.add(v) if checked
                    else self._refine_intrinsics.discard(v)
                )
            )
            self._cam_pos_table.setCellWidget(row, 8, _centered_cell_widget(refine_cb))

            lock_cb = QCheckBox()
            lock_cb.setToolTip("Keep this camera's pose fixed in the next solve")
            lock_cb.setEnabled(state.R is not None)
            lock_cb.toggled.connect(
                lambda checked, v=vid: (
                    self._locked_cameras.add(v) if checked
                    else self._locked_cameras.discard(v)
                )
            )
            self._lock_cbs[vid] = lock_cb
            self._cam_pos_table.setCellWidget(row, 9, _centered_cell_widget(lock_cb))

            excl_cb = QCheckBox()
            excl_cb.setToolTip("Exclude this camera from the next solve entirely")
            excl_cb.toggled.connect(
                lambda checked, v=vid: (
                    self._excluded_cameras.add(v) if checked
                    else self._excluded_cameras.discard(v)
                )
            )
            self._cam_pos_table.setCellWidget(row, 10, _centered_cell_widget(excl_cb))

    def _populate_intrinsics_combo(self, state: CamCalibState, combo: QComboBox) -> None:
        """Item text leads with the user's own notes (typed in when the
        calibration was created, ``intrinsics_calib_dialog.py``'s "Notes:"
        field) rather than date/RMS -- notes are what a user actually
        recognises a calibration by when picking among several for the
        same camera; falls back to a terse date+RMS summary only when no
        notes were given. Each item's structured detail (date/RMS/model/
        default, ``UserRole + 1``, alongside the calib id already at the
        default role) is stashed so ``_refresh_intrinsics_detail`` can
        show it for whichever item is currently selected -- as the
        dedicated "Calib Date"/"Calib RMS" table columns (2026-08-14: date
        and RMS get their own columns rather than being buried in a
        tooltip) plus the combo's own tooltip for the one field that
        doesn't get a column, distortion model."""
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            rows = self._conn.execute(
                """
                SELECT ic.id, ic.calibrated_at, ic.rms_error, ic.distortion_model, ic.notes,
                       (cm.default_intrinsics_calibration_id = ic.id) AS is_default
                FROM intrinsics_calibrations ic
                JOIN camera_modes cm ON cm.id = ic.camera_mode_id
                JOIN camera_instances ci ON ci.camera_model_id = cm.camera_model_id
                WHERE ci.label = ?
                ORDER BY is_default DESC, ic.calibrated_at DESC
                """,
                (state.label,),
            ).fetchall()
        finally:
            self._conn.row_factory = old_factory

        combo.blockSignals(True)
        combo.clear()
        for r in rows:
            date = (r["calibrated_at"] or "")[:10]
            rms = f"{r['rms_error']:.2f}px" if r["rms_error"] is not None else "?"
            model = r["distortion_model"] or "standard"
            star = "★ " if r["is_default"] else ""
            notes = (r["notes"] or "").strip()
            label_text = notes if notes else f"{date}  {rms}"
            combo.addItem(f"{star}{label_text}", userData=r["id"])
            combo.setItemData(
                combo.count() - 1,
                {"date": date, "rms": rms, "model": model, "is_default": bool(r["is_default"])},
                Qt.ItemDataRole.UserRole + 1,
            )
            if r["id"] == state.calib_id:
                combo.setCurrentIndex(combo.count() - 1)
        combo.blockSignals(False)

    def _refresh_intrinsics_detail(self, video_id: str) -> None:
        """Show whichever intrinsics calibration is currently selected
        for *video_id*: date/RMS as their own "Calib Date"/"Calib RMS"
        table columns (2026-08-14 -- moved out of a tooltip so they're
        visible without hovering), plus the full detail (including
        distortion model, which doesn't get its own column) as the
        combo's tooltip."""
        combo = self._intrinsics_combos.get(video_id)
        if combo is None:
            return
        detail = combo.currentData(Qt.ItemDataRole.UserRole + 1)
        date_text = detail["date"] if detail else ""
        rms_text = detail["rms"] if detail else ""
        if detail:
            model_text = detail["model"]
            tooltip = f"{date_text}  ·  {rms_text}  ·  {model_text}"
            if detail["is_default"]:
                tooltip += "  ·  default"
        else:
            tooltip = ""
        combo.setToolTip(tooltip)

        row = self._cam_pos_row_by_vid.get(video_id)
        if row is None:
            return
        self._cam_pos_table.setItem(row, 6, QTableWidgetItem(date_text))
        self._cam_pos_table.setItem(row, 7, QTableWidgetItem(rms_text))

    def _on_intrinsics_changed(self, video_id: str, calib_id: str | None) -> None:
        if not calib_id:
            return
        state = self._states_by_id.get(video_id)
        if state is None:
            return
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            ic = self._conn.execute(
                "SELECT * FROM intrinsics_calibrations WHERE id = ?", (calib_id,)
            ).fetchone()
        finally:
            self._conn.row_factory = old_factory
        if ic is None:
            return

        fx, fy, cx, cy = ic["fx"], ic["fy"], ic["cx"], ic["cy"]
        K_new = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        K_orig = K_new.copy()
        if ic["matrix_original"]:
            vals = struct.unpack("<9d", bytes(ic["matrix_original"]))
            K_orig = np.array(vals).reshape(3, 3)
        if ic["dist_coeffs"]:
            n = len(bytes(ic["dist_coeffs"])) // 8
            dist = np.array(struct.unpack(f"<{n}d", bytes(ic["dist_coeffs"]))).reshape(1, -1)
        else:
            dist = np.zeros((1, 4))

        state.K = K_new
        state.K_orig = K_orig
        state.dist = dist
        state.fisheye = ic["distortion_model"] == "fisheye"
        state.calib_id = calib_id

    # ------------------------------------------------------------------
    # Control-point slots
    # ------------------------------------------------------------------

    def _add_control_point(self) -> None:
        name = f"CP{len(self._control_points) + 1}"
        cp = ControlPoint(name=name)
        self._control_points.append(cp)
        new_idx = len(self._control_points) - 1
        self._refresh_data_table()
        # Auto-select the new point's row, same as _cp_list.setCurrentRow()
        # used to -- arms it for click-to-place immediately.
        for row, cp_idx in self._data_table_cp_rows.items():
            if cp_idx == new_idx:
                self._data_table.selectRow(row)
                break

    def _rename_control_point(self, cp_idx: int) -> None:
        if cp_idx < 0 or cp_idx >= len(self._control_points):
            return
        cp = self._control_points[cp_idx]
        name, ok = QInputDialog.getText(self, "Rename Control Point", "Name:", text=cp.name)
        if ok and name.strip():
            cp.name = name.strip()
            self._refresh_data_table()

    def _delete_control_point(self) -> None:
        if self._selected_cp_idx is None:
            return
        self._control_points.pop(self._selected_cp_idx)
        self._selected_cp_idx = None
        self._refresh_data_table()
        self._refresh_markers()

    def _load_cp_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Control Points", "", "CP files (*.json);;All files (*)"
        )
        if not path:
            return
        # A version-1 file (no per-observation frame_idx) falls back to each
        # camera's current scrub position — see load_control_points'
        # docstring and the design doc's "Per-control-point, per-frame
        # observations" section.
        default_frame_by_id = {vid: self._current_frame_for(vid) for vid in self._states_by_id}
        try:
            cps = load_control_points(path, self._states, default_frame_by_id)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Load failed", str(exc))
            return
        if not cps:
            QMessageBox.information(self, "Load", "No control points found in file.")
            return
        reply = QMessageBox.question(
            self, "Load Control Points",
            f"Replace existing {len(self._control_points)} CP(s) with "
            f"{len(cps)} loaded from file?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._control_points = cps
        self._selected_cp_idx = None
        self._refresh_data_table()
        self._refresh_markers()
        # Report how many observations matched current cameras
        matched = sum(len(cp.obs) for cp in cps)
        _log.info("Loaded %d CPs from %s (%d observations matched)", len(cps), path, matched)

    def _save_cp_file(self) -> None:
        if not self._control_points:
            QMessageBox.information(self, "Save", "No control points to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Control Points", "", "CP files (*.json);;All files (*)"
        )
        if not path:
            return
        if not path.endswith(".json"):
            path += ".json"
        try:
            save_control_points(self._control_points, self._states, path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Save failed", str(exc))
            return
        _log.info("Saved %d CPs to %s", len(self._control_points), path)

    @staticmethod
    def _format_world_xyz(xyz) -> str:
        if xyz is None:
            return ""
        return f"{xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f}"

    def _refresh_data_table(self) -> None:
        """Rebuild the unified Data table (UX Phase 7) from every current
        source: manual control points, detected ArUco marker groups,
        ChArUco board corners, rig corners, and camera-position
        observations. Full rebuild every call, same as ``_refresh_marker_table``
        used to do -- rows are cheap and there's no per-row cell-widget
        identity worth preserving across refreshes (unlike
        ``_cam_pos_table``'s combo/checkbox cells).

        Restores the current CP selection (``self._selected_cp_idx``)
        silently (``blockSignals``) afterward if still valid -- a plain
        ``selectRow()`` here would re-emit ``itemSelectionChanged`` and
        loop back into ``_on_data_table_selection_changed`` ->
        ``_on_cp_selected`` -> callers of this very method (e.g.
        ``_apply_xyz``), which would otherwise immediately clobber the
        selection this rebuild just lost. Ends with an unconditional
        ``_refresh_detail_pane()`` call (not blocked -- it only reads
        state, doesn't re-emit selection signals) so the detail pane
        always matches whatever ends up selected, including "nothing"
        when a rebuild drops a non-CP row's selection (e.g. clearing the
        very marker the detail pane was showing).
        """
        self._data_table.blockSignals(True)
        try:
            self._data_table.setRowCount(0)
            self._data_table_cp_rows = {}
            self._data_table_row_info = {}

            def add_row(kind: str, label: str, cams: set[str], xyz, source: str) -> int:
                row = self._data_table.rowCount()
                self._data_table.insertRow(row)
                self._data_table.setItem(row, 0, QTableWidgetItem(kind))
                self._data_table.setItem(row, 1, QTableWidgetItem(label))
                # Camera order numbers (1-based, matching each camera's own
                # row in the Cameras table via _cam_pos_row_by_vid) rather
                # than a bare count -- lets a glance at this row and the
                # Cameras table above it identify exactly which cameras,
                # not just how many (Harri's 2026-08-14 follow-up).
                cam_orders = sorted(
                    self._cam_pos_row_by_vid[v] + 1 for v in cams if v in self._cam_pos_row_by_vid
                )
                cam_labels = sorted(
                    self._states_by_id[v].label if v in self._states_by_id else v for v in cams
                )
                cams_item = QTableWidgetItem(", ".join(str(n) for n in cam_orders))
                if cam_labels:
                    cams_item.setToolTip(", ".join(cam_labels))
                self._data_table.setItem(row, 2, cams_item)
                self._data_table.setItem(row, 3, QTableWidgetItem(self._format_world_xyz(xyz)))
                self._data_table.setItem(row, 4, QTableWidgetItem(source))
                return row

            for i, cp in enumerate(self._control_points):
                row = add_row("CP", cp.name, set(cp.obs), cp.world_xyz, "manual")
                self._data_table_cp_rows[row] = i
                self._data_table_row_info[row] = ("CP", i)

            for marker_id, mg in sorted(self._marker_groups.items()):
                mp = self._result.marker_poses.get(marker_id) if self._result is not None else None
                row = add_row(
                    "Marker", marker_id, mg.cameras_observing(),
                    mp.tvec if mp is not None else None, mg.dictionary,
                )
                self._data_table_row_info[row] = ("Marker", marker_id)
                spin = QDoubleSpinBox()
                spin.setRange(0.0, 5.0)
                spin.setDecimals(4)
                spin.setSingleStep(0.005)
                spin.setToolTip("0 = use the ArUco panel's default size")
                spin.setValue(mg.size or 0.0)
                spin.valueChanged.connect(
                    lambda value, m=marker_id: self._on_marker_size_override_changed(m, value)
                )
                self._data_table.setCellWidget(row, 5, spin)

            for cp in self._charuco_control_points():
                row = add_row("Board corner", cp.name, set(cp.obs), cp.world_xyz, "charuco")
                # corner_id (int, from "charuco_c{id}") for selection
                # highlighting in camera views (2026-08-15 follow-up) --
                # matches anchor_from_charuco_board's own naming, and
                # CharucoCornerObs.corner_id's own type (int), so the
                # equality check in _refresh_markers is exact.
                corner_id = int(cp.name.removeprefix("charuco_c"))
                self._data_table_row_info[row] = ("Board corner", corner_id)

            for cp in self._rig_control_points():
                # A "Load Markers…" config (Tier B, _rig_source ==
                # "scene_markers") reuses the same rig detector/anchor
                # mechanism as a genuine physical rig, but it isn't one --
                # labeling it "Rig corner" regardless of source was
                # confusing (Harri: saved only sized ArUco markers, no
                # rig, then loading that config into another capture
                # showed "Rig corner" rows, looking like a rig had somehow
                # been saved/loaded too). Distinguish by type, matching
                # every other _rig_source == "file" check in this class.
                if self._rig_source == "file":
                    kind, source = "Rig corner", (
                        f"rig:{self._rig_config.rig_id}" if self._rig_config is not None else "rig"
                    )
                else:
                    kind, source = "Loaded marker corner", (
                        self._rig_config.rig_id if self._rig_config is not None
                        else "loaded markers"
                    )
                row = add_row(kind, cp.name, set(cp.obs), cp.world_xyz, source)
                # (marker_id, corner_index), parsed from anchor_from_marker_rig's
                # own "rig_{marker_id}_c{corner_index}" naming -- drives both
                # selection highlighting in camera views and, for a
                # "Loaded marker corner" row, the detail pane's per-
                # corner/per-marker removal (2026-08-15 follow-up).
                self._data_table_row_info[row] = (kind, _parse_rig_corner_name(cp.name))

            for obs in self._cam_pos_obs:
                row = add_row(
                    "Cam pos obs", f"{obs.subject} seen by {obs.observer}",
                    {obs.observer}, None, "manual",
                )
                self._data_table_row_info[row] = ("Cam pos obs", (obs.observer, obs.subject))

            if self._selected_cp_idx is not None:
                for row, cp_idx in self._data_table_cp_rows.items():
                    if cp_idx == self._selected_cp_idx:
                        self._data_table.selectRow(row)
                        break
                else:
                    self._selected_cp_idx = None
        finally:
            self._data_table.blockSignals(False)
        self._refresh_detail_pane()

    def _on_data_table_selection_changed(self) -> None:
        row = self._data_table.currentRow()
        cp_idx = self._data_table_cp_rows.get(row)
        self._on_cp_selected(cp_idx if cp_idx is not None else -1)
        self._refresh_detail_pane()

    def _on_data_table_double_clicked(self, row: int, _col: int) -> None:
        cp_idx = self._data_table_cp_rows.get(row)
        if cp_idx is not None:
            self._rename_control_point(cp_idx)

    @staticmethod
    def _xyz_field_value(le: QLineEdit) -> float:
        """Parse one World-position QLineEdit, tolerating an incomplete
        in-progress edit (e.g. a bare "-") the QDoubleValidator still
        accepts as intermediate input."""
        try:
            return float(le.text())
        except ValueError:
            return 0.0

    def _on_cp_selected(self, row: int) -> None:
        self._selected_cp_idx = row if row >= 0 else None
        has_cp = self._selected_cp_idx is not None
        self._xyz_enabled.setEnabled(has_cp)
        if has_cp:
            cp = self._control_points[row]
            fixed = cp.world_xyz is not None
            self._xyz_enabled.setChecked(fixed)
            for le in (self._xyz_x, self._xyz_y, self._xyz_z):
                le.setEnabled(fixed)
            self._xyz_apply_btn.setEnabled(fixed)
            if fixed:
                self._xyz_x.setText(f"{cp.world_xyz[0]:.4f}")
                self._xyz_y.setText(f"{cp.world_xyz[1]:.4f}")
                self._xyz_z.setText(f"{cp.world_xyz[2]:.4f}")
        else:
            self._xyz_enabled.setChecked(False)
            for le in (self._xyz_x, self._xyz_y, self._xyz_z):
                le.setEnabled(False)
            self._xyz_apply_btn.setEnabled(False)
        self._refresh_markers()

    def _on_xyz_toggle(self, state: int) -> None:
        enabled = state == Qt.CheckState.Checked.value
        for le in (self._xyz_x, self._xyz_y, self._xyz_z):
            le.setEnabled(enabled)
        self._xyz_apply_btn.setEnabled(enabled)
        if not enabled and self._selected_cp_idx is not None:
            self._control_points[self._selected_cp_idx].world_xyz = None
            self._refresh_data_table()

    def _apply_xyz(self) -> None:
        if self._selected_cp_idx is None:
            return
        cp = self._control_points[self._selected_cp_idx]
        cp.world_xyz = np.array([
            self._xyz_field_value(self._xyz_x),
            self._xyz_field_value(self._xyz_y),
            self._xyz_field_value(self._xyz_z),
        ])
        self._refresh_data_table()

    # ------------------------------------------------------------------
    # Camera click → record observation
    # ------------------------------------------------------------------

    def _current_frame_for(self, vid: str) -> int:
        """Current scrub position for *vid*, or 0 for an image-only camera."""
        scrub = self._scrub_bars.get(vid)
        return scrub.current_frame if scrub is not None else 0

    def _on_cam_click(self, vid: str, x: float, y: float) -> None:
        if self._selected_cp_idx is None:
            return
        cp = self._control_points[self._selected_cp_idx]
        # Per docs/roadmap/features/extrinsics-improvements/
        # extrinsics-improvements-design.md, "Per-control-point, per-frame
        # observations": record whichever frame this camera is currently
        # scrubbed to, independently of every other camera and every other
        # control point. Re-placing this same point on this same camera at
        # a different scrub position overwrites frame_idx along with px/py.
        cp.obs[vid] = ObsPoint(frame_idx=self._current_frame_for(vid), px=x, py=y)
        self._refresh_data_table()
        self._refresh_markers()

    def _on_cam_pos_set(self, observer_vid: str, subject_label: str, x: float, y: float) -> None:
        """Called when the user drags a camera-position marker in observer_vid's view."""
        # Update or create a CamPosObs for this (observer, subject) pair.
        for obs in self._cam_pos_obs:
            if obs.observer == observer_vid and obs.subject == subject_label:
                obs.pixel = (x, y)
                break
        else:
            self._cam_pos_obs.append(CamPosObs(observer=observer_vid, subject=subject_label, pixel=(x, y)))
        # First list representation for cam-pos observations (UX Phase 7,
        # see docs/roadmap/features/extrinsics-improvements/
        # extrinsics-ux-redesign.md) -- previously only visible as an
        # image overlay.
        self._refresh_data_table()
        # Show a cyan user-placed marker on the observer's widget.
        w = self._cam_widgets.get(observer_vid)
        if w is not None:
            w.set_user_cam_pos_marker(subject_label, x, y)

    def _on_cam_context_menu(self, vid: str, pos) -> None:
        if self._selected_cp_idx is None or self._selected_cp_idx >= len(self._control_points):
            return
        cp = self._control_points[self._selected_cp_idx]
        if vid not in cp.obs:
            return
        from PySide6.QtWidgets import QMenu
        state = self._states_by_id.get(vid)
        label = state.label if state else vid
        menu = QMenu(self)
        action = menu.addAction(f"Remove '{cp.name}' from {label}")
        action.triggered.connect(lambda: self._remove_cp_from_camera(vid))
        w = self._cam_widgets[vid]
        menu.exec(w.mapToGlobal(pos))

    def _remove_cp_from_camera(self, vid: str) -> None:
        if self._selected_cp_idx is None or self._selected_cp_idx >= len(self._control_points):
            return
        cp = self._control_points[self._selected_cp_idx]
        cp.obs.pop(vid, None)
        self._refresh_data_table()
        self._refresh_markers()

    def _refresh_markers(self) -> None:
        # Whichever Data table row is currently selected (2026-08-15
        # follow-up: highlighting used to be CP-only, driven solely by
        # _selected_cp_idx; every row type now gets the same treatment --
        # see each block below for what "matches" means per type).
        sel_row = self._data_table.currentRow()
        sel_kind, sel_payload = self._data_table_row_info.get(sel_row, (None, None))

        for w in self._cam_widgets.values():
            w.clear_markers()
            w.set_selected_cam_pos_subject(None)
        for i, cp in enumerate(self._control_points):
            color = _CP_COLORS[i % len(_CP_COLORS)]
            is_selected = (i == self._selected_cp_idx)
            mlabel = cp.name if is_selected else ""
            for vid, obs in cp.obs.items():
                x, y = obs.px, obs.py
                if vid in self._cam_widgets:
                    self._cam_widgets[vid].add_marker(x, y, color, mlabel, selected=is_selected)
                    if is_selected:
                        self._cam_widgets[vid].set_selected_marker((x, y))
            # Reprojection marker (open circle+cross) if we have a 3D position
            xyz = self._cp_3d.get(cp.name)
            if xyz is None or self._result is None:
                continue
            for vid, w in self._cam_widgets.items():
                state = self._result.cameras.get(vid)
                if state is None or state.R is None:
                    continue
                pt_cam = state.R @ xyz + state.t.flatten()
                if pt_cam[2] <= 0:
                    continue  # behind this camera
                rvec, _ = cv2.Rodrigues(state.R)
                proj, _ = cv2.projectPoints(
                    xyz.reshape(1, 3), rvec, state.t.reshape(3, 1), state.K, np.zeros(4)
                )
                px_, py_ = proj.reshape(2)
                w.add_proj_marker(float(px_), float(py_), color, selected=is_selected)

        # ArUco marker corners (Phase 3) -- same clear/redraw pass as CPs
        # above (clear_markers() clears both, so they must share one pass
        # rather than each calling clear_markers() independently). A
        # selected "Marker" row highlights every corner of that whole
        # marker group, across every camera that saw it.
        for mg in self._marker_groups.values():
            is_selected_marker = sel_kind == "Marker" and mg.marker_id == sel_payload
            for vid, corners in mg.obs.items():
                w = self._cam_widgets.get(vid)
                if w is None:
                    continue
                for corner_idx, obs in corners.items():
                    label = mg.marker_id if corner_idx == 0 else ""
                    w.add_marker(
                        obs.px, obs.py, _ARUCO_MARKER_COLOR, label, selected=is_selected_marker,
                    )

        # ChArUco board corners (Phase 4) -- same shared clear/redraw pass.
        # Labeled only once (corner 0 across all cameras) to avoid clutter
        # from potentially dozens of corners. A selected "Board corner"
        # row highlights just that one corner (its own Data table row --
        # see _refresh_data_table), not the whole board.
        labeled_once = False
        for det in self._charuco_detections.values():
            for c in det.corners:
                w = self._cam_widgets.get(c.video_id)
                if w is None:
                    continue
                label = ""
                if not labeled_once:
                    label = "board"
                    labeled_once = True
                is_selected_corner = sel_kind == "Board corner" and c.corner_id == sel_payload
                w.add_marker(c.px, c.py, _CHARUCO_CORNER_COLOR, label, selected=is_selected_corner)

        # Rig / loaded-marker-config corners (Phase 8, Tier B) -- same
        # shared clear/redraw pass. A selected "Rig corner"/"Loaded
        # marker corner" row highlights just that one corner, same as
        # ChArUco above -- see _refresh_data_table for the (marker_id,
        # corner_index) payload both this and the detail pane's Remove
        # Corner/Remove Marker (2026-08-15 follow-up) key off.
        labeled_once_rig = False
        for vid, detections in self._rig_detections_by_camera.items():
            w = self._cam_widgets.get(vid)
            if w is None:
                continue
            for det in detections:
                for c in det.corners:
                    label = ""
                    if not labeled_once_rig:
                        label = "rig"
                        labeled_once_rig = True
                    is_selected_corner = (
                        sel_kind in ("Rig corner", "Loaded marker corner")
                        and sel_payload == (det.marker_id, c.corner_index)
                    )
                    w.add_marker(c.px, c.py, _RIG_MARKER_COLOR, label, selected=is_selected_corner)

        # Camera-position observations (UX Phase 7) -- separate drawing
        # mechanism (_user_cam_pos_markers, not _markers), so its own
        # highlight call rather than an add_marker(selected=...) above.
        if sel_kind == "Cam pos obs" and sel_payload is not None:
            observer, subject = sel_payload
            w = self._cam_widgets.get(observer)
            if w is not None:
                w.set_selected_cam_pos_subject(subject)

    # ------------------------------------------------------------------
    # ArUco marker detection (Phase 3)
    # ------------------------------------------------------------------

    def _current_default_size(self) -> float | None:
        """0 in the spin box means "unknown" -- see its tooltip."""
        value = self._aruco_default_size_spin.value()
        return value if value > 0 else None

    def _size_for_marker(self, marker_id: str) -> float | None:
        """Per-marker override, falling back to the default. ``mg.size`` is
        the authoritative value -- the Data table's per-marker "Size (m)"
        spinbox (UX Phase 7) is just a live editor of it, kept in sync by
        ``_on_marker_size_override_changed``. Reading it directly here
        (rather than scanning a table widget, as before UX Phase 7)
        works for a marker not yet in ``_marker_groups`` too (returns the
        default), same as an empty/zero override always did."""
        mg = self._marker_groups.get(marker_id)
        if mg is not None and mg.size:
            return mg.size
        return self._current_default_size()

    def _on_detect_aruco_clicked(self, vid: str) -> None:
        state = self._states_by_id.get(vid)
        if state is None or state.image is None:
            QMessageBox.warning(self, "Detect ArUco", "No image loaded for this camera yet.")
            return

        dictionary = self._aruco_dict_combo.currentText()
        detector = ArucoDetector(
            dictionary=dictionary,
            default_size=self._current_default_size(),
            min_marker_perimeter_rate=self._aruco_min_marker_pct_spin.value() / 100.0,
        )
        frame_idx = self._current_frame_for(vid)
        detections = detector.detect(state.image, video_id=vid, frame_idx=frame_idx)

        # A ChArUco board's own markers are ordinary ArUco markers of the
        # same dictionary, so "Detect ArUco" would otherwise also decode
        # every one of the board's ~N sub-markers as if they were separate
        # standalone markers, flooding the marker table. Exclude them only
        # when there is real evidence a board is actually in play in this
        # session (self._charuco_detections non-empty, i.e. "Detect
        # ChArUco" has genuinely found something) *and* the two panels
        # share a dictionary -- gating on detections-so-far, not just a
        # dictionary-combo match, avoids wrongly excluding low-numbered
        # ids just because both panels happen to still be at their default
        # dictionary with no ChArUco board actually used at all (a numeric
        # id collision with an *unused* board config is coincidental, not
        # the same physical marker).
        n_before = len(detections)
        if self._charuco_detections and dictionary == self._charuco_dict_combo.currentText():
            try:
                board_ids = self._make_charuco_detector().expected_marker_ids()
            except ValueError:
                # An invalid ChArUco board config (e.g. square_length <=
                # marker_length) shouldn't break plain ArUco detection --
                # this exclusion is a convenience, not the primary action
                # here. _on_detect_charuco_clicked() surfaces the same
                # error to the user when it's actually relevant.
                _log.warning(
                    "Skipping ChArUco marker-overlap exclusion: current "
                    "ChArUco board settings are invalid", exc_info=True
                )
            else:
                detections = [d for d in detections if d.marker_id not in board_ids]

        # A currently-loaded *physical* rig's own markers must never leak
        # into "Detect ArUco"'s output as if they were separate scattered
        # scene tags -- giving one a size here and letting it flow through
        # to scene_marker_bodies via "Save Markers…" creates a stale
        # "tag:<id>" row that silently goes wrong every time the rig is
        # relocated for a different capture (see status.md's 2026-08-12
        # "rig markers leaking into scene markers" entry -- this is the
        # fix). Exclude by (dictionary, marker_id), known exactly from the
        # loaded config, not guessed from a numeric coincidence like the
        # ChArUco case above. Only for source == "file": a "Load
        # Markers…" config's marker ids ARE ordinary scattered tags,
        # meant to stay redetectable/refreshable here.
        if self._rig_config is not None and self._rig_source == "file":
            rig_ids_for_dict = {
                mid for mid in self._rig_config.marker_corners
                if self._rig_config.marker_dictionaries.get(mid, "DICT_4X4_50") == dictionary
            }
            detections = [d for d in detections if d.marker_id not in rig_ids_for_dict]
        n_excluded = n_before - len(detections)

        # Re-resolve each detection's size against any existing per-marker
        # override *before* merging, so a marker already given a custom
        # size in the table keeps it rather than reverting to the default.
        for det in detections:
            size = self._size_for_marker(det.marker_id)
            merge_detections_into_groups(
                [det], self._marker_groups, size=size, dictionary=dictionary
            )

        self._refresh_data_table()
        self._refresh_markers()
        excl_str = f" ({n_excluded} belonging to the ChArUco board/rig excluded)" if n_excluded else ""
        self._status_label.setText(
            f"Detected {len(detections)} ArUco marker(s) in "
            f"{self._states_by_id[vid].label} (frame {frame_idx}){excl_str}."
        )

    def _on_clear_markers(self) -> None:
        self._marker_groups.clear()
        self._refresh_data_table()
        self._refresh_markers()

    def _on_detect_markers_bulk(self) -> None:
        """"Detect markers…" (button bar, 2026-08-14 follow-up): confirm
        dictionary/default-size/min-marker-% once, then run
        ``_on_detect_aruco_clicked`` across every camera that currently
        has an image -- the bulk counterpart to that per-camera button,
        which stays for redoing just one camera after scrubbing."""
        dlg = _DetectMarkersDialog(
            self._aruco_dict_combo.currentText(),
            self._aruco_default_size_spin.value(),
            self._aruco_min_marker_pct_spin.value(),
            self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._aruco_dict_combo.setCurrentText(dlg.dictionary())
        self._aruco_default_size_spin.setValue(dlg.default_size())
        self._aruco_min_marker_pct_spin.setValue(dlg.min_marker_pct())

        n_before = len(self._marker_groups)
        n_cameras = 0
        for state in self._states:
            if state.image is None:
                continue
            n_cameras += 1
            self._on_detect_aruco_clicked(state.video_id)
        n_after = len(self._marker_groups)
        self._status_label.setText(
            f"Detected markers across {n_cameras} camera(s) with an image "
            f"loaded: {n_after} marker group(s) ({n_after - n_before} new)."
        )

    def _on_marker_size_override_changed(self, marker_id: str, value: float) -> None:
        mg = self._marker_groups.get(marker_id)
        if mg is not None:
            mg.size = value if value > 0 else self._current_default_size()

    def _on_calib_rig_bulk(self) -> None:
        """"Calib rig…" (button bar, 2026-08-14 follow-up): pick a
        physical rig (file/registry) or confirm ChArUco board settings
        once, then load/detect/anchor -- the button-bar counterpart to
        "Load Config…"/"From Registry…" (removed from the sidebar) and
        to per-camera "Detect ChArUco" + "Set origin & axes" (which stay,
        for redoing one camera or re-anchoring after scrubbing)."""
        charuco_settings = {
            "dictionary": self._charuco_dict_combo.currentText(),
            "squares_x": self._charuco_squares_x_spin.value(),
            "squares_y": self._charuco_squares_y_spin.value(),
            "square_length": self._charuco_square_length_spin.value(),
            "marker_length": self._charuco_marker_length_spin.value(),
            "face_up": self._charuco_face_up_cb.isChecked(),
            "legacy_pattern": self._charuco_legacy_pattern_cb.isChecked(),
            "min_marker_pct": self._charuco_min_marker_pct_spin.value(),
        }
        dlg = _CalibRigDialog(
            self._conn,
            charuco_settings,
            self,
            physical_min_marker_pct=self._rig_min_marker_pct_spin.value(),
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        kind = dlg.result_kind()
        if kind == _CalibRigDialog.RESULT_FILE:
            self._rig_min_marker_pct_spin.setValue(dlg.physical_min_marker_pct())
            self._load_rig_config_from_path(dlg.file_path())
        elif kind == _CalibRigDialog.RESULT_REGISTRY:
            self._rig_min_marker_pct_spin.setValue(dlg.physical_min_marker_pct())
            self._load_rig_config_from_registry_row(dlg.registry_yaml(), dlg.registry_id())
        elif kind == _CalibRigDialog.RESULT_CHARUCO:
            settings = dlg.charuco_settings()
            self._charuco_dict_combo.setCurrentText(settings["dictionary"])
            self._charuco_squares_x_spin.setValue(settings["squares_x"])
            self._charuco_squares_y_spin.setValue(settings["squares_y"])
            self._charuco_square_length_spin.setValue(settings["square_length"])
            self._charuco_marker_length_spin.setValue(settings["marker_length"])
            self._charuco_face_up_cb.setChecked(settings["face_up"])
            self._charuco_legacy_pattern_cb.setChecked(settings["legacy_pattern"])
            self._charuco_min_marker_pct_spin.setValue(settings["min_marker_pct"])

            n_cameras = 0
            for state in self._states:
                if state.image is None:
                    continue
                n_cameras += 1
                self._on_detect_charuco_clicked(state.video_id)
            if self._charuco_detections:
                self._on_anchor_from_board()
                self._status_label.setText(
                    f"ChArUco board detected in {len(self._charuco_detections)}/"
                    f"{n_cameras} camera(s) with an image loaded, and anchored."
                )
            else:
                self._status_label.setText(
                    f"No ChArUco board found in any of {n_cameras} camera(s) "
                    f"with an image loaded."
                )

    # ------------------------------------------------------------------
    # ChArUco board detection + anchoring (Phase 4)
    # ------------------------------------------------------------------

    def _make_charuco_detector(self) -> CharucoDetector:
        return CharucoDetector(
            dictionary=self._charuco_dict_combo.currentText(),
            squares_x=self._charuco_squares_x_spin.value(),
            squares_y=self._charuco_squares_y_spin.value(),
            square_length=self._charuco_square_length_spin.value(),
            marker_length=self._charuco_marker_length_spin.value(),
            legacy_pattern=self._charuco_legacy_pattern_cb.isChecked(),
            min_marker_perimeter_rate=self._charuco_min_marker_pct_spin.value() / 100.0,
        )

    def _on_detect_charuco_clicked(self, vid: str) -> None:
        state = self._states_by_id.get(vid)
        if state is None or state.image is None:
            QMessageBox.warning(self, "Detect ChArUco", "No image loaded for this camera yet.")
            return

        frame_idx = self._current_frame_for(vid)
        try:
            detector = self._make_charuco_detector()
        except ValueError as exc:
            QMessageBox.warning(self, "Detect ChArUco", f"Invalid ChArUco board settings: {exc}")
            return
        detection = detector.detect(state.image, video_id=vid, frame_idx=frame_idx)
        if detection is None:
            self._status_label.setText(
                f"No ChArUco board detected in {state.label} (frame {frame_idx}). "
                f"If the board is definitely visible, try swapping Squares X/Y, "
                f"toggling \"Legacy pattern\", or adjusting \"Min marker size\" "
                f"(small in a full-resolution frame) before suspecting the board "
                f"itself -- see the app log for exactly which markers were found. "
                f"Note: lowering \"Min marker size\" too far can also break "
                f"detection (false-positive markers), not just too high a value."
            )
            return

        self._charuco_detections[vid] = detection
        self._refresh_charuco_status()
        self._refresh_markers()
        self._status_label.setText(
            f"Detected {len(detection.corners)} board corners in "
            f"{state.label} (frame {frame_idx})."
        )

    def _on_anchor_from_board(self) -> None:
        if not self._charuco_detections:
            QMessageBox.warning(
                self, "Set origin & axes",
                "Detect the ChArUco board in at least one camera first.",
            )
            return
        self._charuco_board_face_up = self._charuco_face_up_cb.isChecked()
        self._charuco_anchored = True
        self._refresh_charuco_status()
        self._refresh_markers()
        n_corners = len(self._charuco_control_points())
        n_detected = len(self._charuco_detections)
        n_total = len(self._states)
        msg = (
            f"World coordinate system anchored from the ChArUco board "
            f"({n_corners} corners across {n_detected}/{n_total} camera(s))."
        )
        if n_detected < n_total:
            missing = [
                s.label for s in self._states if s.video_id not in self._charuco_detections
            ]
            msg += (
                f" Cameras with NO detection yet ({', '.join(missing)}) will stay "
                f"unsolved from this board alone -- run \"Detect ChArUco\" under "
                f"them too, or rely on SIFT/other control points for them."
            )
        self._status_label.setText(msg)

    def _on_clear_charuco(self) -> None:
        self._charuco_detections.clear()
        self._charuco_anchored = False
        self._refresh_charuco_status()
        self._refresh_markers()

    def _refresh_charuco_status(self) -> None:
        self._refresh_data_table()
        if not self._charuco_detections:
            self._charuco_status_label.setText("No board detected yet.")
            return
        n_corners = len(self._charuco_control_points())
        n_detected = len(self._charuco_detections)
        n_total = len(self._states)
        state_str = "anchored (fixed world coordinates)" if self._charuco_anchored else "detected, not yet anchored"
        text = (
            f"Board {state_str}: {n_corners} corner(s) across "
            f"{n_detected}/{n_total} camera(s)."
        )
        if n_detected < n_total:
            missing = [
                s.label for s in self._states if s.video_id not in self._charuco_detections
            ]
            text += (
                f" No detection yet in: {', '.join(missing)} -- those camera(s) "
                f"will NOT solve from this board until you run \"Detect ChArUco\" "
                f"under them too."
            )
        self._charuco_status_label.setText(text)

    def _charuco_control_points(self) -> list[ControlPoint]:
        """Every detected board corner as a ControlPoint -- free until
        ``_on_anchor_from_board`` is clicked, fixed (``world_xyz`` set)
        afterward. Always freshly derived from the raw per-camera
        detections rather than cached, so there's no stale duplicate state
        to keep in sync (same pattern as ``_marker_groups``).
        """
        if self._charuco_anchored:
            return anchor_from_charuco_board(
                self._charuco_detections, board_face_up=self._charuco_board_face_up
            )
        cps: dict[int, ControlPoint] = {}
        for det in self._charuco_detections.values():
            for c in det.corners:
                cp = cps.get(c.corner_id)
                if cp is None:
                    cp = ControlPoint(name=f"charuco_c{c.corner_id}")
                    cps[c.corner_id] = cp
                cp.obs[c.video_id] = ObsPoint(frame_idx=c.frame_idx, px=c.px, py=c.py)
        return list(cps.values())

    # ------------------------------------------------------------------
    # Portable calibration rig detection + anchoring (Phase 8)
    # ------------------------------------------------------------------

    def _load_rig_config_from_path(self, path: str | Path) -> None:
        """Load a rig config from a marker body YAML file. Reached via
        the button bar's "Calib rig…" dialog -> "From file…"
        (``_on_calib_rig_bulk``, 2026-08-14 follow-up) -- used to have
        its own "Load Config…" sidebar button/wrapper
        (``_on_load_rig_config``, now removed) opening the file picker
        directly; split out from that wrapper originally so tests
        wouldn't need to mock ``QFileDialog`` to exercise it, which is
        exactly what let it survive that button's removal unchanged."""
        try:
            config = load_marker_body_yaml_file(str(path))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Load Rig Config", f"Could not load rig config: {exc}")
            return

        # Importing (not just loading in memory) registers this rig in the
        # session DB, content-addressed and idempotent
        # (manage_marker_body.import_marker_body, same convention as
        # skeletons) -- so the anchor this dialog produces can be persisted
        # to scene_marker_bodies on Accept with a real
        # marker_body_definition_id, the same as the CLI's `extrinsics
        # anchor-rig` command already does, rather than only ever existing
        # as an in-memory config. Not fatal if this fails (e.g. no write
        # access) -- detection/anchoring still works from the in-memory
        # config either way, just without DB persistence on Accept.
        try:
            definition_id = import_marker_body(self._conn, Path(path), name=config.rig_id)
        except Exception as exc:  # noqa: BLE001
            _log.warning("Could not import rig config into session DB: %s", exc, exc_info=True)
            definition_id = None

        self._apply_loaded_rig_config(config, definition_id=definition_id, source="file")

    def _load_rig_config_from_registry_row(
        self, yaml_content: str | None, definition_id: str | None
    ) -> None:
        """Load an already-imported rig straight from the session DB's
        ``marker_body_definitions`` -- covers a rig imported via
        `posetrak marker-body import` (or a prior GUI session). Reached
        via the button bar's "Calib rig…" dialog's Physical Rig tab
        (``_on_calib_rig_bulk``, 2026-08-14 follow-up), which builds its
        own inline registry table (``_CalibRigDialog._build_physical_tab``)
        rather than opening a separate nested picker -- the sidebar's old
        "From Registry…" button, its wrapper (``_on_load_rig_from_registry``),
        and the now-unused ``_RegistryRigPickerDialog`` it opened are all
        removed."""
        try:
            config = load_marker_body_yaml(yaml_content)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Load Rig From Registry", f"Could not load rig config: {exc}")
            return
        self._apply_loaded_rig_config(config, definition_id=definition_id, source="file")

    def _on_manage_scene_markers(self) -> None:
        """Open the view/delete dialog for this session's stored scene
        markers -- for pruning stale entries (e.g. a rig's own anchor row
        once it's been physically removed, or a moved tag), not something
        needed on every normal "Load Markers…" load. Lives in the
        "Markers" sidebar section (2026-08-15 follow-up)."""
        dlg = _SceneMarkerManagerDialog(self._conn, self._session_id, self)
        dlg.exec()

    def _on_manage_rigs(self) -> None:
        """Open the view/delete/import dialog for this session's rig
        registry (``marker_body_definitions``) -- the "Calibration rig
        setup" sidebar section's counterpart to "Manage markers…"
        (2026-08-15 follow-up, see ``_RigRegistryManagerDialog``)."""
        dlg = _RigRegistryManagerDialog(self._conn, self)
        dlg.exec()

    def _save_markers_items(self) -> list[tuple[str, str]]:
        """(label, note) pairs eligible for "Save Markers…" -- a
        file-sourced rig's own anchor, and any sized marker pose from the
        last solve. Mirrors the eligibility rule the old implicit
        Accept-time persistence used (see status.md's UX Phase 5 entry);
        manually-anchored control points aren't included yet (UX Phase 8/
        D2, deferred -- no reference-image mechanism to make them useful
        on reload)."""
        items: list[tuple[str, str]] = []
        if self._rig_anchored and self._rig_config is not None and self._rig_source == "file":
            items.append((f"rig:{self._rig_config.rig_id}", "primary anchor"))
        if self._result is not None:
            for marker_id in sorted(self._result.marker_poses):
                mg = self._marker_groups.get(marker_id)
                n_cams = len(mg.cameras_observing()) if mg is not None else 0
                note = "only 1 camera — check pose" if n_cams <= 1 else ""
                items.append((f"tag:{marker_id}", note))
        return items

    def _refresh_save_markers_button(self) -> None:
        self._save_markers_btn.setEnabled(bool(self._save_markers_items()))

    def _on_save_markers(self) -> None:
        items = self._save_markers_items()
        if not items:
            QMessageBox.warning(
                self, "Save Markers",
                "Nothing anchored to save yet -- anchor a rig, or solve "
                "with at least one sized marker, first.",
            )
            return
        dlg = _SaveMarkersDialog(items, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        selected = dlg.selected_labels()
        if not selected:
            self._status_label.setText("Save Markers: nothing selected, nothing saved.")
            return
        self._save_markers(dlg.group_name(), selected)

    def _save_markers(self, group_name: str, selected_labels: set[str]) -> None:
        """Persist the checked items from a "Save Markers…" dialog -- the
        same ``upsert_scene_marker_body`` calls ``_on_accept`` used to
        make implicitly, now an explicit, reviewable action (UX Phase 5).
        Works whether or not Accept has run yet: ``self._last_calib_id``
        is only set once Accept succeeds, and ``source_extrinsic_calibration_id``
        is nullable -- a marker saved straight after Solve, before
        Accept, just doesn't link to a calibration row yet.
        """
        calib_id = self._last_calib_id
        n_saved = 0
        if (
            self._rig_anchored and self._rig_config is not None
            and self._rig_source == "file"
            and f"rig:{self._rig_config.rig_id}" in selected_labels
        ):
            try:
                upsert_scene_marker_body(
                    self._conn, self._session_id, label=f"rig:{self._rig_config.rig_id}",
                    R=np.eye(3), t=np.zeros(3), group_name=group_name,
                    marker_body_definition_id=self._rig_definition_id, is_primary_anchor=True,
                    source_extrinsic_calibration_id=calib_id,
                )
                n_saved += 1
            except Exception as exc:  # noqa: BLE001
                _log.warning(
                    "Could not persist rig anchor to scene_marker_bodies: %s", exc, exc_info=True
                )

        if self._result is not None:
            for marker_id, mp in self._result.marker_poses.items():
                label = f"tag:{marker_id}"
                if label not in selected_labels:
                    continue
                mg = self._marker_groups.get(marker_id)
                dictionary = mg.dictionary if mg is not None else "DICT_4X4_50"
                try:
                    R, _ = cv2.Rodrigues(mp.rvec)
                    upsert_scene_marker_body(
                        self._conn, self._session_id, label=label,
                        R=R, t=mp.tvec, group_name=group_name,
                        marker_type="aruco", dictionary=dictionary, marker_id=marker_id,
                        marker_size=mp.size, source_extrinsic_calibration_id=calib_id,
                    )
                    n_saved += 1
                except Exception as exc:  # noqa: BLE001
                    _log.warning(
                        "Could not persist marker %s to scene_marker_bodies: %s",
                        marker_id, exc, exc_info=True,
                    )

        self._status_label.setText(f"Saved {n_saved} marker(s) as {group_name!r}.")

    def _confirm_replace_existing_anchor(self) -> bool:
        """Before loading a new rig/scene-marker config, warn if doing so
        would replace something already anchored from a *different*
        source -- a previously-loaded rig, or manually-anchored control
        points (``World Position``). Same principle CLAUDE.md's
        automation-vs-prior-state design section establishes elsewhere in
        this codebase: scope the check to the moment of the write, ask
        rather than silently deciding (UX Phase 5, see
        docs/roadmap/features/extrinsics-improvements/
        extrinsics-ux-redesign.md).

        Returns True if it's fine to proceed (nothing anchored yet, or
        the user confirmed replacing it).
        """
        manual_anchors = [cp for cp in self._control_points if cp.world_xyz is not None]
        if not self._rig_anchored and not manual_anchors:
            return True
        if self._rig_anchored and self._rig_config is not None:
            current = f"rig \"{self._rig_config.rig_id}\""
        else:
            current = f"{len(manual_anchors)} manually-anchored control point(s)"
        reply = QMessageBox.question(
            self, "Replace World-Frame Anchor",
            f"This will replace the current world-frame anchor ({current}). Continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _apply_loaded_rig_config(
        self, config: MarkerRigConfig, *, definition_id: str | None, source: str,
    ) -> bool:
        """Common tail for every way of loading a rig (file, registry
        pick, or reconstructed from scene markers): install the config/
        detector, then immediately detect it across every camera's
        current frame and anchor if found anywhere. Per user feedback,
        loading and anchoring used to be four separate clicks (load,
        detect under each camera, "Set origin & axes", solve) -- they now
        collapse into one for the common case where the rig is already
        visible in whatever frames are currently shown. The per-camera
        "Detect Rig" buttons and the "Anchor Rig" button remain as an
        explicit redo -- for one camera after scrubbing to a better
        frame, or for all of them at once.

        Returns False without changing anything if the dialog already
        has something anchored from a different source and the user
        declined to replace it (``_confirm_replace_existing_anchor`` --
        UX Phase 5, see docs/roadmap/features/extrinsics-improvements/
        extrinsics-ux-redesign.md); callers that show their own follow-up
        status message should skip it when this returns False.
        """
        if not self._confirm_replace_existing_anchor():
            return False

        self._rig_config = config
        self._rig_detector = MarkerRigDetector(
            config, min_marker_perimeter_rate=self._rig_min_marker_pct_spin.value() / 100.0,
        )
        self._rig_definition_id = definition_id
        self._rig_source = source
        self._rig_detections_by_camera = {}
        self._rig_anchored = False
        # A per-corner/per-marker removal (2026-08-15 follow-up) is
        # specific to the config it was made against -- a freshly loaded
        # one (even a reload of "the same" rig/group) starts clean.
        self._rig_excluded_corners = set()
        self._rig_excluded_markers = set()

        # If "Detect ArUco" already ran before this rig was loaded, any of
        # its own markers picked up there (no exclusion existed to stop
        # it -- see _on_detect_aruco_clicked) are sitting in
        # _marker_groups as if they were ordinary scattered tags. Purge
        # them now so a stale/moving-target "tag:<id>" row can't reach
        # scene_marker_bodies on Accept regardless of click order.
        if source == "file":
            for mid in list(self._marker_groups):
                mg = self._marker_groups[mid]
                if mid in config.marker_corners and config.marker_dictionaries.get(
                    mid, "DICT_4X4_50"
                ) == mg.dictionary:
                    del self._marker_groups[mid]
            self._refresh_data_table()

        self._detect_and_anchor_rig(show_warnings=False)
        return True

    def _on_load_rig_from_scene_markers(self) -> None:
        """Pick which named group of this session's already-persisted
        scattered tags to re-anchor from (design doc section 9 Tier B,
        and its 2026-08-12 addendum -- see status.md's "how do I select
        which scene markers" entry): with markers from several rooms
        potentially stored in one session, loading everything
        indiscriminately would mix rooms together and silently let
        colliding marker ids from different rooms clobber each other.

        Always named as of UX Phase 5 (see docs/roadmap/features/
        extrinsics-improvements/extrinsics-ux-redesign.md) -- there is no
        ungrouped fallback anymore; if nothing has ever been saved via
        "Save Markers…" (or the CLI's `anchor-rig`/`reanchor --name`),
        this just says so.
        """
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            named_groups = list_scene_marker_group_names(self._conn, self._session_id)
        finally:
            self._conn.row_factory = old_factory

        if not named_groups:
            QMessageBox.warning(
                self, "Load Markers",
                "No saved marker configurations for this session yet. Use "
                "\"Save Markers…\" after anchoring a capture to create one.",
            )
            return

        dlg = _SceneMarkerGroupPickerDialog(named_groups, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._load_rig_config_from_scene_marker_group(dlg.selected_group_name())

    def _load_rig_config_from_scene_marker_group(self, group_name: str) -> None:
        """The group-selection-taking half of
        ``_on_load_rig_from_scene_markers``, split out so it doesn't
        require mocking ``_SceneMarkerGroupPickerDialog`` to exercise or
        reuse. Reconstructs a virtual rig config from one named group's
        stored tags -- the CLI's `extrinsics reanchor --name` command
        does the identical query/construction; see its docstring. No
        physical rig or config file needed: once loaded, this uses
        exactly the same detect/anchor buttons and
        ``anchor_from_marker_rig`` call as a real rig does.
        """
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            rows = list_scene_marker_bodies_by_group(self._conn, self._session_id, group_name)
        finally:
            self._conn.row_factory = old_factory

        if not rows:
            QMessageBox.warning(
                self, "Load Markers", f"No scene markers found in group {group_name!r}.",
            )
            return

        marker_corners: dict[str, np.ndarray] = {}
        marker_dictionaries: dict[str, str] = {}
        for row in rows:
            R = np.array(struct.unpack("<9d", bytes(row["R"]))).reshape(3, 3)
            t = np.array(struct.unpack("<3d", bytes(row["t"])))
            local = marker_local_corners(row["marker_size"])
            marker_corners[row["marker_id"]] = (R @ local.T).T + t
            marker_dictionaries[row["marker_id"]] = row["dictionary"]

        config = MarkerRigConfig(
            rig_id=f"scene markers ({group_name})", marker_corners=marker_corners,
            marker_dictionaries=marker_dictionaries,
        )
        if not self._apply_loaded_rig_config(config, definition_id=None, source="scene_markers"):
            return  # user declined to replace the existing anchor
        self._status_label.setText(
            f"Loaded {len(marker_corners)} previously-known scene marker(s) from "
            f"group {group_name!r} for re-anchoring. {self._status_label.text()}"
        )

    def _on_rig_min_marker_pct_changed(self, _value: float) -> None:
        if self._rig_config is not None:
            self._rig_detector = MarkerRigDetector(
                self._rig_config,
                min_marker_perimeter_rate=self._rig_min_marker_pct_spin.value() / 100.0,
            )

    def _on_detect_rig_clicked(self, vid: str) -> None:
        """Redetect the rig in one camera only, e.g. after scrubbing to a
        different frame. Doesn't require a separate re-anchor afterwards
        if the rig is already anchored -- ``_rig_control_points()`` reads
        ``_rig_detections_by_camera`` live on every call, so this camera's
        updated detection is picked up by the very next Solve."""
        if self._rig_detector is None:
            QMessageBox.warning(self, "Detect Rig", "Load a rig config first.")
            return
        state = self._states_by_id.get(vid)
        if state is None or state.image is None:
            QMessageBox.warning(self, "Detect Rig", "No image loaded for this camera yet.")
            return
        frame_idx = self._current_frame_for(vid)
        detections = self._rig_detector.detect(state.image, video_id=vid, frame_idx=frame_idx)
        self._rig_detections_by_camera[vid] = detections
        self._refresh_rig_status()
        self._refresh_markers()
        self._status_label.setText(
            f"Detected {len(detections)} rig marker(s) in {state.label} (frame {frame_idx})."
        )

    def _detect_and_anchor_rig(self, *, show_warnings: bool) -> str:
        """Detect the loaded rig across every camera's current frame and,
        if found anywhere, anchor the world coordinate system from it --
        the combined "Anchor Rig" action (also run automatically right
        after loading a rig config; see ``_apply_loaded_rig_config``).
        Always redetects fresh in every camera, so re-running it after
        scrubbing several cameras to better frames is also how to redo
        the whole rig in one click, not just the newly-loaded case.

        Returns the resulting status message (also shown in the status
        label); callers that want to prefix it with their own context
        (e.g. "Loaded N scene markers…") can read it back.
        """
        if self._rig_config is None or self._rig_detector is None:
            msg = "Load a rig config first."
            if show_warnings:
                QMessageBox.warning(self, "Anchor Rig", msg)
            return msg

        n_detected = 0
        for state in self._states:
            if state.image is None:
                continue
            frame_idx = self._current_frame_for(state.video_id)
            detections = self._rig_detector.detect(
                state.image, video_id=state.video_id, frame_idx=frame_idx
            )
            self._rig_detections_by_camera[state.video_id] = detections
            if detections:
                n_detected += 1
        n_total = len(self._states)

        if n_detected == 0:
            self._rig_anchored = False
            self._refresh_rig_status()
            self._refresh_markers()
            msg = (
                "The rig wasn't detected in any camera's current frame. Scrub "
                "to a frame where it's visible, then click \"Anchor Rig\" "
                "again (or \"Detect Rig\" under one camera to try just that one)."
            )
            if show_warnings:
                QMessageBox.warning(self, "Anchor Rig", msg)
            self._status_label.setText(msg)
            return msg

        # A physical rig (Tier A) set up to anchor this capture is
        # normally visible to several cameras at once; one glimpsed by
        # only a single stray camera is often left-over clutter from an
        # earlier capture instead of this capture's intended anchor (see
        # status.md's 2026-08-12 "moved rig" entry) -- refuse to
        # auto-commit below the configured minimum. Doesn't apply to a
        # "Load Markers…" config (Tier B): individually re-anchoring
        # from just one already-known tag is the expected, common case
        # there, not a red flag. Clamped to how many cameras this dialog
        # actually has -- requiring more cameras than exist can never be
        # satisfied, so it would otherwise silently defeat a genuinely
        # small (1- or 2-camera) rig, not just a spuriously-visible one.
        min_cameras = (
            min(self._rig_min_cameras_spin.value(), n_total) if self._rig_source == "file" else 1
        )
        if n_detected < min_cameras:
            self._rig_anchored = False
            self._refresh_rig_status()
            self._refresh_markers()
            msg = (
                f"Rig detected in only {n_detected}/{n_total} camera(s), below "
                f"the minimum of {min_cameras} required to auto-anchor -- this "
                f"is often a leftover/misplaced rig rather than this capture's "
                f"intended anchor. If it's genuinely correct here, lower "
                f"\"Min cameras to anchor\" and click \"Anchor Rig\" again."
            )
            if show_warnings:
                QMessageBox.warning(self, "Anchor Rig", msg)
            self._status_label.setText(msg)
            return msg

        self._rig_anchored = True
        self._refresh_rig_status()
        self._refresh_markers()
        cps = self._rig_control_points()
        msg = f"Rig anchored: {len(cps)} corner(s) across {n_detected}/{n_total} camera(s)."
        if n_detected < n_total:
            cams_with_detection = [v for v, d in self._rig_detections_by_camera.items() if d]
            missing = [s.label for s in self._states if s.video_id not in cams_with_detection]
            msg += (
                f" No detection in: {', '.join(missing)} -- scrub to a frame "
                f"showing the rig there and use \"Detect Rig\" under that "
                f"camera, or rely on SIFT/other control points for it."
            )
        self._status_label.setText(msg)
        return msg

    def _on_anchor_from_rig(self) -> None:
        self._detect_and_anchor_rig(show_warnings=True)

    def _on_clear_rig(self) -> None:
        self._rig_detections_by_camera = {}
        self._rig_anchored = False
        self._refresh_rig_status()
        self._refresh_markers()

    def _refresh_rig_status(self) -> None:
        self._refresh_save_markers_button()
        self._refresh_data_table()
        if self._rig_config is None:
            self._rig_status_label.setText("No rig config loaded.")
            return
        cams_with_detection = [v for v, d in self._rig_detections_by_camera.items() if d]
        n_cams = len(cams_with_detection)
        n_total = len(self._states)
        if n_cams == 0:
            self._rig_status_label.setText(
                f"Rig \"{self._rig_config.rig_id}\" loaded "
                f"({len(self._rig_config.marker_corners)} marker(s) known) -- "
                f"not yet detected in any camera."
            )
            return
        state_str = "anchored (fixed world coordinates)" if self._rig_anchored else "detected, not yet anchored"
        text = f"Rig \"{self._rig_config.rig_id}\" {state_str}: {n_cams}/{n_total} camera(s) have a detection."
        if self._rig_anchored:
            n_corners = len(self._rig_control_points())
            text = (
                f"Rig \"{self._rig_config.rig_id}\" {state_str}: {n_corners} corner(s) "
                f"across {n_cams}/{n_total} camera(s)."
            )
        if n_cams < n_total:
            missing = [s.label for s in self._states if s.video_id not in cams_with_detection]
            text += f" No detection yet in: {', '.join(missing)}."
        self._rig_status_label.setText(text)

    def _rig_control_points(self) -> list[ControlPoint]:
        """Every detected rig corner, fixed to its already-known world_xyz,
        minus any corner/marker removed via the detail pane's "Remove
        Corner"/"Remove Marker" (2026-08-15 follow-up, ``_rig_excluded_corners``/
        ``_rig_excluded_markers`` -- filters here rather than mutating
        ``_rig_detections_by_camera``/``_rig_config`` so a later "Anchor
        Rig"/reload doesn't need to know about the exclusion separately;
        this is the single place solving and display both read from).

        Unlike ``_charuco_control_points()``, there is no free/unanchored
        intermediate state -- see ``_build_rig_group``'s docstring for why.
        """
        if not self._rig_anchored or self._rig_config is None:
            return []
        cps = anchor_from_marker_rig(self._rig_detections_by_camera, self._rig_config)
        if not self._rig_excluded_corners and not self._rig_excluded_markers:
            return cps
        result = []
        for cp in cps:
            key = _parse_rig_corner_name(cp.name)
            if key is None:
                result.append(cp)
                continue
            marker_id, _corner_idx = key
            if key in self._rig_excluded_corners or marker_id in self._rig_excluded_markers:
                continue
            result.append(cp)
        return result

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------

    def _on_solve(self) -> None:
        if self._solve_thread and self._solve_thread.isRunning():
            return
        for s in self._states:
            if s.video_id not in self._locked_cameras and s.video_id not in self._excluded_cameras:
                s.R = None
                s.t = None
        for w in self._cam_widgets.values():
            w.set_calib_status(None)
        self._cp_3d = {}
        self._refresh_markers()

        self._solve_btn.setVisible(False)
        self._cancel_btn.setVisible(True)
        self._cancel_btn.setEnabled(True)
        self._accept_btn.setEnabled(False)
        self._status_label.setText("Starting…")

        cp_only = not self._sift_check.isChecked()
        active_states = [s for s in self._states if s.video_id not in self._excluded_cameras]
        all_cps = self._control_points + self._charuco_control_points() + self._rig_control_points()
        self._solve_thread = _SolveThread(
            active_states, all_cps,
            cam_pos_obs=self._cam_pos_obs or None,
            marker_groups=list(self._marker_groups.values()) or None,
            refine_intrinsics=self._refine_intrinsics or None,
            locked_cameras=self._locked_cameras or None,
            cp_only=cp_only,
            pnp_ransac_px=self._ransac_px_spin.value(),
            parent=self,
        )
        self._solve_thread.finished.connect(self._on_solve_done)
        self._solve_thread.error_occurred.connect(self._on_solve_error)
        self._solve_thread.progress.connect(self._status_label.setText)
        self._solve_thread.cancelled.connect(self._on_solve_cancelled)
        self._solve_thread.start()

    def _on_cancel_solve(self) -> None:
        if self._solve_thread and self._solve_thread.isRunning():
            self._solve_thread.cancel()
            self._cancel_btn.setEnabled(False)
            self._status_label.setText("Cancelling…")

    def _on_solve_cancelled(self) -> None:
        self._solve_btn.setVisible(True)
        self._cancel_btn.setVisible(False)
        self._cancel_btn.setEnabled(True)
        self._status_label.setText("Solve cancelled.")

    def _on_solve_done(self, result: CalibResult) -> None:
        self._result = result
        self._sift_matches = result.pair_matches
        self._solve_btn.setVisible(True)
        self._cancel_btn.setVisible(False)
        self._refresh_save_markers_button()
        # Marker rows' World position column only has something to show
        # once a solve has produced marker_poses (UX Phase 7).
        self._refresh_data_table()
        n_total = len(result.cameras)
        n_solved = n_total - len(result.unsolved)

        lines = [f"Solved: {n_solved}/{n_total} cameras"]
        for vid, stats in result.reprojection_errors.items():
            s = result.cameras[vid]
            cp_stats = result.cp_reprojection_errors.get(vid)
            cp_str = (f"  | CP: {cp_stats['mean']:.2f} ± {cp_stats['std']:.2f} px"
                      f" (max {cp_stats['max']:.1f}, n={cp_stats['n']})"
                      if cp_stats else "")
            lines.append(
                f"  {s.label}: {stats['mean']:.2f} ± {stats['std']:.2f} px"
                f"  (max {stats['max']:.1f}, n={stats['n']}){cp_str}"
            )
        if result.unsolved:
            lines.append(
                f"  Disconnected: {', '.join(result.unsolved)}"
                f" — add control points shared with a solved camera to connect them."
            )
        if result.marker_poses:
            for marker_id, mp in sorted(result.marker_poses.items()):
                lines.append(
                    f"  Marker {marker_id}: rms {mp.rms_reprojection_px:.2f} px"
                )
        self._status_label.setText("\n".join(lines))
        self._accept_btn.setEnabled(n_solved > 0)

        for vid in self._excluded_cameras:
            if vid in self._cam_widgets:
                self._cam_widgets[vid].set_calib_status("Excluded")

        for vid, cb in self._lock_cbs.items():
            s = result.cameras.get(vid)
            has_pose = s is not None and s.R is not None
            cb.setEnabled(has_pose)
            if not has_pose:
                cb.blockSignals(True)
                cb.setChecked(False)
                cb.blockSignals(False)
                self._locked_cameras.discard(vid)

        # Compute triangulated 3D positions for all CPs (for reprojection markers)
        self._cp_3d = {}
        state_by_id = result.cameras
        for cp in self._control_points:
            if cp.world_xyz is not None:
                self._cp_3d[cp.name] = cp.world_xyz.astype(np.float64)
                continue
            solved_obs = []
            for vid, obs in cp.obs.items():
                px, py = obs.px, obs.py
                s = state_by_id.get(vid)
                if s is None or s.R is None:
                    continue
                pts_u = _undistort_pts(np.array([[px, py]], dtype=np.float32), s)
                solved_obs.append((vid, float(pts_u[0, 0]), float(pts_u[0, 1])))
            if len(solved_obs) < 2:
                continue
            A_rows = []
            for vid, px, py in solved_obs:
                P = _proj_matrix(state_by_id[vid])
                A_rows.append(px * P[2] - P[0])
                A_rows.append(py * P[2] - P[1])
            A = np.array(A_rows, dtype=np.float64)
            _, _, Vt = np.linalg.svd(A)
            h = Vt[-1]
            if abs(h[3]) > 1e-10:
                self._cp_3d[cp.name] = (h[:3] / h[3]).astype(np.float64)

        self._refresh_markers()
        self._refresh_cam_pos_table()
        self._refresh_cam_pos_markers()

        # Update per-camera badges; clear any stale SIFT overlays and highlights
        self._hov_vid = None
        self._hov_3d_pts = []
        self._hov_cam_pt_idx = {}
        for state in self._states:
            vid = state.video_id
            if vid not in self._cam_widgets:
                continue
            w = self._cam_widgets[vid]
            w.set_sift_overlay(None)
            w.set_sift_highlight(None, None)
            if vid in result.unsolved:
                w.set_calib_status("Disconnected", error=True)
            elif vid in result.reprojection_errors:
                err = result.reprojection_errors[vid]["mean"]
                w.set_calib_status(f"err {err:.2f} px", error=err > 5.0)
            else:
                w.set_calib_status(None)

    def _refresh_cam_pos_table(self) -> None:
        """Populate the camera-positions table from current state R/t values."""
        cp_errors = self._result.cp_reprojection_errors if self._result else {}
        self._cam_pos_table.setRowCount(len(self._states))
        for row, s in enumerate(self._states):
            name_item = QTableWidgetItem(s.label)
            if s.R is None:
                self._cam_pos_table.setItem(row, 0, name_item)
                for col in range(1, 5):
                    item = QTableWidgetItem("—")
                    item.setForeground(QColor(150, 150, 150))
                    self._cam_pos_table.setItem(row, col, item)
                continue
            C = -s.R.T @ s.t.flatten()
            z_ok = C[2] > -0.1
            color = QColor(30, 140, 30) if z_ok else QColor(180, 40, 40)
            name_item.setForeground(color)
            self._cam_pos_table.setItem(row, 0, name_item)
            for col, val in enumerate([C[0], C[1], C[2]], start=1):
                item = QTableWidgetItem(f"{val:.3f}")
                item.setForeground(color)
                self._cam_pos_table.setItem(row, col, item)
            err = cp_errors.get(s.video_id)
            if err:
                err_item = QTableWidgetItem(
                    f"{err['mean']:.1f} ± {err['std']:.1f} px  (max {err['max']:.0f})"
                )
                err_item.setForeground(QColor(180, 40, 40) if err["mean"] > 5.0 else QColor(30, 140, 30))
            else:
                err_item = QTableWidgetItem("—")
                err_item.setForeground(QColor(150, 150, 150))
            self._cam_pos_table.setItem(row, 4, err_item)
        self._cam_pos_table.setVisible(True)

    def _refresh_cam_pos_markers(self) -> None:
        """Project each solved camera's world position into every other camera's view."""
        solved = [(s, -s.R.T @ s.t.flatten()) for s in self._states if s.R is not None]
        for s in self._states:
            w = self._cam_widgets.get(s.video_id)
            if w is None or s.R is None:
                continue
            rvec, _ = cv2.Rodrigues(s.R)
            h_img, w_img = s.image.shape[:2] if s.image is not None else (0, 0)
            for other, C in solved:
                if other.video_id == s.video_id:
                    continue
                # Check camera is in front (positive z in this camera's frame)
                p_cam = s.R @ C + s.t.flatten()
                if p_cam[2] <= 0:
                    continue
                proj, _ = cv2.projectPoints(
                    C.reshape(1, 3), rvec, s.t.reshape(3, 1), s.K, np.zeros(4)
                )
                px, py = proj.reshape(2)
                if not (np.isfinite(px) and np.isfinite(py)):
                    continue
                if w_img > 0 and not (0 <= px < w_img and 0 <= py < h_img):
                    continue
                w.add_cam_pos_marker(float(px), float(py), other.label)

    def _on_load_from_db(self) -> None:
        """Pick an existing calibration from the DB and load it into the current states."""
        rows = self._conn.execute(
            f"SELECT id, calibrated_at, method, rms_error, {_EXTRINSIC_SOLVE_RANGE_SQL}"
            " FROM extrinsic_calibrations"
            " WHERE session_id = ?"
            " ORDER BY calibrated_at DESC",
            (self._session_id,),
        ).fetchall()
        if not rows:
            QMessageBox.information(self, "Load from DB", "No calibrations found for this session.")
            return

        # Picker dialog
        dlg = QDialog(self)
        dlg.setWindowTitle("Select Calibration")
        dlg.setMinimumWidth(420)
        combo = QComboBox()
        for r in rows:
            rms = f"  rms={r['rms_error']:.3f}" if r["rms_error"] is not None else ""
            combo.addItem(
                f"{r['calibrated_at']}  [{r['method'] or '?'}]{r['solve_range'] or ''}{rms}  ({r['id'][:8]}…)",
                r["id"],
            )
        btn_ok = QPushButton("Load")
        btn_cancel = QPushButton("Cancel")
        btn_ok.clicked.connect(dlg.accept)
        btn_cancel.clicked.connect(dlg.reject)
        dlg_btns = QHBoxLayout()
        dlg_btns.addWidget(btn_ok)
        dlg_btns.addWidget(btn_cancel)
        dlg_lay = QVBoxLayout(dlg)
        dlg_lay.addWidget(QLabel("Choose calibration to inspect:"))
        dlg_lay.addWidget(combo)
        dlg_lay.addLayout(dlg_btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        calib_id = combo.currentData()
        entries = self._conn.execute(
            "SELECT ci.label, ee.R, ee.t"
            " FROM extrinsic_entries ee"
            " JOIN camera_instances ci ON ci.id = ee.camera_instance_id"
            " WHERE ee.extrinsic_calibration_id = ?",
            (calib_id,),
        ).fetchall()

        label_to_state = {s.label: s for s in self._states}
        loaded = 0
        for entry in entries:
            s = label_to_state.get(entry["label"])
            if s is None:
                continue
            R = np.array(struct.unpack("<9d", entry["R"])).reshape(3, 3)
            t = np.array(struct.unpack("<3d", entry["t"])).reshape(3, 1)
            s.R = R
            s.t = t
            loaded += 1

        if loaded == 0:
            QMessageBox.warning(self, "Load from DB", "No cameras matched the stored calibration.")
            return

        # Clear unsolved cameras if they weren't in this calibration
        calib_labels = {e["label"] for e in entries}
        for s in self._states:
            if s.label not in calib_labels:
                s.R = None
                s.t = None

        # Recompute CP 3D positions so reprojection markers appear
        if self._control_points:
            self._cp_3d = {}
            for cp in self._control_points:
                if cp.world_xyz is not None:
                    self._cp_3d[cp.name] = cp.world_xyz.astype(np.float64)

        self._refresh_markers()
        self._refresh_cam_pos_table()
        self._refresh_cam_pos_markers()

        # Update per-camera error badges using CP errors only
        from app.setup.extrinsics_solver import compute_cp_errors
        cp_errs = compute_cp_errors(self._states, self._control_points) if self._control_points else {}
        for s in self._states:
            w = self._cam_widgets.get(s.video_id)
            if w is None:
                continue
            if s.R is None:
                w.set_calib_status("Disconnected", error=True)
            elif s.video_id in cp_errs:
                err = cp_errs[s.video_id]["mean"]
                w.set_calib_status(f"err {err:.2f} px", error=err > 5.0)
            else:
                w.set_calib_status(None)

        # Refresh the stored result's cp errors so the table has data
        if self._result is not None:
            self._result.cp_reprojection_errors.update(cp_errs)
            self._refresh_cam_pos_table()

        self._status_label.setText(
            f"Loaded calibration from DB: {loaded}/{len(self._states)} cameras.  "
            f"CP reprojection errors shown in table."
        )
        _log.info("Loaded calibration %s from DB (%d cameras)", calib_id[:8], loaded)

    def _on_cam_hover(self, vid: str, entered: bool) -> None:
        """Show/hide SIFT feature overlay when hovering over a camera image.

        The hovered camera shows its actual observed SIFT feature positions.
        Other cameras show the actual matched feature positions (from obs_dict),
        not reprojections — so diamonds in all cameras are real pixel measurements.
        """
        if not entered or self._result is None:
            self._hov_vid = None
            self._hov_3d_pts = []
            self._hov_cam_pt_idx = {}
            for w in self._cam_widgets.values():
                w.set_sift_overlay(None)
                w.set_sift_highlight(None, None)
            return

        self._hov_vid = vid
        self._hov_3d_pts = []
        hov_obs_self: list[tuple[float, float]] = []
        for xyz, obs in self._result.points_3d:
            if vid in obs:
                self._hov_3d_pts.append((xyz, obs))
                hov_obs_self.append(obs[vid])

        if not self._hov_3d_pts:
            self._hov_vid = None
            self._hov_cam_pt_idx = {}
            for w in self._cam_widgets.values():
                w.set_sift_overlay(None)
                w.set_sift_highlight(None, None)
            return

        self._hov_cam_pt_idx = {}
        for v, w in self._cam_widgets.items():
            state = self._result.cameras.get(v)
            if state is None or state.R is None:
                w.set_sift_overlay(None)
                self._hov_cam_pt_idx[v] = []
                continue

            if v == vid:
                # Hovered camera: actual observed positions (already collected)
                pts = np.array(hov_obs_self, dtype=np.float32)
                self._hov_cam_pt_idx[v] = list(range(len(self._hov_3d_pts)))
            else:
                # Other cameras: show actual matched positions for shared 3D points
                pairs = [
                    (obs[v], i)
                    for i, (_, obs) in enumerate(self._hov_3d_pts)
                    if v in obs
                ]
                if pairs:
                    pts = np.array([p for p, _ in pairs], dtype=np.float32)
                    self._hov_cam_pt_idx[v] = [i for _, i in pairs]
                else:
                    pts = None
                    self._hov_cam_pt_idx[v] = []

            w.set_sift_overlay(pts if pts is not None and len(pts) > 0 else None)

    def _on_sift_feature_hovered(self, vid: str, idx: int) -> None:
        """Highlight one SIFT feature across all cameras.

        In every camera: magenta X = reprojected 3D position.
        In cameras that observed this feature: orange crosshair = actual observation.
        Dashed line = residual between observed and reprojected.
        """
        if idx < 0 or self._result is None:
            for w in self._cam_widgets.values():
                w.set_sift_highlight(None, None)
            return

        # Map diamond index in camera vid → index into _hov_3d_pts
        cam_idx_list = self._hov_cam_pt_idx.get(vid, [])
        if idx >= len(cam_idx_list):
            return
        hov3d_idx = cam_idx_list[idx]
        xyz_world, obs_dict = self._hov_3d_pts[hov3d_idx]
        xyz_arr = xyz_world.reshape(1, 3)

        for v, w in self._cam_widgets.items():
            state = self._result.cameras.get(v)
            if state is None or state.R is None or state.t is None:
                w.set_sift_highlight(None, None)
                continue

            pts_cam = (state.R @ xyz_arr.T).T + state.t.flatten()
            if pts_cam[0, 2] <= 0:
                w.set_sift_highlight(None, None)
                continue
            fx, fy = state.K[0, 0], state.K[1, 1]
            cx, cy = state.K[0, 2], state.K[1, 2]
            proj_x = fx * pts_cam[0, 0] / pts_cam[0, 2] + cx
            proj_y = fy * pts_cam[0, 1] / pts_cam[0, 2] + cy
            proj_pos = np.array([[proj_x, proj_y]], dtype=np.float32)

            obs_pos = None
            if v in obs_dict:
                ox, oy = obs_dict[v]
                obs_pos = np.array([[ox, oy]], dtype=np.float32)

            w.set_sift_highlight(obs_pos, proj_pos)

    def _on_solve_error(self, msg: str) -> None:
        self._solve_btn.setVisible(True)
        self._cancel_btn.setVisible(False)
        self._status_label.setText(f"Error: {msg}")

    # ------------------------------------------------------------------
    # Accept → write to DB
    # ------------------------------------------------------------------

    def _on_accept(self) -> None:
        if self._result is None:
            return
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            rows = self._conn.execute(
                "SELECT id, label FROM camera_instances"
            ).fetchall()
        finally:
            self._conn.row_factory = old_factory
        label_to_id = {r["label"]: r["id"] for r in rows}

        try:
            calib_id = write_extrinsics_to_db(
                self._result, self._conn, self._session_id, label_to_id
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Write failed", str(exc))
            return

        # Scene-marker persistence used to happen here implicitly (only
        # if a name happened to be typed into a text field). UX Phase 5
        # (see docs/roadmap/features/extrinsics-improvements/
        # extrinsics-ux-redesign.md) replaced that with the explicit
        # "Save Markers…" action (_on_save_markers) -- track this
        # calibration's id so Save Markers can link to it if used after
        # Accept; it works before Accept too (using the last solve's
        # result directly), in which case this stays whatever it was.
        self._last_calib_id = calib_id

        if self._shot_ids:
            with self._conn:
                self._conn.executemany(
                    "UPDATE captures SET extrinsic_calibration_id = ? WHERE id = ?",
                    [(calib_id, sid) for sid in self._shot_ids],
                )
                # Persist any per-camera intrinsics selection changes.
                for state in self._states:
                    combo = self._intrinsics_combos.get(state.video_id)
                    if combo is None:
                        continue
                    selected_calib_id = combo.currentData()
                    if not selected_calib_id:
                        continue
                    for shot_id in self._shot_ids:
                        self._conn.execute(
                            "UPDATE capture_videos SET intrinsics_calibration_id = ?"
                            " WHERE shot_id = ? AND camera_instance_id = ("
                            "  SELECT id FROM camera_instances WHERE label = ?)",
                            (selected_calib_id, shot_id, state.label),
                        )

        self.imported.emit(calib_id)
        self.accept()

    def done(self, result: int) -> None:  # noqa: N802
        """Shut down any per-camera video scrub bars before the dialog closes.

        Covers accept, reject, and the window-close button alike, since
        QDialog funnels all of them through ``done()``. Without this, a
        VideoScrubBar's FrameReader QThread can still be running when Qt
        destroys the (parented) widget tree, which aborts the process.
        """
        for scrub in self._scrub_bars.values():
            scrub.unload()
        super().done(result)


# ---------------------------------------------------------------------------
# Status-first entry point (UX Phase 2, see docs/roadmap/features/
# extrinsics-improvements/extrinsics-ux-redesign.md) -- replaces
# unconditionally launching a TOML-editing screen ("Extrinsics…" used to
# always open ExtrinsicsImportDialog directly) with a status view first:
# what's solved, then explicit actions to change that.
# ---------------------------------------------------------------------------


class ExtrinsicsStatusDialog(QDialog):
    """Per-camera solved/not-solved status for a session's extrinsics,
    with explicit actions to (re)calibrate rather than dropping straight
    into a TOML-import screen regardless of whether the user has a TOML
    at all.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        shot_ids: list[str] | None = None,
        parent=None,
        *,
        registry_conn: sqlite3.Connection | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Extrinsics")
        self.setMinimumSize(520, 360)
        self._conn = conn
        self._registry_conn = registry_conn
        self._session_id = session_id
        self._shot_ids = shot_ids or []

        self._summary_label = QLabel()
        self._summary_label.setWordWrap(True)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Camera", "Position (m)", "Source"])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        calibrate_btn = QPushButton("Calibrate…")
        calibrate_btn.setToolTip(
            "Run the GUI-native calibration workflow (scrub video, detect "
            "markers/rig, solve)."
        )
        calibrate_btn.clicked.connect(self._on_calibrate)
        box_btn = QPushButton("Calibrate from box video…")
        box_btn.setToolTip(
            "Solve all cameras from a video of a handheld calibration box that is carried "
            "through the scene and set down."
        )
        box_btn.clicked.connect(self._on_box_video)
        wand_btn = QPushButton("Calibrate from wand video…")
        wand_btn.setToolTip(
            "Review a wand-video extrinsics candidate, confirm a measured floor stop, "
            "then store or explicitly apply it."
        )
        wand_btn.setEnabled(registry_conn is not None)
        wand_btn.clicked.connect(self._on_wand_video)
        import_btn = QPushButton("Import TOML…")
        import_btn.setToolTip("Import a Pose2Sim calibration TOML file.")
        import_btn.clicked.connect(self._on_import_toml)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)

        btn_row = QHBoxLayout()
        btn_row.addWidget(calibrate_btn)
        btn_row.addWidget(box_btn)
        btn_row.addWidget(wand_btn)
        btn_row.addWidget(import_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._summary_label)
        layout.addWidget(self._table, 1)
        layout.addLayout(btn_row)

        self._refresh()

    def _refresh(self) -> None:
        old_factory = self._conn.row_factory
        self._conn.row_factory = sqlite3.Row
        try:
            # Resolve via captures.extrinsic_calibration_id for *this*
            # capture -- the exact FK run_tracker.py resolves -- not "the
            # most recently calibrated row anywhere in the session".
            # Calibrating a sibling capture (e.g. the one right after this
            # one) used to make this dialog show that capture's solved
            # camera positions here even though this capture was never
            # itself linked to it, so a checkmark-fixed CapturePanel button
            # could still open a dialog claiming cameras were solved
            # (caught live, 2026-08-16 -- same root cause as the button
            # fix, different call site).
            calib = None
            if self._shot_ids:
                placeholders = ",".join("?" for _ in self._shot_ids)
                calib_ids = {
                    r[0] for r in self._conn.execute(
                        f"SELECT DISTINCT extrinsic_calibration_id FROM captures "
                        f"WHERE id IN ({placeholders}) "
                        f"AND extrinsic_calibration_id IS NOT NULL",
                        self._shot_ids,
                    ).fetchall()
                }
                if calib_ids:
                    # In practice shot_ids is always a single capture (the
                    # only caller passes shot_ids=[capture_id]); if it ever
                    # covers several captures linked to different
                    # calibrations, showing any one of them is a reasonable
                    # fallback for a status display.
                    calib = self._conn.execute(
                        f"SELECT id, calibrated_at, method, {_EXTRINSIC_SOLVE_RANGE_SQL} FROM extrinsic_calibrations "
                        "WHERE id = ?",
                        (next(iter(calib_ids)),),
                    ).fetchone()
            # Scoped to cameras with a video in *this* capture, not every
            # camera the session has ever registered -- extrinsics are
            # session-wide, but which cameras are actually relevant to
            # look at here is this capture's own camera set.
            if self._shot_ids:
                placeholders = ",".join("?" for _ in self._shot_ids)
                cams = self._conn.execute(
                    f"SELECT DISTINCT ci.id, ci.label FROM capture_videos cv "
                    f"JOIN camera_instances ci ON ci.id = cv.camera_instance_id "
                    f"WHERE cv.shot_id IN ({placeholders}) ORDER BY ci.label",
                    self._shot_ids,
                ).fetchall()
            else:
                cams = []
            entries: dict[str, sqlite3.Row] = {}
            if calib is not None:
                for row in self._conn.execute(
                    "SELECT camera_instance_id, R, t FROM extrinsic_entries "
                    "WHERE extrinsic_calibration_id = ?",
                    (calib["id"],),
                ).fetchall():
                    entries[row["camera_instance_id"]] = row
        finally:
            self._conn.row_factory = old_factory

        n_total = len(cams)
        n_solved = len(entries)
        if calib is None:
            self._summary_label.setText("No extrinsics calibration linked to this capture yet.")
        else:
            date = (calib["calibrated_at"] or "")[:10]
            method = (calib["method"] or "?") + (calib["solve_range"] or "")
            self._summary_label.setText(
                f"{n_solved} / {n_total} camera(s) solved  ·  {method}  ·  {date}"
            )

        self._table.setRowCount(n_total)
        for i, cam in enumerate(cams):
            self._table.setItem(i, 0, QTableWidgetItem(cam["label"]))
            entry = entries.get(cam["id"])
            if entry is not None:
                R = np.array(struct.unpack("<9d", bytes(entry["R"]))).reshape(3, 3)
                t = np.array(struct.unpack("<3d", bytes(entry["t"])))
                C = -R.T @ t  # camera center in world coords, same convention as write_extrinsics_to_db's callers
                pos_text = f"{C[0]:+.2f}, {C[1]:+.2f}, {C[2]:+.2f}"
                source = (calib["method"] or "?") if calib is not None else "?"
            else:
                pos_text = "—"
                source = "not solved"
            self._table.setItem(i, 1, QTableWidgetItem(pos_text))
            self._table.setItem(i, 2, QTableWidgetItem(source))

    def _on_calibrate(self) -> None:
        _open_auto_calibrate_dialog(
            self, self._conn, self._session_id, self._shot_ids,
            lambda _calib_id: self._refresh(),
        )

    def _on_box_video(self) -> None:
        if not self._shot_ids:
            QMessageBox.warning(self, "No capture", "No capture available to calibrate.")
            return
        from app.setup.box_video_dialog import BoxVideoDialog
        BoxVideoDialog(self._conn, self._session_id, self._shot_ids[0], parent=self).exec()
        self._refresh()

    def _on_wand_video(self) -> None:
        if not self._shot_ids:
            QMessageBox.warning(self, "No capture", "No capture available to calibrate.")
            return
        if self._registry_conn is None:
            QMessageBox.warning(self, "Registry unavailable", "Open the session through the setup application.")
            return
        from app.setup.wand_extrinsics_dialog import WandExtrinsicsDialog
        WandExtrinsicsDialog(
            self._conn, self._registry_conn, self._session_id, self._shot_ids, parent=self,
        ).exec()
        self._refresh()

    def _on_import_toml(self) -> None:
        dlg = ExtrinsicsImportDialog(self._conn, self._session_id, self._shot_ids, parent=self)
        dlg.exec()
        self._refresh()


# ---------------------------------------------------------------------------
# Core widget
# ---------------------------------------------------------------------------


class ExtrinsicsImportWidget(QWidget):
    """File picker + camera matching table + import button."""

    imported = Signal(str)  # extrinsic_calibration_id

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._conn: sqlite3.Connection | None = None
        self._session_id: str | None = None
        self._shot_ids: list[str] = []
        self._cam_keys: list[str] = []
        self._toml_names: dict[str, str] = {}
        self._toml_path: Path | None = None
        self._instances: list[sqlite3.Row] = []

        # ---- File row ----
        # This widget is purely TOML import as of UX Phase 3 (see
        # docs/roadmap/features/extrinsics-improvements/
        # extrinsics-ux-redesign.md) -- the GUI-native, video-scrubbing
        # workflow used to also launch from here ("Auto-calibrate…"), but
        # now routes exclusively through ExtrinsicsStatusDialog's
        # "Calibrate…" button (UX Phase 2), the same shared
        # _open_auto_calibrate_dialog() helper either way.
        self._path_label = QLabel("No file selected.")
        self._path_label.setStyleSheet("color: grey;")
        browse_btn = QPushButton("Browse TOML…")
        browse_btn.clicked.connect(self._browse)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("TOML file:"))
        file_row.addWidget(self._path_label, 1)
        file_row.addWidget(browse_btn)

        # ---- Existing calibrations info ----
        self._existing_label = QLabel()
        self._existing_label.setStyleSheet("color: #555; font-size: 11px;")
        self._existing_label.setVisible(False)

        # ---- Matching table ----
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["TOML entry", "Name in file", "Session camera"])
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(100)

        match_box = QGroupBox("Camera assignment")
        match_layout = QVBoxLayout(match_box)
        match_layout.addWidget(
            QLabel("Assign each TOML camera entry to a camera instance in the session.")
        )
        match_layout.addWidget(self._table)

        # ---- Status / error ----
        self._status_label = QLabel()
        self._status_label.setWordWrap(True)
        self._status_label.setVisible(False)

        # ---- Import button ----
        self._import_btn = QPushButton("Import")
        self._import_btn.setEnabled(False)
        self._import_btn.clicked.connect(self._do_import)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(self._import_btn)

        # ---- Layout ----
        root = QVBoxLayout(self)
        root.addLayout(file_row)
        root.addWidget(self._existing_label)
        root.addWidget(match_box)
        root.addWidget(self._status_label)
        root.addLayout(btn_row)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_session(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        shot_ids: list[str] | None = None,
    ) -> None:
        """Supply session connection and ID.  Safe to call multiple times."""
        self._conn = conn
        self._session_id = session_id
        self._shot_ids = shot_ids or []
        self._instances = self._load_instances()
        self._refresh_existing_label()
        self._rebuild_table()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Pose2Sim calibration TOML", "", "TOML files (*.toml);;All files (*)"
        )
        if path:
            self._load_toml(Path(path))

    def _do_import(self) -> None:
        self._set_status(None)
        if self._conn is None or self._session_id is None:
            self._set_status("No session open.", error=True)
            return

        assignment: dict[str, str] = {}
        for row_idx in range(self._table.rowCount()):
            cam_key = self._table.item(row_idx, 0).text()
            combo: QComboBox = self._table.cellWidget(row_idx, 2)
            instance_id = combo.currentData()
            if instance_id is not None:
                assignment[cam_key] = instance_id

        if not assignment:
            self._set_status("Assign at least one camera before importing.", error=True)
            return

        dupes = [iid for iid in assignment.values() if list(assignment.values()).count(iid) > 1]
        if dupes:
            self._set_status("Each session camera can only be assigned to one TOML entry.", error=True)
            return

        try:
            result = import_extrinsics(
                self._conn,
                self._session_id,
                self._toml_path,
                assignment,
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Import failed: {exc}", error=True)
            return

        n = len(result.camera_instance_ids)
        msg = f"Imported {n} camera{'s' if n != 1 else ''}."
        if result.skipped:
            msg += f"  Skipped: {', '.join(sorted(result.skipped))}."

        self._refresh_existing_label()
        QMessageBox.information(self, "Import successful", msg)
        self.imported.emit(result.extrinsic_calibration_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _load_instances(self) -> list[sqlite3.Row]:
        if self._conn is None:
            return []
        return self._conn.execute(
            "SELECT ci.id, ci.label, ci.serial_number,"
            "       COALESCE(cm.model_name, '') AS model_name"
            " FROM camera_instances ci"
            " LEFT JOIN camera_models cm ON cm.id = ci.camera_model_id"
            " ORDER BY ci.label"
        ).fetchall()

    def _refresh_existing_label(self) -> None:
        if self._conn is None:
            self._existing_label.setVisible(False)
            return
        rows = self._conn.execute(
            f"SELECT id, calibrated_at, method, {_EXTRINSIC_SOLVE_RANGE_SQL} FROM extrinsic_calibrations"
            " ORDER BY calibrated_at DESC"
        ).fetchall()
        if not rows:
            self._existing_label.setVisible(False)
            return
        parts = [f"{r['calibrated_at']}  [{r['method'] or '?'}]{r['solve_range'] or ''}  {r['id'][:8]}…" for r in rows]
        self._existing_label.setText("Existing calibrations: " + " | ".join(parts))
        self._existing_label.setVisible(True)

    def _instance_display(self, row: sqlite3.Row) -> str:
        parts: list[str] = []
        if row["model_name"]:
            parts.append(row["model_name"])
        if row["label"]:
            parts.append(row["label"])
        if row["serial_number"]:
            parts.append(f"S/N {row['serial_number']}")
        return "  —  ".join(parts) if parts else row["id"][:8]

    def _load_toml(self, path: Path) -> None:
        self._set_status(None)
        try:
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"Cannot read TOML: {exc}", error=True)
            return

        cam_keys = sorted(
            (k for k in raw if k.startswith("cam") and k != "metadata"),
            key=lambda k: int(k[3:]) if k[3:].isdigit() else float("inf"),
        )
        if not cam_keys:
            self._set_status("No camera sections (cam1, cam2, …) found in TOML.", error=True)
            return

        self._toml_path = path
        self._cam_keys = cam_keys
        self._toml_names = {k: str(raw[k].get("name", "")) for k in cam_keys}

        self._path_label.setText(path.name)
        self._path_label.setToolTip(str(path))
        self._path_label.setStyleSheet("")

        self._rebuild_table()
        self._import_btn.setEnabled(True)

    def _rebuild_table(self) -> None:
        self._table.setRowCount(0)
        if not self._cam_keys:
            return

        used_ids: set[str] = set()
        for row_idx, cam_key in enumerate(self._cam_keys):
            self._table.insertRow(row_idx)

            key_item = QTableWidgetItem(cam_key)
            key_item.setFlags(key_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(row_idx, 0, key_item)

            toml_name = self._toml_names.get(cam_key, "")
            name_item = QTableWidgetItem(toml_name if toml_name else "—")
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(row_idx, 1, name_item)

            combo = QComboBox()
            combo.addItem("(unassigned)", None)
            for inst in self._instances:
                combo.addItem(self._instance_display(inst), inst["id"])

            best = self._auto_match(cam_key, toml_name, used_ids)
            if best is not None:
                idx = combo.findData(best)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                    used_ids.add(best)

            self._table.setCellWidget(row_idx, 2, combo)

    def _auto_match(self, cam_key: str, toml_name: str, used_ids: set[str]) -> str | None:
        """Return instance id that best matches this TOML entry, or None."""
        candidates = [i for i in self._instances if i["id"] not in used_ids]
        if not candidates:
            return None

        if toml_name:
            name_lower = toml_name.lower()
            matches = [
                i for i in candidates
                if name_lower in i["label"].lower() or i["label"].lower() in name_lower
            ]
            if len(matches) == 1:
                return matches[0]["id"]

        if len(self._cam_keys) == len(self._instances):
            pos = self._cam_keys.index(cam_key)
            if pos < len(candidates):
                return candidates[pos]["id"]

        return None

    def _set_status(self, msg: str | None, *, error: bool = False) -> None:
        if msg is None:
            self._status_label.setVisible(False)
            return
        self._status_label.setText(msg)
        self._status_label.setStyleSheet("color: red;" if error else "color: green;")
        self._status_label.setVisible(True)


# ---------------------------------------------------------------------------
# Wizard page
# ---------------------------------------------------------------------------


class ExtrinsicsPage(QWizardPage):
    """Wizard page 4 — calibrate or import extrinsics (optional step).

    Hosts the same "Calibrate…" entry point as ``ExtrinsicsStatusDialog``
    (via the shared ``_open_auto_calibrate_dialog`` launcher) alongside
    ``ExtrinsicsImportWidget`` for TOML import — before this, the wizard
    page only wrapped ``ExtrinsicsImportWidget``, which dropped its own
    "Auto-calibrate…" button when the GUI-native workflow moved behind
    ``ExtrinsicsStatusDialog`` (UX Phase 3), leaving the wizard with no
    way to launch calibration at all (caught in e2e testing, 2026-08-21).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setTitle("Extrinsic Calibration")
        self.setSubTitle(
            "Calibrate camera positions from video, or import a Pose2Sim "
            "cameras.toml. This step is optional — you can do it later from "
            "the pose window."
        )
        self._conn: sqlite3.Connection | None = None
        self._session_id: str | None = None
        self._shot_ids: list[str] = []

        calibrate_btn = QPushButton("Calibrate…")
        calibrate_btn.setToolTip(
            "Run the GUI-native calibration workflow (scrub video, detect "
            "markers/rig, solve)."
        )
        calibrate_btn.clicked.connect(self._on_calibrate)
        calib_row = QHBoxLayout()
        calib_row.addWidget(calibrate_btn)
        calib_row.addStretch()

        self._widget = ExtrinsicsImportWidget()
        self._widget.imported.connect(self._on_imported)
        layout = QVBoxLayout(self)
        layout.addLayout(calib_row)
        layout.addWidget(self._widget)

    def initializePage(self) -> None:  # noqa: N802
        wiz = self.wizard()
        self._conn = getattr(wiz, "session_conn", None)
        self._session_id = getattr(wiz, "session_id", None)
        self._shot_ids = getattr(wiz, "new_shot_ids", [])
        if self._conn is not None and self._session_id is not None:
            self._widget.set_session(self._conn, self._session_id, self._shot_ids)

    def _on_calibrate(self) -> None:
        if self._conn is None or self._session_id is None:
            return
        _open_auto_calibrate_dialog(
            self, self._conn, self._session_id, self._shot_ids, self._on_imported,
        )

    def _on_imported(self, calib_id: str) -> None:
        wiz = self.wizard()
        conn = getattr(wiz, "session_conn", None)
        shot_ids: list[str] = getattr(wiz, "new_shot_ids", [])
        if conn is None or not shot_ids:
            return
        with conn:
            conn.executemany(
                "UPDATE captures SET extrinsic_calibration_id = ? WHERE id = ?",
                [(calib_id, sid) for sid in shot_ids],
            )

    def isComplete(self) -> bool:  # noqa: N802
        return True


# ---------------------------------------------------------------------------
# Standalone dialog
# ---------------------------------------------------------------------------


class ExtrinsicsImportDialog(QDialog):
    """Dialog for importing extrinsics outside the wizard (e.g. pose window)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        shot_ids: list[str] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Extrinsic Calibration")
        self.setMinimumWidth(560)

        self._conn = conn
        self._shot_ids = shot_ids or []

        self._widget = ExtrinsicsImportWidget()
        self._widget.set_session(conn, session_id, self._shot_ids)
        self._widget.imported.connect(self._on_imported)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._widget)
        layout.addWidget(buttons)

    def _on_imported(self, calib_id: str) -> None:
        if not self._shot_ids:
            return
        with self._conn:
            self._conn.executemany(
                "UPDATE captures SET extrinsic_calibration_id = ? WHERE id = ?",
                [(calib_id, sid) for sid in self._shot_ids],
            )
