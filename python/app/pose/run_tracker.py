# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""run_tracker.py — Widget and dialog for running the posetrak tracker binary."""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml
from PySide6.QtCore import QEvent, QPoint, QProcess, QRect, QSettings, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStyle,
    QStyleOptionComboBox,
    QStyleOptionTab,
    QStylePainter,
    QTabBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.fine_timing import FineTiming, SkipButton
from app.pose.run_markers import DotSubject, MarkersBox
from app.ui.numeric_input import DecimalSpinBox, IntSpinBox, NumericLineEdit, parse_decimal
from posetrak.cli.track import (
    RunTiming,
    _get_sequence_cameras,
    _uses_window_choice,
    prepare_window_choice,
    resolve_run_timing,
    sync_config_argument,
    window_choice_problem,
)
from posetrak.db.db import open_session
from posetrak.db.manage_config import (
    BASELINE_CONFIG_ID,
    BASELINE_CONFIG_VALUES,
    edit_config,
    list_configs,
    resolve_default_tracker_config,
    run_anchor_config,
    set_default_tracker_config,
)
from posetrak.db.manage_person import list_persons
from posetrak.db.manage_skeleton import skeleton_yaml
from posetrak.db.run_status import fail_cancelled_runs, tracking_run_ids
from posetrak.db.sync_repository import SyncConfigRepository
from posetrak.db.trial_sync import (
    labels_with_extrinsics,
    last_tracked_skeleton,
    sequence_run_info,
    timing_name,
)
from posetrak.db.manage_subject import subject_id_for_sequence
from posetrak.markers.placements import has_dot_slots, load_set
from posetrak.skeleton.binding import missing_pose_model_message, missing_pose_models
from posetrak.subject.calibrations import calibration_in_use
from posetrak.tracker.runner import DotInputs, MultiPersonResult, PersonRunSpec, TrackerResult, default_binary_path
from posetrak.tracker.runner import binary_build_type, binary_problem, describe_version, is_debug_build
from posetrak.tracker.runner import known_binaries, newest_binary
from posetrak.tracker.runner import run_multi_person_tracker as _run_multi_person_tracker
from posetrak.tracker.runner import run_tracker as _run_tracker
from posetrak.tracker.subjects import (
    DotChoice,
    apply_strict_mask,
    default_placement_set,
    dot_inputs,
    independence_warnings,
    joint_problem,
    pin_segmentation,
    sequence_dot_runs,
    subject_spec,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS_DIR = _REPO_ROOT / "python" / "tools"
_DEFAULT_BINARY = default_binary_path()
_CHOOSE_SKELETON = "(choose)"

# Adaptive process noise (Phase 1) joint gain scopes -- prototyping only.
#
# A single body-wide joint gain over-loosens fast-but-normal limb motion while
# barely engaging for the slower torso motion it's meant to help (see
# docs/roadmap/features/adaptive-process-noise/). Scoping by literal joint name
# rather than skeleton group: existing skeleton YAMLs only define one "main"
# group spanning the whole body, and this is prototyping-stage -- adding a
# finer group split to every person's skeleton file isn't worth it until we
# know whether joint-scoped gain is actually the right fix. Matches the
# "reallusion-no-waist"-style joint names currently in use; revisit (or make
# this configurable) if other skeleton naming shows up.
#
# Three anatomical scopes, not two: distal joints (wrist, ankle) are more
# accurate but move faster than proximal ones (elbow, knee, shoulder, hip), so
# lumping all limb joints into one "arms" scope with one reference velocity
# either over-loosens the fast distal joints or under-engages for the slower
# proximal ones. Torso (spine/neck/head) stays its own scope since it's slower
# again and was the original motivation for Mechanism A in the first place.
ADAPTIVE_NOISE_CORE_JOINTS: list[str] = ["spine1", "spine2", "neck1", "neck2", "head"]

ADAPTIVE_NOISE_PROXIMAL_JOINTS: list[str] = [
    f"{part}.{side}"
    for side in ("L", "R")
    for part in ["shoulder", "upper_arm", "forearm", "thigh", "shin"]
]

_FINGER_CHAINS = ["f_index", "f_middle", "f_ring", "f_pinky", "thumb"]
ADAPTIVE_NOISE_DISTAL_JOINTS: list[str] = [
    f"{part}.{side}" for side in ("L", "R") for part in ["hand", "foot", "toe"]
] + [
    f"{chain}.{segment:02d}.{side}"
    for side in ("L", "R")
    for chain in _FINGER_CHAINS
    for segment in (1, 2, 3)
]

# NIS-feedback (Mechanism B) "limbs" scope -- prototyping only, same rationale as
# ADAPTIVE_NOISE_CORE_JOINTS above. Deliberately the complement of that list
# (everything excluded from the core joint gain, i.e. proximal + distal
# combined): the natural allocation is Mechanism A+B for core, B-only for limbs
# as a safety net where core's own gain doesn't apply -- see
# docs/roadmap/features/adaptive-process-noise/adaptive-process-noise-design.md,
# "Mechanism B", *Case 3*. Kept as one combined bucket for the reactive
# safety net even though Mechanism A's proactive gain is now split finer.
NIS_FEEDBACK_LIMB_JOINTS: list[str] = (
    ADAPTIVE_NOISE_PROXIMAL_JOINTS + ADAPTIVE_NOISE_DISTAL_JOINTS
)

# Pose regularization (kinematic redundancy) Phase 1 chain -- prototyping only, see
# docs/roadmap/features/pose-regularization/pose-regularization-design.md. Scoped to
# spine1/spine2 per that note's Phase 1; extend only if the same pattern is confirmed
# on other chains (e.g. neck).
POSE_REG_SPINE_CHAIN: list[str] = ["spine1", "spine2"]

# Hierarchical solver (docs/roadmap/features/hierarchical-solver/
# hierarchical-solver-design.md) per-stage tuning overrides: tracker_config_stages
# columns that build_stage_tracker_config() (src/tracking/hierarchical_solver.cpp)
# actually applies. min_inliers_ratio/max_innovation_norm exist as DB columns but
# have no TrackerConfig field to receive them yet -- deliberately not exposed here
# so the UI never implies they do something.
_STAGE_OVERRIDE_COLUMNS: list[tuple[str, str]] = [
    ("process_noise_std", "Process σ"),
    ("process_noise_vel_std", "Proc-vel σ"),
    ("velocity_half_life_s", "Vel half-life"),
    ("pose_noise_std", "Pose σ"),
    ("calib_noise_std", "Calib σ"),
    ("outlier_threshold", "Outlier thr"),
    ("init_joint_std", "Init-joint σ"),
    ("init_velocity_std", "Init-vel σ"),
]


def discover_stage_groups(conn: sqlite3.Connection, skeleton_ids: list[str]) -> list[str]:
    """Group names with a freeflyer_joint declared, across the given skeletons'
    own groups: YAML sections -- the hierarchical-solver child-stage candidates.
    Union across skeletons, first-seen order; skeletons sharing the usual
    HandL/HandR naming convention just union to the same two names.
    """
    seen: dict[str, None] = {}
    for skel_id in skeleton_ids:
        row = conn.execute(
            "SELECT yaml_content FROM skeletons WHERE id=?", (skel_id,)
        ).fetchone()
        if row is None:
            continue
        try:
            skel = yaml.safe_load(row[0]) or {}
        except yaml.YAMLError:
            continue
        for group in skel.get("groups") or []:
            if group.get("freeflyer_joint"):
                seen.setdefault(group["name"], None)
    return list(seen.keys())

# Soft joint-limit repulsion Phase 1 scope -- prototyping only, see
# docs/roadmap/features/soft-joint-limits/soft-joint-limits-design.md. Scoped to the
# joints diagnosed as overshooting their own ball-joint limits during a fast bilateral
# motion; extend only if the same saturation pattern is confirmed on other joints.
SOFT_LIMIT_JOINT_NAMES: list[str] = ["upper_arm.L", "upper_arm.R"]


# ---------------------------------------------------------------------------
# Numeric field widget
# ---------------------------------------------------------------------------
# Most tracker-config values are plain text fields rather than spin boxes: a
# std-dev or noise scale the user types has no natural step size. See
# docs/roadmap/features/configuration-improvements/
# config-improvements-design.md, B2. Small, bounded counts are spin boxes.


def _numeric(mn: float, mx: float, decimals: int) -> NumericLineEdit:
    """A tracker-config field; TrackerConfigWidget gives it its initial value."""
    return NumericLineEdit(0.0, mn, mx, decimals)


# ---------------------------------------------------------------------------
# Horizontal-text tab bar (for a West-positioned QTabWidget)
# ---------------------------------------------------------------------------


class _ElidedComboBox(QComboBox):
    """Combo box of a table cell whose long names, many alike at the start, elide in the middle.

    The box keeps the distinctive end of the chosen name, shows the whole name (and the item's own tooltip) on
    hover, and opens a list wide enough for its longest name.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(14)

    def paintEvent(self, _event) -> None:
        painter = QStylePainter(self)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        field = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                            QStyle.SubControl.SC_ComboBoxEditField, self)
        option.currentText = self.fontMetrics().elidedText(option.currentText, Qt.TextElideMode.ElideMiddle,
                                                           field.width())
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            text, own = self.currentText(), self.currentData(Qt.ItemDataRole.ToolTipRole)
            self.setToolTip(text if not own or own == text else f"{text}\n{own}")
        return super().event(event)

    def showPopup(self) -> None:
        widest = max((self.fontMetrics().horizontalAdvance(self.itemText(i)) for i in range(self.count())), default=0)
        self.view().setMinimumWidth(widest + 40)  # room for the scroll bar and the item margins
        super().showPopup()


class _HorizontalTabBar(QTabBar):
    """QTabBar for a West-positioned QTabWidget whose tab labels still read
    left-to-right, instead of Qt's default of rotating tab text 90 degrees
    to fit a vertical strip.

    Plain ``setTabPosition(QTabWidget.West)`` gives a vertical strip of
    tabs, which is what was asked for (all tab names visible down the left
    side, like Blender's or Visual Studio's settings dialogs) -- but Qt
    also rotates each tab's *text* to run bottom-to-top by default, which
    means only a few characters of a longer tab name fit before the tab's
    (fixed, content-driven) height runs out, and most of a wide dialog's
    height goes unused. Blender/VS keep the tab *shape* vertical but the
    *label* horizontal. Achieving that isn't exposed as a QTabWidget/QTabBar
    property -- it needs overriding tabSizeHint() (report a shape as if this
    were a horizontal, North-positioned bar, so there's enough width for
    upright text) and paintEvent() (draw each tab's shape normally, but
    rotate the *painter* -90° only while drawing that tab's label, so the
    label paints upright inside the rotated-to-vertical tab). This is a
    well-known Qt/PySide recipe, not project-specific cleverness.
    """

    def tabSizeHint(self, index: int):
        size = super().tabSizeHint(index)
        size.transpose()
        return size

    def paintEvent(self, event) -> None:
        painter = QStylePainter(self)
        option = QStyleOptionTab()
        for index in range(self.count()):
            self.initStyleOption(option, index)
            painter.drawControl(QStyle.ControlElement.CE_TabBarTabShape, option)
            painter.save()

            size = option.rect.size()
            size.transpose()
            rect = QRect(QPoint(), size)
            rect.moveCenter(option.rect.center())
            option.rect = rect

            # Qt's own CE_TabBarTabLabel drawing already rotates the painter
            # by -90 for a West-shaped tab (see qcommonstyle.cpp) before
            # drawing the label -- rotating by -90 again here (the intuitive
            # choice, since West tabs read top-to-bottom) actually compounds
            # to -180, i.e. upside-down, right-to-left text. +90 cancels the
            # style's own -90 back to the identity, leaving the label
            # genuinely horizontal.
            center = self.tabRect(index).center()
            painter.translate(center)
            painter.rotate(90)
            painter.translate(-center)
            painter.drawControl(QStyle.ControlElement.CE_TabBarTabLabel, option)
            painter.restore()


# ---------------------------------------------------------------------------
# Tracker-config editor (tabs + load/save)
# ---------------------------------------------------------------------------


class TrackerConfigWidget(QWidget):
    """Vertical-tab tracker-config editor with a load/save bar.

    Extracted from RunTrackerWidget (config-improvements design doc, phase 3)
    so it can be reused standalone -- editing a session/capture/trial's
    *default* tracker config (see DefaultConfigDialog below) has nothing to
    do with people/detection runs/starting a tracking run, and embedding the
    whole of RunTrackerWidget just to reach its config tabs would drag all of
    that unrelated machinery along for the ride.

    The Hierarchical solver stages tab needs to know which skeletons are in
    play to discover eligible child-stage groups -- callers supply that via
    set_skeleton_ids() (RunTrackerWidget pushes its people table's current
    skeleton selection; DefaultConfigDialog isn't tied to any one person's
    skeleton choice, so it pushes every skeleton in the session instead).
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._conn: sqlite3.Connection | None = None
        self._skeleton_ids: list[str] = []
        # The tracker_configs row this widget was last loaded from / saved as --
        # see load_default()/_open_load_config_dialog()/_open_save_as_dialog().
        # None means "factory defaults" (manage_config.BASELINE_CONFIG_ID).
        self.loaded_config_id: str | None = None
        self.loaded_config_name: str | None = None
        # Snapshot of collect_config_overrides()/collect_stage_snapshot() at
        # the moment loaded_config_id was last set -- lets the status label
        # tell "loaded, untouched" from "loaded, then edited" (see
        # _is_dirty()/_update_config_status_label()) instead of always
        # saying "Based on X" regardless of whether X's values still match.
        self._loaded_snapshot: dict | None = None
        self._loaded_stage_snapshot: tuple | None = None
        # (trial id, capture id) whose default this widget follows, and the
        # skeletons and config id it was last resolved for -- see load_default().
        self._default_scope: tuple[str | None, str | None] | None = None
        self._default_skeleton_ids: list[str] = []
        self._default_id: str | None = None
        # False once the user has loaded or saved a configuration: a change of
        # default then leaves it in place.
        self._loaded_is_default = False
        # The user's hierarchical-solver choice (None: not edited) and stage
        # rows by group, kept across changes of default, also across one whose
        # skeletons have no such group.
        self._edited_hierarchical: bool | None = None
        self._edited_stage_rows: dict[str, tuple[bool, list[str]]] = {}

        # ---- Load/save bar ------------------------------------------------
        self._config_status_label = QLabel()
        self._config_status_label.setToolTip(
            "Which saved configuration this dialog's current values are based on.\n"
            "Starting a run always saves a fresh, unnamed snapshot of the current\n"
            "values -- use \"Save as…\" to keep a named, reusable copy."
        )
        load_config_btn = QPushButton("Load…")
        load_config_btn.setToolTip("Load a previously saved, named tracker configuration.")
        load_config_btn.clicked.connect(self._open_load_config_dialog)
        save_as_config_btn = QPushButton("Save as…")
        save_as_config_btn.setToolTip(
            "Save the current tab values as a new named, reusable configuration."
        )
        save_as_config_btn.clicked.connect(self._open_save_as_dialog)

        config_header = QHBoxLayout()
        config_header.addWidget(QLabel("Configuration:"))
        config_header.addWidget(self._config_status_label, 1)
        config_header.addWidget(load_config_btn)
        config_header.addWidget(save_as_config_btn)

        # ---- Tabs -----------------------------------------------------
        self._proc_noise_std  = _numeric(0.0, 1000.0, 4)
        self._proc_vel_noise  = _numeric(0.0, 1000.0, 4)
        self._vel_half_life   = _numeric(0.0,   10.0, 4)

        self._vel_noise_gain_joint = _numeric(0.0, 100.0, 3)
        self._vel_noise_gain_joint.setToolTip(
            "Adaptive process noise (Phase 1): scales each joint DOF's own process noise\n"
            "by (1 + gain * |its velocity| / reference velocity). 0 = disabled (static noise,\n"
            "matches pre-Phase-1 behaviour)."
        )
        self._vel_noise_ref_joint = _numeric(1.0e-3, 1000.0, 3)
        self._vel_noise_ref_joint.setToolTip("Reference velocity for the joint gain above (rad/s).")
        self._vel_noise_gain_root = _numeric(0.0, 100.0, 3)
        self._vel_noise_gain_root.setToolTip(
            "Same as the joint gain above, but for the root's position/orientation DOFs\n"
            "(separate knob: root moves in metres/rad, joints in radians)."
        )
        self._vel_noise_ref_root = _numeric(1.0e-3, 1000.0, 3)
        self._vel_noise_ref_root.setToolTip(
            "Reference velocity for the root gain above (m/s for position, rad/s for orientation)."
        )
        self._vel_noise_gain_proximal = _numeric(0.0, 100.0, 3)
        self._vel_noise_gain_proximal.setToolTip(
            "Independent adaptive process noise gain for ADAPTIVE_NOISE_PROXIMAL_JOINTS\n"
            "(shoulder/upper_arm/forearm, hip/knee) -- excluded from the torso gain above\n"
            "to avoid over-loosening fast normal gestures, so give them their own,\n"
            "separately-tuned gain here instead of none at all. 0 = disabled."
        )
        self._vel_noise_ref_proximal = _numeric(1.0e-3, 1000.0, 3)
        self._vel_noise_ref_proximal.setToolTip(
            "Reference velocity for the proximal-limb gain above (rad/s)."
        )
        self._vel_noise_gain_distal = _numeric(0.0, 100.0, 3)
        self._vel_noise_gain_distal.setToolTip(
            "Independent adaptive process noise gain for ADAPTIVE_NOISE_DISTAL_JOINTS\n"
            "(wrist/hand/fingers, ankle/foot/toe) -- kept separate from the proximal scope\n"
            "above since distal joints are typically more accurate but move faster, so\n"
            "warrant their own (likely higher) reference velocity. 0 = disabled."
        )
        self._vel_noise_ref_distal = _numeric(1.0e-3, 1000.0, 3)
        self._vel_noise_ref_distal.setToolTip(
            "Reference velocity for the distal-limb gain above (rad/s)."
        )

        for gain, ref in (
            (self._vel_noise_gain_joint, self._vel_noise_ref_joint),
            (self._vel_noise_gain_root, self._vel_noise_ref_root),
            (self._vel_noise_gain_proximal, self._vel_noise_ref_proximal),
            (self._vel_noise_gain_distal, self._vel_noise_ref_distal),
        ):
            ref.setEnabled(False)
            gain.valueChanged.connect(lambda v, r=ref: r.setEnabled(v > 0.0))

        self._pose_reg_equal_split = _numeric(0.0, 10.0, 4)
        self._pose_reg_equal_split.setToolTip(
            "Pose regularization: pseudo-measurement pulling POSE_REG_SPINE_CHAIN's joint\n"
            "angles toward each other, per axis (stiffness = this std, radians; smaller =\n"
            "stronger pull). 0 = disabled."
        )
        self._pose_reg_rest_pose = _numeric(0.0, 10.0, 4)
        self._pose_reg_rest_pose.setToolTip(
            "Pose regularization: pseudo-measurement pulling POSE_REG_SPINE_CHAIN's joint\n"
            "angles toward zero, per axis (stiffness = this std, radians). 0 = disabled."
        )

        self._soft_limit_margin = _numeric(0.0, 1.5, 4)
        self._soft_limit_margin.setToolTip(
            "Soft joint-limit repulsion: width (radians) of the soft zone just inside\n"
            "each SOFT_LIMIT_JOINT_NAMES axis's hard limit. Only matters if the noise std\n"
            "below is nonzero."
        )
        self._soft_limit_noise_std = _numeric(0.0, 10.0, 4)
        self._soft_limit_noise_std.setToolTip(
            "Soft joint-limit repulsion: pseudo-measurement pulling SOFT_LIMIT_JOINT_NAMES's\n"
            "joint angles away from their own hard limits once inside the margin above\n"
            "(stiffness = this std, radians; smaller = stronger pull). 0 = disabled."
        )

        self._nis_feedback_threshold = _numeric(0.1, 100.0, 2)
        self._nis_feedback_threshold.setToolTip(
            "NIS-feedback safety net (Mechanism B): windowed NIS/DOF for the 'core' and\n"
            "'limbs' scopes above this triggers a temporary process-noise multiplier.\n"
            "Only takes effect if 'Enable NIS feedback' is checked."
        )
        self._nis_feedback_max_mult = _numeric(1.0, 1000.0, 1)
        self._nis_feedback_max_mult.setToolTip("Cap on the variance-domain multiplier above.")
        self._nis_feedback_enabled = QCheckBox()
        self._nis_feedback_enabled.setToolTip(
            "Enable the NIS-feedback safety net, scoped to ADAPTIVE_NOISE_CORE_JOINTS\n"
            "('core') and NIS_FEEDBACK_LIMB_JOINTS ('limbs') -- see\n"
            "docs/roadmap/features/adaptive-process-noise/adaptive-process-noise-design.md."
        )
        self._nis_feedback_enabled.toggled.connect(self._nis_feedback_threshold.setEnabled)
        self._nis_feedback_enabled.toggled.connect(self._nis_feedback_max_mult.setEnabled)
        self._nis_feedback_threshold.setEnabled(False)
        self._nis_feedback_max_mult.setEnabled(False)

        self._pose_noise      = _numeric(0.0, 1.0e6,  2)
        self._calib_noise     = _numeric(0.0, 1.0e6,  2)
        self._outlier_thresh  = _numeric(0.1,   50.0, 2)
        self._tracker_fps     = _numeric(1.0,  500.0, 1)

        self._vel_cam_label = QLabel("None")
        vel_cam_edit_btn = QPushButton("Edit…")
        vel_cam_edit_btn.setFixedWidth(60)
        vel_cam_edit_btn.clicked.connect(self._edit_velocity_cameras)
        vel_cam_row = QHBoxLayout()
        vel_cam_row.addWidget(self._vel_cam_label, 1)
        vel_cam_row.addWidget(vel_cam_edit_btn)
        self._sequence_cameras: list[str] = []
        self._velocity_cam_indices: set[int] = set()
        # Selected cameras that are not in the run at the moment.
        self._velocity_cams_left_out: set[str] = set()

        self._use_relative = QCheckBox()
        self._use_relative.setToolTip(
            "Emit child-minus-parent pixel observations alongside absolute positions.\n"
            "Calibration error cancels in the difference; requires pose_noise_std > 0."
        )
        self._relative_min_conf = _numeric(0.0, 1.0, 2)
        self._relative_min_conf.setToolTip(
            "Minimum keypoint confidence for both child and parent to form a relative pair."
        )
        self._use_relative.toggled.connect(self._relative_min_conf.setEnabled)
        self._relative_min_conf.setEnabled(False)

        self._hand_wrist_min_conf = _numeric(0.0, 99.0, 2)
        self._hand_wrist_min_conf.setToolTip(
            "Ignore a camera's hand-pass rows in a frame whose body wrist confidence is below\n"
            "this value, or that has no body wrist. Manually edited keypoints stay.\n"
            "The confidence scale depends on the pose model (SOMA-77: about 3.0 to 3.5).\n"
            "0 = use every hand row."
        )

        self._cross_pair_max_px = _numeric(0.0, 9999.0, 1)
        self._cross_pair_max_px.setToolTip(
            "Pixel radius for spatial cross-pair relative observations.\n"
            "Pairs of visible markers within this distance and > 2 skeleton hops apart\n"
            "emit an additional RELATIVE observation. 0 = disabled (Phase 4)."
        )
        self._cross_pair_max_n = IntSpinBox()
        self._cross_pair_max_n.setRange(1, 999)
        self._cross_pair_max_n.setToolTip(
            "Maximum spatial cross-pairs per frame per camera (closest pairs kept)."
        )
        self._cross_pair_max_px.valueChanged.connect(
            lambda v: self._cross_pair_max_n.setEnabled(v > 0.0)
        )
        self._cross_pair_max_n.setEnabled(False)

        self._cross_person_max_world_mm = _numeric(0.0, 99999.0, 1)
        self._cross_person_max_world_mm.setToolTip(
            "3D world-space marker-pair distance gate (mm) for cross-person\n"
            "PAIR_DIFF anchoring between people tracked together below\n"
            "(e.g. ukemi throws, handshakes). 0 = disabled (Phase 5)."
        )
        self._cross_person_min_conf = _numeric(0.0, 1.0, 2)
        self._cross_person_min_conf.setToolTip(
            "Minimum keypoint confidence for both people's detections to form\n"
            "a cross-person anchor."
        )
        self._cross_person_max_n = IntSpinBox()
        self._cross_person_max_n.setRange(1, 999)
        self._cross_person_max_n.setToolTip(
            "Maximum cross-person anchor observations per person pair per\n"
            "camera per frame (closest pairs kept)."
        )
        self._cross_person_max_world_mm.valueChanged.connect(
            lambda v: (
                self._cross_person_min_conf.setEnabled(v > 0.0),
                self._cross_person_max_n.setEnabled(v > 0.0),
            )
        )
        self._cross_person_min_conf.setEnabled(False)
        self._cross_person_max_n.setEnabled(False)

        # ---- Hierarchical solver (child stages) --------------------------
        self._hierarchical_enabled = QCheckBox()
        self._hierarchical_enabled.setToolTip(
            "Run named skeleton groups (e.g. HandL/HandR) as separate fixed-root\n"
            "child stages after the main pass, merged into the same tracking_results\n"
            "rows -- see docs/roadmap/features/hierarchical-solver/\n"
            "hierarchical-solver-design.md. Only groups with a freeflyer_joint\n"
            "declared in the skeleton's groups: section are eligible; use Refresh\n"
            "after changing a person's skeleton."
        )
        self._hierarchical_enabled.toggled.connect(self._on_hierarchical_toggled)

        hier_refresh_btn = QPushButton("↻ Refresh stages")
        hier_refresh_btn.setToolTip(
            "Re-scan currently selected skeletons for eligible child-stage groups."
        )
        hier_refresh_btn.clicked.connect(self._refresh_stage_table)

        hier_row_widget = QWidget()
        hier_row = QHBoxLayout(hier_row_widget)
        hier_row.setContentsMargins(0, 0, 0, 0)
        hier_row.addWidget(self._hierarchical_enabled)
        hier_row.addWidget(hier_refresh_btn)
        hier_row.addStretch(1)

        self._stage_table = QTableWidget(0, 2 + len(_STAGE_OVERRIDE_COLUMNS))
        self._stage_table.setHorizontalHeaderLabels(
            ["On", "Group"] + [label for _, label in _STAGE_OVERRIDE_COLUMNS]
        )
        self._stage_table.verticalHeader().setVisible(False)
        self._stage_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._stage_table.setToolTip(
            "One row per eligible skeleton group. 'On' includes it as a child stage\n"
            "for this run. Numeric columns override this stage's own tuning\n"
            "(blank = inherit the main config's value for that field)."
        )
        self._stage_table.setMinimumHeight(90)

        # ---- Assemble tabs (vertical, left side) -------------------------
        self._summary_text = QPlainTextEdit()
        self._summary_text.setReadOnly(True)
        summary_mono = QFont("Monospace")
        summary_mono.setStyleHint(QFont.StyleHint.Monospace)
        self._summary_text.setFont(summary_mono)

        ukf_form = QFormLayout()
        ukf_form.addRow("Process noise std:", self._proc_noise_std)
        ukf_form.addRow("Velocity noise std:", self._proc_vel_noise)
        ukf_form.addRow("Velocity half-life (s):", self._vel_half_life)
        ukf_form.addRow("Tracker FPS:", self._tracker_fps)
        ukf_form.addRow("Velocity cameras:", vel_cam_row)

        obs_form = QFormLayout()
        obs_form.addRow("Pose noise std (px in model):", self._pose_noise)
        obs_form.addRow("Calib noise std (px in video):", self._calib_noise)
        obs_form.addRow("Outlier threshold:", self._outlier_thresh)
        obs_form.addRow("Relative observations:", self._use_relative)
        obs_form.addRow("Relative min confidence:", self._relative_min_conf)
        obs_form.addRow("Cross-pair radius (px):", self._cross_pair_max_px)
        obs_form.addRow("Cross-pair max count:", self._cross_pair_max_n)
        obs_form.addRow("Hand rows, min wrist confidence:", self._hand_wrist_min_conf)

        adaptive_form = QFormLayout()
        adaptive_form.addRow("Gain (joint/core):", self._vel_noise_gain_joint)
        adaptive_form.addRow("Reference vel (joint/core, rad/s):", self._vel_noise_ref_joint)
        adaptive_form.addRow("Gain (root):", self._vel_noise_gain_root)
        adaptive_form.addRow("Reference vel (root, m/s, rad/s):", self._vel_noise_ref_root)
        adaptive_form.addRow("Gain (proximal):", self._vel_noise_gain_proximal)
        adaptive_form.addRow("Reference vel (proximal, rad/s):", self._vel_noise_ref_proximal)
        adaptive_form.addRow("Gain (distal):", self._vel_noise_gain_distal)
        adaptive_form.addRow("Reference vel (distal, rad/s):", self._vel_noise_ref_distal)

        posereg_form = QFormLayout()
        posereg_form.addRow("Equal-split std (spine1/2, rad):", self._pose_reg_equal_split)
        posereg_form.addRow("Rest-pose std (spine1/2, rad):", self._pose_reg_rest_pose)
        posereg_form.addRow("Soft-limit margin (upper_arm, rad):", self._soft_limit_margin)
        posereg_form.addRow("Soft-limit noise std (upper_arm, rad):", self._soft_limit_noise_std)

        nis_form = QFormLayout()
        nis_form.addRow("Enable NIS feedback (core+limbs):", self._nis_feedback_enabled)
        nis_form.addRow("NIS feedback threshold:", self._nis_feedback_threshold)
        nis_form.addRow("NIS feedback max multiplier:", self._nis_feedback_max_mult)

        crossperson_form = QFormLayout()
        crossperson_form.addRow("Cross-person distance (mm):", self._cross_person_max_world_mm)
        crossperson_form.addRow("Cross-person min confidence:", self._cross_person_min_conf)
        crossperson_form.addRow("Cross-person max count:", self._cross_person_max_n)

        self._forms = (
            ukf_form, obs_form, adaptive_form, posereg_form, nis_form, crossperson_form)

        hierarchical_layout = QVBoxLayout()
        hierarchical_layout.addWidget(hier_row_widget)
        hierarchical_layout.addWidget(self._stage_table)

        self._config_tabs = QTabWidget()
        self._config_tabs.setTabBar(_HorizontalTabBar())
        self._config_tabs.setTabPosition(QTabWidget.TabPosition.West)
        # Without this, a too-narrow window silently collapses the tab strip
        # to scroll arrows (names hidden) instead of the tab bar honestly
        # reporting the width it needs -- defeating the point of West tabs
        # (all names visible at once, Blender/VS-style).
        self._config_tabs.setUsesScrollButtons(False)
        self._config_tabs.addTab(self._summary_text, "Summary")
        self._config_tabs.addTab(_tab_page(ukf_form), "UKF && process model")
        self._config_tabs.addTab(_tab_page(obs_form), "Observations && outliers")
        self._config_tabs.addTab(_tab_page(adaptive_form), "Adaptive process noise")
        self._config_tabs.addTab(_tab_page(posereg_form), "Pose reg. && joint limits")
        self._config_tabs.addTab(_tab_page(nis_form), "NIS feedback")
        self._config_tabs.addTab(_tab_page(crossperson_form), "Cross-person coupling")
        self._config_tabs.addTab(_tab_page(hierarchical_layout), "Hierarchical solver")
        self._config_tabs.currentChanged.connect(self._on_config_tab_changed)

        root = QVBoxLayout(self)
        self._default_note = QLabel()
        self._default_note.setWordWrap(True)
        self._default_note.setVisible(False)
        root.addLayout(config_header)
        root.addWidget(self._default_note)
        root.addWidget(self._config_tabs, 1)

        # Generic dirty-tracking: any tuning field changing should flip the
        # status label from "<name>" to "<name> (modified)" (see
        # _update_config_status_label()/_is_dirty()) -- connecting via
        # findChildren() rather than one-by-one avoids this list silently
        # going stale as fields are added above. Stage-table cell widgets
        # are created later by _refresh_stage_table() and wire themselves.
        for w in self.findChildren(NumericLineEdit):
            w.valueChanged.connect(self._update_config_status_label)
        for w in self.findChildren(QCheckBox):
            w.toggled.connect(self._update_config_status_label)
        for w in self.findChildren(QSpinBox):
            w.valueChanged.connect(self._update_config_status_label)

        self._apply_config_row(BASELINE_CONFIG_VALUES)
        self._update_config_status_label()
        self._refresh_summary()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_connection(self, conn: sqlite3.Connection | None) -> None:
        self._conn = conn

    def set_skeleton_ids(self, skeleton_ids: list[str]) -> None:
        """Skeletons currently in play, for Hierarchical solver stage
        discovery and the default config -- pushed by the caller
        (RunTrackerWidget's people table), not queried by this widget, since it
        has no notion of "people" of its own.

        When load_default() is in effect and the new skeletons have another
        default, that default is loaded with the user's edits kept on top; a
        configuration the user loaded or saved stays in place. A note says
        which of the two was kept.
        """
        self._skeleton_ids = skeleton_ids
        ids = sorted(skeleton_ids)
        if self._default_scope is None or not ids or ids == self._default_skeleton_ids:
            return
        config_id, name, row = self._resolve_default(ids)
        if config_id != self._default_id:
            self._default_id = config_id
            self._follow_default(config_id, name, row)

    def load_default(
        self, *, trial_id: str | None = None, capture_id: str | None = None,
        skeleton_ids: list[str],
    ) -> None:
        """Load the default config of a trial or capture for *skeleton_ids*
        (manage_config.resolve_default_tracker_config()), discarding edits."""
        self._default_scope = (trial_id, capture_id)
        self._skeleton_ids = skeleton_ids
        self._default_id, name, row = self._resolve_default(sorted(skeleton_ids))
        self._forget_stage_edits()
        self.load_config_row(self._default_id, name, row, is_default=True)

    def forget_default(self) -> None:
        """Stop following a default, until the next load_default()."""
        self._default_scope = None

    def _forget_stage_edits(self) -> None:
        self._edited_hierarchical = None
        self._edited_stage_rows = {}

    def _resolve_default(self, skeleton_ids: list[str]) -> tuple[str, str | None, sqlite3.Row]:
        self._default_skeleton_ids = skeleton_ids
        trial_id, capture_id = self._default_scope
        config_id = resolve_default_tracker_config(
            self._conn, trial_id=trial_id, capture_id=capture_id, skeleton_ids=skeleton_ids)
        row = self._conn.execute("SELECT * FROM tracker_configs WHERE id = ?", (config_id,)).fetchone()
        return config_id, row["name"] if row["is_named"] else None, row

    def _follow_default(self, config_id: str, name: str | None, row: sqlite3.Row) -> None:
        label = name or "(unnamed snapshot)"
        if not self._loaded_is_default:
            self._show_default_note(
                f"The default for these skeletons is now {label}; kept the configuration you chose.")
            return
        edits = self._edited_overrides()
        unusable = [(f, f.text()) for f in self.findChildren(NumericLineEdit)
                    if f.error() and f not in self._stage_table.findChildren(NumericLineEdit)]
        if self._collect_stage_snapshot() != self._loaded_stage_snapshot:
            self._edited_hierarchical = self._hierarchical_enabled.isChecked()
            self._edited_stage_rows.update(self._stage_rows())
        elif self._loaded_stage_snapshot is not None:
            self._forget_stage_edits()  # the stages are as the default has them
        # else: a default without stages cannot show an earlier choice to switch them off
        self.load_config_row(config_id, name, row, is_default=True)
        if edits:
            encoded = {k: json.dumps(v) if isinstance(v, list) else v for k, v in edits.items()}
            self._apply_config_row({**dict(row), **encoded})
        if self._edited_hierarchical is not None:
            self._restore_stages(self._edited_hierarchical)
        for field, typed in unusable:
            field.setText(typed)
        kept = list(edits)
        if self._collect_stage_snapshot() != self._loaded_stage_snapshot:
            kept.append("hierarchical solver stages")
        if not kept:
            return
        self._show_default_note(f"Default changed to {label}; kept your edits: {', '.join(kept)}.")
        self._update_config_status_label()
        self._refresh_summary()

    def _show_default_note(self, text: str) -> None:
        self._default_note.setText(text)
        self._default_note.setVisible(bool(text))

    def load_config_row(
        self, config_id: str, name: str | None, row: sqlite3.Row, *, is_default: bool = False,
    ) -> None:
        """Apply an already-fetched tracker_configs row and record it as
        loaded. *is_default*: the row is the resolved default, which
        set_skeleton_ids() may replace by another default.
        """
        self._apply_config_row(row)
        self.loaded_config_id = config_id
        self.loaded_config_name = name
        self._loaded_is_default = is_default
        self._show_default_note("")
        self._load_stage_overrides(config_id)
        self._capture_loaded_snapshot()
        self._update_config_status_label()
        self._refresh_summary()

    def collect_overrides(self) -> dict:
        """The edit_config() overrides that turn the loaded config into the tab
        values: only what differs from the loaded row's, so that an untouched
        field keeps the stored value exactly (NULL, more decimals than the field
        shows, joint lists the tabs cannot express). Everything if no row is
        loaded.
        """
        if self._loaded_snapshot is None:
            return self._collect_config_overrides()
        overrides = self._edited_overrides()
        if self._loaded_stage_snapshot is not None and not self._hierarchical_enabled.isChecked():
            # A hierarchical config restricts its parent stage to some joint
            # groups; without stages the whole skeleton has to be tracked.
            overrides["active_joint_groups"] = []
        return overrides

    def _edited_overrides(self) -> dict:
        loaded = self._loaded_snapshot or {}
        return {k: v for k, v in self._collect_config_overrides().items()
                if k not in loaded or v != loaded[k]}

    def sync_stage_overrides(self, config_id: str) -> None:
        self._sync_stage_overrides(config_id)

    def validation_error(self) -> str | None:
        """Why the tab values cannot be saved or run, naming the first field
        that is not a usable number, or None."""
        for form in self._forms:
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
                field = item.widget() if item else None
                if isinstance(field, NumericLineEdit) and field.error():
                    label = form.labelForField(field).text().rstrip(":")
                    return f"'{label}' {field.error()}."
        return self._validate_stage_overrides()

    def clear_velocity_cameras(self) -> None:
        """Forget the cameras and the selection, when another trial is selected."""
        self._sequence_cameras = []
        self._velocity_cam_indices = set()
        self._velocity_cams_left_out = set()
        self._update_velocity_cam_label()

    def follow_run_cameras(self, cameras: list[str]) -> None:
        """Supply the labels of the run's cameras in the tracker's index order, for the
        velocity-mode camera picker -- pushed by RunTrackerWidget whenever the included
        sequences change. Selected cameras stay selected by label; one that leaves the run
        is selected again when it returns."""
        old = self._sequence_cameras
        named = {i for i in self._velocity_cam_indices if i < len(old)}
        selected = {old[i] for i in named} | self._velocity_cams_left_out
        self._velocity_cam_indices = (self._velocity_cam_indices - named) | {
            i for i, label in enumerate(cameras) if label in selected}
        self._velocity_cams_left_out = selected - set(cameras)
        self._sequence_cameras = cameras
        self._update_velocity_cam_label()

    @property
    def velocity_cam_indices(self) -> set[int]:
        return self._velocity_cam_indices

    # ------------------------------------------------------------------
    # Velocity-mode cameras
    # ------------------------------------------------------------------

    def _update_velocity_cam_label(self) -> None:
        if not self._velocity_cam_indices or not self._sequence_cameras:
            self._vel_cam_label.setText("None")
        else:
            names = [
                self._sequence_cameras[i]
                for i in sorted(self._velocity_cam_indices)
                if i < len(self._sequence_cameras)
            ]
            self._vel_cam_label.setText(", ".join(names) if names else "None")

    def _edit_velocity_cameras(self) -> None:
        if not self._sequence_cameras:
            QMessageBox.information(self, "No cameras", "Select a sequence with cameras first.")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle("Velocity mode cameras")
        layout = QVBoxLayout(dlg)
        label = QLabel(
            "Cameras in velocity mode use keypoint displacement between frames as the "
            "measurement instead of absolute position. Select cameras with poor or "
            "uncertain absolute calibration."
        )
        label.setWordWrap(True)
        layout.addWidget(label)

        checkboxes: list[QCheckBox] = []
        for i, cam_label in enumerate(self._sequence_cameras):
            cb = QCheckBox(cam_label)
            cb.setChecked(i in self._velocity_cam_indices)
            checkboxes.append(cb)
            layout.addWidget(cb)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        layout.addWidget(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._velocity_cam_indices = {i for i, cb in enumerate(checkboxes) if cb.isChecked()}
            self._velocity_cams_left_out = set()
            self._update_velocity_cam_label()

    # ------------------------------------------------------------------
    # Configuration load/save (config-improvements design doc, phase 2)
    # ------------------------------------------------------------------

    def _on_config_tab_changed(self, index: int) -> None:
        if index == 0:  # Summary
            self._refresh_summary()

    def _update_config_status_label(self) -> None:
        if self.loaded_config_id is None:
            self._config_status_label.setText("Based on factory defaults (unsaved)")
            return
        label = self.loaded_config_name or "(unnamed snapshot)"
        if self._is_dirty():
            label += " (modified)"
        self._config_status_label.setText(label)

    def _capture_loaded_snapshot(self) -> None:
        """Record the tab values as of the last load/save, for _is_dirty()."""
        self._loaded_snapshot = self._collect_config_overrides()
        self._loaded_stage_snapshot = self._collect_stage_snapshot()

    def _is_dirty(self) -> bool:
        """Whether the tabs' current values differ from loaded_config_id's,
        as of when it was loaded/saved -- see _capture_loaded_snapshot()."""
        if self._loaded_snapshot is None:
            return False
        return (
            self._collect_config_overrides() != self._loaded_snapshot
            or self._collect_stage_snapshot() != self._loaded_stage_snapshot
        )

    def _collect_stage_snapshot(self) -> tuple | None:
        """The stage table's enabled rows and their override text, or None when
        the hierarchical solver is off."""
        if not self._hierarchical_enabled.isChecked():
            return None
        return tuple(sorted(
            (group, tuple(values)) for group, (on, values) in self._stage_rows().items() if on))

    def _stage_rows(self) -> dict[str, tuple[bool, list[str]]]:
        """Group name -> (enabled, override texts) of every stage table row."""
        return {
            self._stage_table.item(i, 1).text(): (
                self._stage_row_enabled(i),
                [self._stage_table.cellWidget(i, 2 + j).text().strip()
                 for j in range(len(_STAGE_OVERRIDE_COLUMNS))],
            )
            for i in range(self._stage_table.rowCount())
        }

    def _restore_stages(self, hierarchical: bool) -> None:
        """Put the user's stage selection back on top of a newly loaded config."""
        self._hierarchical_enabled.blockSignals(True)
        self._hierarchical_enabled.setChecked(hierarchical)
        self._hierarchical_enabled.blockSignals(False)
        self._refresh_stage_table()
        for i in range(self._stage_table.rowCount()):
            saved = self._edited_stage_rows.get(self._stage_table.item(i, 1).text())
            if saved is None:
                continue
            self._stage_table.cellWidget(i, 0).findChild(QCheckBox).setChecked(saved[0])
            for j, text in enumerate(saved[1]):
                self._stage_table.cellWidget(i, 2 + j).setText(text)

    def _open_load_config_dialog(self) -> None:
        if self._conn is None:
            return
        rows = [r for r in list_configs(self._conn) if r["is_named"]]
        if not rows:
            QMessageBox.information(
                self, "No saved configs", "No named tracker configurations are saved yet."
            )
            return
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        labels = [f"{r['name']}  ({r['created_at'][:19]})" for r in rows]
        choice, ok = QInputDialog.getItem(
            self, "Load configuration", "Configuration:", labels, 0, False
        )
        if not ok:
            return
        row = rows[labels.index(choice)]
        self.load_config_row(row["id"], row["name"], row)

    def _open_save_as_dialog(self) -> None:
        if self._conn is None:
            return
        error = self.validation_error()
        if error:
            QMessageBox.warning(self, "Cannot save configuration", error)
            return
        name, ok = QInputDialog.getText(self, "Save configuration", "Name:")
        name = name.strip()
        if not ok or not name:
            return
        base = self.loaded_config_id or BASELINE_CONFIG_ID
        new_id = edit_config(self._conn, base, is_named=True, name=name,
                             **self.collect_overrides())
        self._sync_stage_overrides(new_id)
        self._loaded_is_default = False
        self._show_default_note("")
        self.loaded_config_id = new_id
        self.loaded_config_name = name
        self._capture_loaded_snapshot()
        self._update_config_status_label()
        QMessageBox.information(self, "Saved", f'Configuration saved as "{name}".')

    def _apply_config_row(self, row: sqlite3.Row) -> None:
        """Populate every tab widget from a loaded tracker_configs row."""
        def g(col: str, default: object = None) -> object:
            try:
                value = row[col]
            except (IndexError, KeyError):
                return default
            return default if value is None else value

        self._proc_noise_std.setValue(float(g("process_noise_std", 0.0)))
        self._proc_vel_noise.setValue(float(g("process_noise_vel_std", 0.0)))
        self._vel_half_life.setValue(float(g("velocity_half_life_s", 0.0)))
        self._tracker_fps.setValue(float(g("tracker_fps", 120.0)))
        self._pose_noise.setValue(float(g("pose_noise_std", 0.0)))
        self._calib_noise.setValue(float(g("measurement_noise_std", 0.0)))
        self._outlier_thresh.setValue(float(g("outlier_threshold", 4.0)))

        self._use_relative.setChecked(bool(g("use_relative_observations", 0)))
        self._relative_min_conf.setValue(float(g("relative_min_confidence", 0.5)))

        self._cross_pair_max_px.setValue(float(g("cross_pair_max_px", 0.0)))
        self._cross_pair_max_n.setValue(int(g("cross_pair_max_n", 10)))
        self._hand_wrist_min_conf.setValue(float(g("hand_wrist_min_confidence", 0.0)))

        self._cross_person_max_world_mm.setValue(float(g("cross_person_max_world_mm", 0.0)))
        self._cross_person_min_conf.setValue(float(g("cross_person_min_confidence", 0.5)))
        self._cross_person_max_n.setValue(int(g("cross_person_max_n", 10)))

        self._vel_noise_gain_joint.setValue(float(g("process_noise_vel_gain_joint", 0.0)))
        self._vel_noise_ref_joint.setValue(float(g("process_noise_vel_ref_joint", 1.0)))
        self._vel_noise_gain_root.setValue(float(g("process_noise_vel_gain_root", 0.0)))
        self._vel_noise_ref_root.setValue(float(g("process_noise_vel_ref_root", 1.0)))

        scopes_json = g("process_noise_vel_scopes")
        scopes = json.loads(scopes_json) if scopes_json else []
        proximal = next((s for s in scopes if s.get("name") == "proximal"), None)
        distal = next((s for s in scopes if s.get("name") == "distal"), None)
        self._vel_noise_gain_proximal.setValue(float(proximal["gain"]) if proximal else 0.0)
        self._vel_noise_ref_proximal.setValue(float(proximal["vel_ref"]) if proximal else 1.0)
        self._vel_noise_gain_distal.setValue(float(distal["gain"]) if distal else 0.0)
        self._vel_noise_ref_distal.setValue(float(distal["vel_ref"]) if distal else 1.0)

        self._pose_reg_equal_split.setValue(float(g("pose_reg_equal_split_noise_std", 0.0)))
        self._pose_reg_rest_pose.setValue(float(g("pose_reg_rest_pose_noise_std", 0.0)))

        self._soft_limit_margin.setValue(float(g("soft_limit_margin_rad", 0.0)))
        self._soft_limit_noise_std.setValue(float(g("soft_limit_noise_std", 0.0)))

        self._nis_feedback_enabled.setChecked(bool(json.loads(g("nis_feedback_scopes", "[]"))))
        self._nis_feedback_threshold.setValue(float(g("nis_feedback_threshold", 1.5)))
        self._nis_feedback_max_mult.setValue(float(g("nis_feedback_max_multiplier", 10.0)))

        vel_cam_json = g("velocity_mode_camera_ids")
        self._velocity_cam_indices = set(json.loads(vel_cam_json)) if vel_cam_json else set()
        self._velocity_cams_left_out = set()
        self._update_velocity_cam_label()

    def _collect_config_overrides(self) -> dict:
        """Build the tracker_configs override dict from current tab values,
        for edit_config() -- shared by RunTrackerWidget's per-run snapshot
        and _open_save_as_dialog()'s named save. List/dict values pass
        through as plain Python objects; edit_config()'s own _encode() JSON-
        encodes them.
        """
        # Always an explicit list, even when empty -- edit_config()'s
        # documented contract treats None as "keep the source row's value",
        # not "clear it". velocity_mode_camera_ids has no separate
        # always-explicit enable flag (unlike e.g. use_relative_observations
        # below), so collapsing an empty selection to None here silently
        # discarded the user unchecking every camera: the previous
        # (non-empty) value just kept getting inherited from whatever config
        # this one was derived from. Confirmed live, 2026-08-23 -- Harri
        # unchecked insta_ace2_pro's velocity-mode checkbox, re-ran tracking
        # twice, and both runs still showed it enabled.
        vel_ids = sorted(self._velocity_cam_indices)
        use_rel = 1 if self._use_relative.isChecked() else 0
        rel_min_conf = self._relative_min_conf.value() if use_rel else None

        cross_px = self._cross_pair_max_px.value()
        cross_px_val = cross_px if cross_px > 0.0 else None
        cross_n = self._cross_pair_max_n.value() if cross_px_val else None

        cross_person_mm = self._cross_person_max_world_mm.value()
        cross_person_mm_val = cross_person_mm if cross_person_mm > 0.0 else None
        cross_person_min_conf = self._cross_person_min_conf.value() if cross_person_mm_val else None
        cross_person_n = self._cross_person_max_n.value() if cross_person_mm_val else None

        joint_gain = self._vel_noise_gain_joint.value()
        joint_names = ADAPTIVE_NOISE_CORE_JOINTS if joint_gain > 0.0 else None

        vel_scopes = []
        if self._vel_noise_gain_proximal.value() > 0.0:
            vel_scopes.append({
                "name": "proximal",
                "joint_names": ADAPTIVE_NOISE_PROXIMAL_JOINTS,
                "gain": self._vel_noise_gain_proximal.value(),
                "vel_ref": self._vel_noise_ref_proximal.value(),
            })
        if self._vel_noise_gain_distal.value() > 0.0:
            vel_scopes.append({
                "name": "distal",
                "joint_names": ADAPTIVE_NOISE_DISTAL_JOINTS,
                "gain": self._vel_noise_gain_distal.value(),
                "vel_ref": self._vel_noise_ref_distal.value(),
            })

        pose_reg_equal_split = self._pose_reg_equal_split.value()
        pose_reg_rest_pose = self._pose_reg_rest_pose.value()
        pose_reg_enabled = pose_reg_equal_split > 0.0 or pose_reg_rest_pose > 0.0

        soft_limit_noise_std = self._soft_limit_noise_std.value()
        soft_limit_enabled = soft_limit_noise_std > 0.0

        # Same None-means-inherit trap as velocity_mode_camera_ids above:
        # nis_feedback_scopes has no separate always-explicit enable column
        # either, so unchecking the box must send an explicit empty list,
        # not None, or a previously-enabled parent config's scopes silently
        # keep getting inherited.
        nis_scopes: list = []
        if self._nis_feedback_enabled.isChecked():
            nis_scopes = [
                {"name": "core", "joint_names": ADAPTIVE_NOISE_CORE_JOINTS},
                {"name": "limbs", "joint_names": NIS_FEEDBACK_LIMB_JOINTS},
            ]

        return dict(
            process_noise_std=self._proc_noise_std.value(),
            process_noise_vel_std=self._proc_vel_noise.value(),
            velocity_half_life_s=self._vel_half_life.value(),
            measurement_noise_std=self._calib_noise.value(),
            pose_noise_std=self._pose_noise.value(),
            outlier_threshold=self._outlier_thresh.value(),
            tracker_fps=self._tracker_fps.value(),
            velocity_mode_camera_ids=vel_ids,
            use_relative_observations=use_rel,
            relative_min_confidence=rel_min_conf,
            cross_pair_max_px=cross_px_val,
            cross_pair_max_n=cross_n,
            # 0, not None, when off: None would keep the source config's minimum.
            hand_wrist_min_confidence=self._hand_wrist_min_conf.value(),
            cross_person_max_world_mm=cross_person_mm_val,
            cross_person_min_confidence=cross_person_min_conf,
            cross_person_max_n=cross_person_n,
            process_noise_vel_gain_joint=joint_gain,
            process_noise_vel_ref_joint=self._vel_noise_ref_joint.value(),
            process_noise_vel_gain_root=self._vel_noise_gain_root.value(),
            process_noise_vel_ref_root=self._vel_noise_ref_root.value(),
            process_noise_vel_joint_names=joint_names,
            # Same reasoning as vel_ids/nis_scopes above: always send the
            # explicit (possibly empty) list rather than collapsing to None.
            process_noise_vel_scopes=vel_scopes,
            pose_reg_joint_names=POSE_REG_SPINE_CHAIN if pose_reg_enabled else None,
            pose_reg_equal_split_noise_std=pose_reg_equal_split,
            pose_reg_rest_pose_noise_std=pose_reg_rest_pose,
            soft_limit_joint_names=SOFT_LIMIT_JOINT_NAMES if soft_limit_enabled else None,
            soft_limit_margin_rad=self._soft_limit_margin.value(),
            soft_limit_noise_std=soft_limit_noise_std,
            nis_feedback_scopes=nis_scopes,
            nis_feedback_threshold=self._nis_feedback_threshold.value(),
            nis_feedback_max_multiplier=self._nis_feedback_max_mult.value(),
        )

    def _refresh_summary(self) -> None:
        lines = [self._config_status_label.text(), ""]
        lines.append(f"Process noise std: {self._proc_noise_std.value():g}")
        lines.append(f"Velocity noise std: {self._proc_vel_noise.value():g}")
        lines.append(f"Velocity half-life (s): {self._vel_half_life.value():g}")
        lines.append(f"Tracker FPS: {self._tracker_fps.value():g}")
        lines.append(f"Velocity-mode cameras: {self._vel_cam_label.text()}")
        lines.append("")
        lines.append(f"Pose noise std: {self._pose_noise.value():g}")
        lines.append(f"Calib noise std: {self._calib_noise.value():g}")
        lines.append(f"Outlier threshold: {self._outlier_thresh.value():g}")
        lines.append(
            f"Relative observations: {'on' if self._use_relative.isChecked() else 'off'}"
        )
        if self._use_relative.isChecked():
            lines.append(f"  min confidence: {self._relative_min_conf.value():g}")
        if self._cross_pair_max_px.value() > 0.0:
            lines.append(
                f"Cross-pair radius: {self._cross_pair_max_px.value():g}px, "
                f"max {self._cross_pair_max_n.value()}"
            )
        if self._hand_wrist_min_conf.value() > 0.0:
            lines.append(f"Hand rows: min wrist confidence {self._hand_wrist_min_conf.value():g}")
        lines.append("")
        if self._vel_noise_gain_joint.value() > 0.0:
            lines.append(f"Adaptive noise (core): gain {self._vel_noise_gain_joint.value():g}")
        if self._vel_noise_gain_root.value() > 0.0:
            lines.append(f"Adaptive noise (root): gain {self._vel_noise_gain_root.value():g}")
        if self._vel_noise_gain_proximal.value() > 0.0:
            lines.append(
                f"Adaptive noise (proximal): gain {self._vel_noise_gain_proximal.value():g}"
            )
        if self._vel_noise_gain_distal.value() > 0.0:
            lines.append(
                f"Adaptive noise (distal): gain {self._vel_noise_gain_distal.value():g}"
            )
        if self._pose_reg_equal_split.value() > 0.0 or self._pose_reg_rest_pose.value() > 0.0:
            lines.append(
                f"Pose regularization: equal-split {self._pose_reg_equal_split.value():g}, "
                f"rest-pose {self._pose_reg_rest_pose.value():g}"
            )
        if self._soft_limit_noise_std.value() > 0.0:
            lines.append(
                f"Soft joint limits: margin {self._soft_limit_margin.value():g}, "
                f"noise {self._soft_limit_noise_std.value():g}"
            )
        if self._nis_feedback_enabled.isChecked():
            lines.append(
                f"NIS feedback: threshold {self._nis_feedback_threshold.value():g}, "
                f"max multiplier {self._nis_feedback_max_mult.value():g}"
            )
        if self._cross_person_max_world_mm.value() > 0.0:
            lines.append(
                f"Cross-person coupling: {self._cross_person_max_world_mm.value():g}mm, "
                f"min conf {self._cross_person_min_conf.value():g}, "
                f"max {self._cross_person_max_n.value()}"
            )
        if self._hierarchical_enabled.isChecked():
            enabled_groups = [
                self._stage_table.item(i, 1).text()
                for i in range(self._stage_table.rowCount())
                if self._stage_row_enabled(i)
            ]
            lines.append(
                f"Hierarchical solver stages: {', '.join(enabled_groups) or '(none enabled)'}"
            )
        self._summary_text.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------
    # Hierarchical solver stages
    # ------------------------------------------------------------------

    def _on_hierarchical_toggled(self, checked: bool) -> None:
        if checked:
            self._refresh_stage_table()

    def _refresh_stage_table(self) -> None:
        if self._conn is None:
            return
        groups = discover_stage_groups(self._conn, self._skeleton_ids)
        self._stage_table.setRowCount(len(groups))
        for i, group in enumerate(groups):
            chk_container = QWidget()
            chk_layout = QHBoxLayout(chk_container)
            chk_layout.setContentsMargins(0, 0, 0, 0)
            chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            chk = QCheckBox()
            chk.setChecked(True)
            chk.toggled.connect(self._update_config_status_label)
            chk_layout.addWidget(chk)
            self._stage_table.setCellWidget(i, 0, chk_container)

            name_item = QTableWidgetItem(group)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._stage_table.setItem(i, 1, name_item)

            for j, (_field, _label) in enumerate(_STAGE_OVERRIDE_COLUMNS):
                edit = NumericLineEdit()
                edit.setPlaceholderText("inherit")
                edit.textChanged.connect(lambda _text: self._update_config_status_label())
                self._stage_table.setCellWidget(i, 2 + j, edit)

    def _load_stage_overrides(self, config_id: str) -> None:
        """Populate the Hierarchical solver tab from *config_id*'s existing
        tracker_config_stages rows (if any), and set the enable checkbox and
        each discovered group's own checkbox to match.

        Without this, loading an already-hierarchical config (e.g. a
        trial's default that has stages configured) always showed an empty,
        disabled table -- indistinguishable from "no stages configured" --
        and saving from that state (_sync_stage_overrides() always rebuilds
        from the table, discarding whatever was in the DB) silently deleted
        the real stage selection.
        """
        if self._conn is None:
            return
        saved = {
            r["group_name"]: r
            for r in self._conn.execute(
                "SELECT * FROM tracker_config_stages WHERE tracker_config_id = ?",
                (config_id,),
            ).fetchall()
        }
        self._hierarchical_enabled.blockSignals(True)
        self._hierarchical_enabled.setChecked(bool(saved))
        self._hierarchical_enabled.blockSignals(False)
        self._refresh_stage_table()
        for i in range(self._stage_table.rowCount()):
            group = self._stage_table.item(i, 1).text()
            saved_row = saved.get(group)
            container = self._stage_table.cellWidget(i, 0)
            chk = container.findChild(QCheckBox) if container else None
            if chk is not None:
                chk.setChecked(saved_row is not None)
            if saved_row is None:
                continue
            for j, (field, _label) in enumerate(_STAGE_OVERRIDE_COLUMNS):
                edit = self._stage_table.cellWidget(i, 2 + j)
                value = saved_row[field]
                if edit is not None and value is not None:
                    edit.setText(f"{value:g}")

    def _stage_row_enabled(self, row: int) -> bool:
        container = self._stage_table.cellWidget(row, 0)
        chk = container.findChild(QCheckBox) if container else None
        return chk is not None and chk.isChecked()

    def _validate_stage_overrides(self) -> str | None:
        """Return an error message if any enabled stage's override field isn't a
        valid number (or blank, meaning inherit), else None."""
        if not self._hierarchical_enabled.isChecked():
            return None
        for i in range(self._stage_table.rowCount()):
            if not self._stage_row_enabled(i):
                continue
            group = self._stage_table.item(i, 1).text()
            for j, (_field, label) in enumerate(_STAGE_OVERRIDE_COLUMNS):
                edit = self._stage_table.cellWidget(i, 2 + j)
                if edit and edit.error():
                    return f"Stage '{group}': '{label}' {edit.error()}."
        return None

    def _sync_stage_overrides(self, config_id: str) -> None:
        """Replace *config_id*'s tracker_config_stages rows with the stage
        table's current values, if they differ from the loaded config's.
        Otherwise the rows edit_config() copied from it stay as they are.
        Deletes first: the new selection may add, drop, or re-tune any of them.
        """
        if (self._loaded_snapshot is not None
                and self._collect_stage_snapshot() == self._loaded_stage_snapshot):
            return
        with self._conn:
            self._conn.execute(
                "DELETE FROM tracker_config_stages WHERE tracker_config_id = ?", (config_id,)
            )
            if not self._hierarchical_enabled.isChecked():
                return
            for i in range(self._stage_table.rowCount()):
                if not self._stage_row_enabled(i):
                    continue
                group_name = self._stage_table.item(i, 1).text()
                overrides = []
                for j, (_field, _label) in enumerate(_STAGE_OVERRIDE_COLUMNS):
                    edit = self._stage_table.cellWidget(i, 2 + j)
                    text = edit.text().strip() if edit else ""
                    overrides.append(parse_decimal(text) if text else None)
                self._conn.execute(
                    "INSERT INTO tracker_config_stages"
                    " (tracker_config_id, group_name, process_noise_std,"
                    "  process_noise_vel_std, velocity_half_life_s, pose_noise_std,"
                    "  calib_noise_std, outlier_threshold, init_joint_std,"
                    "  init_velocity_std)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (config_id, group_name, *overrides),
                )


# ---------------------------------------------------------------------------
# Readiness of a run on a time map
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyRunPlan:
    """What a run on a time-map sequence is pinned to, and why it cannot start."""

    timing: RunTiming
    cameras: tuple[str, ...]  # labels of the sequence's contributing cameras, sorted
    summary: str
    refusals: tuple[str, ...]


def policy_run_plan(conn: sqlite3.Connection, sequence_id: str, skeleton_id: str | None) -> PolicyRunPlan | None:
    """The plan of a run on *sequence_id*, or None when it runs on legacy sync anchors."""
    try:
        timing = resolve_run_timing(conn, sequence_id)
    except ValueError:
        return None
    if SyncConfigRepository(conn).is_legacy(timing.sync_config_id):
        return None
    capture_id = sequence_run_info(conn, sequence_id)["shot_id"]
    cameras = tuple(_get_sequence_cameras(conn, timing.sync_config_id, sequence_id))
    calibration, placed = labels_with_extrinsics(conn, capture_id)
    # The wording of the tracker's own camera loader.
    refusals = [f"No extrinsic entry for camera '{c}' in calibration '{calibration}'"
                for c in cameras if c not in placed]
    if not cameras:
        refusals.append(f"No contributing cameras found for sequence: {sequence_id}")
    if skeleton_id is not None:
        content = skeleton_yaml(conn, skeleton_id)
        models = missing_pose_models(conn, sequence_id, content) if content else []
        if models:
            refusals.append(missing_pose_model_message(models))
    span = ("chosen by the tracker (the sequence was built on another configuration)"
            if timing.start_s is None else f"{timing.start_s:.3f} – {timing.end_s:.3f} s")
    states = ", ".join(f"{c}: {'extrinsics' if c in placed else 'NO extrinsics'}" for c in cameras)
    lines = [f"Timing: {timing_name(conn, timing.sync_config_id)}",
             f"Time range: {span}   Extrinsics calibration: {(calibration or 'none applied')[:8]}",
             f"Cameras — {states}"]
    return PolicyRunPlan(timing, cameras, "\n".join(lines), tuple(refusals))


def _binary_info_text(binary: Path) -> str:
    """One line on the chosen tracker binary: its build type and version."""
    if not binary.is_file():
        return "Not found. Build an optimized tracker or browse to one."
    build = binary_build_type(binary)
    if build is None:
        kind = "Build type unknown (no meson build directory around it)."
    else:
        note = " — debug build, too slow for tracking" if is_debug_build(build) else ""
        kind = f"Meson build type '{build[0]}', optimization {build[1]}{note}"
    return f"{kind} · {describe_version(binary)}"


_BINARY_KEY = "tracker/binary"          # the tracker the last run was started with


def _settings() -> QSettings:
    from app.ui.main_window import _SETTINGS_APP, _SETTINGS_ORG
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def _offered_binary(session_path: str) -> Path:
    """The tracker to put in the binary field: the newest of those known here."""
    remembered = _settings().value(_BINARY_KEY, "")
    found = newest_binary([remembered, _DEFAULT_BINARY, *known_binaries(Path(session_path))])
    return found if found.is_file() else _DEFAULT_BINARY


# ---------------------------------------------------------------------------
# Background thread
# ---------------------------------------------------------------------------


_PROGRESS_LINE = re.compile(r"\s*Progress:\s*(\d+)/(\d+)\s*\(([0-9.]+)%\)")
# Lines the tracker prints at the start of a phase without step progress, and the phase they start.
_PHASE_LINES = (
    ("Initializing tracker", "Initialising the tracker"),
    ("Running RTS backward smoother", "Smoothing"),
    ("Smoothed ", "Writing results"),
    ("tracking_run_id:", "Writing statistics"),
)
# The tracker prints its step progress every 10 steps.
_PROGRESS_EVERY = 10


class _RunPhase:
    """What a tracker run is doing, in words beside its progress bar, with the seconds spent on it.

    The bar shows the step progress while the tracker steps and turns busy in the phases without one, so a
    run that smooths or writes its results after the last step still shows it is alive. The tracker's
    output is buffered, so after the last step the phase lines may come late: the last progress line
    already starts "Finishing".
    """

    def __init__(self, bar: QProgressBar, label: QLabel) -> None:
        self._bar, self._label = bar, label
        self._timer = QTimer(label)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._show)
        self._key, self._text, self._since, self._range = "", "", 0.0, ""

    def start(self, start_s: float | None, end_s: float | None) -> None:
        """Show a run starting on the range *start_s* to *end_s* seconds (None: the sequences' range)."""
        self._range = f" {start_s:.1f}–{end_s:.1f} s" if start_s is not None and end_s is not None else ""
        self._key = ""
        self.set("Starting")
        self._timer.start()

    def set(self, text: str, value: float | None = None, key: str | None = None) -> None:
        """Show the phase *text*; *value* is its percent done, None for a busy bar. The seconds count from
        when the phase *key* (default *text*) began."""
        key = key or text
        if key != self._key:
            self._key, self._since = key, time.monotonic()
        self._text = text
        if value is None:
            self._bar.setRange(0, 0)
        else:
            self._bar.setRange(0, 100)
            self._bar.setValue(int(value))
        self._show()

    def line(self, line: str) -> bool:
        """Follow a line of tracker output; True when it is a progress line, which is not logged."""
        if m := _PROGRESS_LINE.match(line):
            step, total = int(m.group(1)), int(m.group(2))
            if step + _PROGRESS_EVERY >= total:
                self.set("Finishing (smoothing and writing results)")
            else:
                self.set(f"Tracking{self._range}: step {step}/{total}", float(m.group(3)), key="tracking")
            return True
        for start, phase in _PHASE_LINES:
            if line.strip().startswith(start):
                self.set(phase)
        return False

    def stop(self, text: str, value: int) -> None:
        """End the display with *text* and the bar at *value* percent."""
        self._timer.stop()
        self._bar.setRange(0, 100)
        self._bar.setValue(value)
        self._label.setText(text)

    def _show(self) -> None:
        self._label.setText(f"{self._text}{' ·' if '…' in self._text else '…'} {time.monotonic() - self._since:.0f} s")

    def fine_timing(self, text: str, share: float) -> None:
        """Show how far the fine timing is that the run waits for (:attr:`FineTiming.waiting`)."""
        self.set(text or "Starting", 100 * share if text else None, key="fine timing" if text else None)


class _CancellableThread(QThread):
    """A thread running one tracker process that can be stopped from the GUI thread."""

    cancelled = False
    _process: subprocess.Popen | None = None
    _fine: tuple | None = None

    @property
    def process_started(self) -> bool:
        """Whether the tracker process was started, which may have written a run."""
        return self._process is not None

    def wait_for_fine_timing(self, conn: sqlite3.Connection, fine: FineTiming, sequence_ids: list[str],
                             sync_config_id: str, start_s: float | None, end_s: float | None) -> None:
        """Have the thread time the run's range finely before it starts the tracker.

        Args:
            conn: The session.
            fine: Times the range, and reports to the window.
            sequence_ids: The sequences of the run.
            sync_config_id: The timing the run would use otherwise.
            start_s: Start of the run in seconds; None takes the trial's.
            end_s: Its end.
        """
        info = sequence_run_info(conn, sequence_ids[0])
        trial = conn.execute("SELECT time_start_s, time_end_s FROM trials WHERE id = ?",
                             (info["trial_id"],)).fetchone() or (None, None)
        self._fine = (fine, sequence_ids, info["shot_id"], trial[0] if start_s is None else start_s,
                      trial[1] if end_s is None else end_s, sync_config_id)

    def _time_finely(self) -> bool:
        """Give the tracker the timing with the fine stretches; False if the run is not to start."""
        if self._fine is None:
            return True
        fine, sequence_ids, *what = self._fine
        try:
            with contextlib.closing(open_session(self._kwargs["session_path"])) as conn:
                config = fine.timing(conn, *what, cancelled=lambda: self.cancelled, say=self.line_output.emit)
                self._kwargs["sync_config_id"] = sync_config_argument(conn, config, sequence_ids)
        except InterruptedError:
            return False
        except (sqlite3.Error, OSError) as error:
            self.line_output.emit(f"The session cannot be read: {error}")
            return False
        return not self.cancelled

    def _started_process(self, process: subprocess.Popen) -> None:
        self._process = process
        if self.cancelled:  # requested before the process existed
            process.kill()

    def cancel(self) -> None:
        self.cancelled = True
        if self._process is not None:
            self._process.kill()


class _TrackerThread(_CancellableThread):
    """Runs run_tracker() in a background thread and emits Qt signals."""

    line_output = Signal(str)
    # exit_code as `object`, not `int`: on Windows, a process killed before
    # main() runs (e.g. a missing DLL dependency) reports its NTSTATUS code
    # as the return code, which is always > INT32_MAX -- marshalling that
    # into a C++ `int` signal argument overflows (a real crash reported as
    # "libshiboken: Overflow" once, traced to exactly this).
    tracking_finished = Signal(object, str)  # exit_code, run_id (empty str if None)

    def __init__(
        self,
        *,
        session_path: str,
        sequence_id: str,
        skeleton_id: str,
        config_id: str,
        output_dir: Path,
        binary_path: Path,
        person_id: int,
        start_time: float | None,
        end_time: float | None,
        smooth: bool,
        sync_config_id: str | None = None,
        kp_choice_model_path: Path | None = None,
        kp_confidence_scale: float | None = None,
        seg_run_id: str | None = None,
        seg_mask_label: int | None = None,
        seg_revision: int | None = None,
        dot: DotInputs = DotInputs(),
    ) -> None:
        super().__init__()
        self._kwargs = dict(
            sync_config_id=sync_config_id,
            kp_choice_model_path=kp_choice_model_path,
            kp_confidence_scale=kp_confidence_scale,
            seg_run_id=seg_run_id,
            seg_mask_label=seg_mask_label,
            seg_revision=seg_revision,
            dot=dot,
            session_path=Path(session_path),
            sequence_id=sequence_id,
            skeleton_id=skeleton_id,
            config_id=config_id,
            output_dir=output_dir,
            binary_path=binary_path,
            person_id=person_id,
            start_time=start_time,
            end_time=end_time,
            smooth=smooth,
        )

    def run(self) -> None:
        if not self._time_finely():
            self.tracking_finished.emit(1, "")
            return
        result: TrackerResult = _run_tracker(
            **self._kwargs, on_progress=self.line_output.emit, on_start=self._started_process)
        self.tracking_finished.emit(result.exit_code, result.run_id or "")


class _MultiPersonTrackerThread(_CancellableThread):
    """Runs run_multi_person_tracker() in a background thread and emits Qt signals.

    Mirrors _TrackerThread above but for the ``--person``-mode multi-person
    CLI path (Stage 1 of the cross-person relative observations plan -- see
    docs/roadmap/features/error-improvements/phase5-cross-person-plan.md).
    """

    line_output = Signal(str)
    # run_ids: list[str | None], one per PersonRunSpec passed in, same order.
    tracking_finished = Signal(object, object)  # exit_code, run_ids

    def __init__(
        self,
        *,
        session_path: str,
        persons: list[PersonRunSpec],
        output_dir: Path,
        binary_path: Path,
        start_time: float | None,
        end_time: float | None,
        smooth: bool,
        sync_config_id: str | None = None,
        seg_run_id: str | None = None,
        seg_revision: int | None = None,
    ) -> None:
        super().__init__()
        self._kwargs = dict(
            sync_config_id=sync_config_id,
            seg_run_id=seg_run_id,
            seg_revision=seg_revision,
            session_path=Path(session_path),
            persons=persons,
            output_dir=output_dir,
            binary_path=binary_path,
            start_time=start_time,
            end_time=end_time,
            smooth=smooth,
        )

    def run(self) -> None:
        if not self._time_finely():
            self.tracking_finished.emit(1, [])
            return
        result: MultiPersonResult = _run_multi_person_tracker(
            **self._kwargs, on_progress=self.line_output.emit, on_start=self._started_process
        )
        self.tracking_finished.emit(result.exit_code, result.run_ids)


# ---------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------


class RunTrackerWidget(QWidget):
    """Configure and run the posetrak tracker against an open session database."""

    run_finished = Signal(str)  # emits tracking_run_id on successful completion

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._conn: sqlite3.Connection | None = None
        self._session_path: str | None = None
        self._run_id: str | None = None
        self._thread: _TrackerThread | _MultiPersonTrackerThread | None = None
        self._bvh_process = None
        # (skeleton_id, display name), refreshed once per set_session() and
        # shared by every person row's skeleton combo.
        self._all_skeletons: list[tuple[str, str]] = []
        # Display label per person row, captured at run start (for
        # _show_multi_results() -- the table itself may change before the
        # run finishes if the user starts editing it again).
        self._multi_run_labels: list[str] | None = None
        # Set while the included people's sequences run on a time map.
        self._plan: PolicyRunPlan | None = None
        self._dot_skeletons: dict[str, bool] = {}       # skeleton id -> whether it has dot slots
        self._sequence_dots: dict[str, bool] = {}       # sequence id -> whether it holds dots
        self._independence: dict[tuple, list[str]] = {}  # warnings of the decisions a subject follows
        # (sequence id, its tracking run ids before the run) of the run in progress.
        self._runs_before: list[tuple[str, set[str]]] = []

        self._fine_timing = FineTiming()
        self._config_widget = TrackerConfigWidget()

        # ---- People group -------------------------------------------------
        # Person names are only defined per detection run (sequence_persons is
        # a 1:1 name label per pose_observation_sequences row, itself one per
        # person per detection run -- see
        # docs/roadmap/features/error-improvements/phase5-cross-person-plan.md).
        # So: pick a Trial first (the natural "track together" scope --
        # cross-person anchoring needs shared cameras/world space, which every
        # detection run in one trial shares by construction), then one row per
        # person named within it; each row's Detection run choices are
        # whichever detection runs in that trial produced a sequence for that
        # name, and each row keeps its own Skeleton (people have different
        # body proportions).
        self._trial_combo = QComboBox()
        self._trial_combo.currentIndexChanged.connect(self._on_trial_changed)
        trial_form = QFormLayout()
        trial_form.addRow("Trial:", self._trial_combo)

        self._people_table = QTableWidget(0, 5)
        self._people_table.setHorizontalHeaderLabels(
            ["Person", "Detection run", "Skeleton", "Placements", ""]
        )
        header = self._people_table.horizontalHeader()
        # The name columns share the width; their boxes elide long names in the middle.
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column in (1, 2, 3):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self._people_table.horizontalHeaderItem(3).setToolTip(
            "Marker placement set of a subject with dots: the run tracks with the skeleton\n"
            "composed from it (choosing one selects it) and records the set.")
        self._people_table.verticalHeader().setVisible(False)
        self._people_table.setMinimumHeight(90)
        self._people_table.setMaximumHeight(120)
        self._people_table.setToolTip(
            "If this trial's capture has defined persons (CapturePanel's\n"
            "Persons section), one row per person is listed with a checkbox\n"
            "for whether to include them in this run. Otherwise, row 1 is\n"
            "the primary person and can't be removed; \"Add person…\" tracks\n"
            "another named person from the same trial alongside them.\n"
            "Either way, tracking multiple people together interleaves them\n"
            "frame-by-frame (enables cross-person anchoring if Cross-person\n"
            "distance above is set > 0), and each keeps their own detection\n"
            "run and skeleton."
        )

        self._add_person_btn = QPushButton("Add person…")
        self._add_person_btn.clicked.connect(self._add_person_row)

        people_layout = QVBoxLayout()
        people_layout.addLayout(trial_form)
        people_layout.addWidget(self._people_table)
        add_person_row = QHBoxLayout()
        add_person_row.addStretch()
        add_person_row.addWidget(self._add_person_btn)
        people_layout.addLayout(add_person_row)
        # The time range, which every run is given, stays in view above the tall configuration tabs.
        range_form = QFormLayout()
        people_layout.addLayout(range_form)
        self._skeleton_source_label = QLabel()  # where each preselected skeleton came from
        self._skeleton_source_label.setWordWrap(True)
        people_layout.addWidget(self._skeleton_source_label)
        self._markers_box = MarkersBox()
        self._markers_box.setVisible(False)
        self._markers_box.changed.connect(self._show_independence)
        people_layout.addWidget(self._markers_box)

        people_box = QGroupBox("People")
        people_box.setLayout(people_layout)

        # ---- Run group --------------------------------------------------
        self._out_dir_edit = QLineEdit()
        self._out_dir_edit.setPlaceholderText(
            "Leave empty for <session-dir>/posetrak_results/<shot>/<skeleton>/"
        )
        out_browse_btn = QPushButton("Browse…")
        out_browse_btn.clicked.connect(self._browse_out_dir)
        out_row = QHBoxLayout()
        out_row.addWidget(self._out_dir_edit, 1)
        out_row.addWidget(out_browse_btn)

        self._binary_edit = QLineEdit(str(_DEFAULT_BINARY))
        bin_browse_btn = QPushButton("Browse…")
        bin_browse_btn.clicked.connect(self._browse_binary)
        bin_row = QHBoxLayout()
        bin_row.addWidget(self._binary_edit, 1)
        bin_row.addWidget(bin_browse_btn)

        self._binary_info = QLabel()  # one line: wrapping makes the form reserve three
        self._binary_edit.textChanged.connect(self._show_binary_info)
        self._show_binary_info()

        self._start_edit = NumericLineEdit(None)
        self._end_edit = NumericLineEdit(None)
        for edit in (self._start_edit, self._end_edit):
            edit.setToolTip("Seconds on the run's timing; empty: the range of the sequences.")
            edit.editingFinished.connect(self._show_independence)
        range_row = QHBoxLayout()
        range_row.addWidget(self._start_edit)
        range_row.addWidget(QLabel("to"))
        range_row.addWidget(self._end_edit)
        range_row.addWidget(QLabel("s"))
        range_row.addStretch()

        range_form.addRow("Time range:", range_row)
        run_form = QFormLayout()
        run_form.addRow("Output directory:", out_row)
        run_form.addRow("Tracker binary:", bin_row)
        run_form.addRow("", self._binary_info)

        self._timing_label = QLabel()
        self._timing_label.setWordWrap(True)
        self._timing_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._refusal_label = QLabel()
        self._refusal_label.setWordWrap(True)
        self._refusal_label.setStyleSheet("color: #b00020;")
        timing_layout = QVBoxLayout()
        timing_layout.addWidget(self._timing_label)
        timing_layout.addWidget(self._refusal_label)
        self._timing_box = QGroupBox("Timing and cameras")
        self._timing_box.setLayout(timing_layout)
        self._timing_box.setVisible(False)

        run_box = QGroupBox("Run")
        run_box.setLayout(run_form)

        # ---- Run button -------------------------------------------------
        self._set_trial_default_chk = QCheckBox("Set as trial default")
        self._set_trial_default_chk.setToolTip(
            "After this run starts, make its tracker configuration this\n"
            "trial's default -- future runs in this trial will start from\n"
            "it (see the trial's \"Default tracker settings\" row), instead of\n"
            "needing to be set up manually each time."
        )

        self._run_btn = QPushButton("Run Tracker")
        self._run_btn.setEnabled(False)
        self._run_btn.clicked.connect(self._start_tracking)

        # ---- Progress group (hidden until run starts) -------------------
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._status_label = QLabel("")
        self._phase = _RunPhase(self._progress_bar, self._status_label)
        self._fine_timing.waiting.connect(self._show_fine_timing)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(9)
        self._log.setFont(mono)
        self._log.setMaximumHeight(160)

        self._cancel_btn = QPushButton("Cancel run")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(lambda: self.cancel())

        prog_layout = QVBoxLayout()
        prog_layout.addWidget(self._progress_bar)
        prog_layout.addWidget(self._status_label)
        prog_layout.addWidget(SkipButton(self._fine_timing, "Track now with quick timing"),
                              alignment=Qt.AlignmentFlag.AlignLeft)
        prog_layout.addWidget(self._log)
        self._prog_box = QGroupBox("Progress")
        self._prog_box.setLayout(prog_layout)
        self._prog_box.setVisible(False)

        # ---- Results group (hidden until run completes) ----------------
        self._results_label = QLabel("")
        self._results_label.setWordWrap(True)
        self._export_bvh_btn = QPushButton("Export BVH…")
        self._export_bvh_btn.clicked.connect(self._export_bvh)

        results_layout = QVBoxLayout()
        results_layout.addWidget(self._results_label)
        results_layout.addWidget(self._export_bvh_btn)
        self._results_box = QGroupBox("Results")
        self._results_box.setLayout(results_layout)
        self._results_box.setVisible(False)

        # ---- Root layout ------------------------------------------------
        # The setup part scrolls when the window is too low for it, so that
        # what blocks a run, the Run and Cancel buttons, progress and results
        # stay on screen. Within it only the tracker-configuration widget
        # stretches. People first (who's being tracked), then the (usually much
        # taller) configuration tabs, then the run-mechanics controls (output
        # dir, binary path).
        setup = QWidget()
        setup_layout = QVBoxLayout(setup)
        setup_layout.setContentsMargins(0, 0, 0, 0)
        setup_layout.addWidget(people_box)
        setup_layout.addWidget(self._config_widget, 1)
        setup_layout.addWidget(run_box)
        setup_layout.addWidget(self._set_trial_default_chk)

        root = QVBoxLayout(self)
        root.addWidget(_tab_page(setup), 1)
        root.addWidget(self._timing_box)
        self._skeleton_reason_label = QLabel()  # why Run is disabled; outside the scrolled part
        self._skeleton_reason_label.setWordWrap(True)
        self._skeleton_reason_label.setStyleSheet("color: #b00020;")
        self._skeleton_reason_label.hide()
        root.addWidget(self._skeleton_reason_label)
        run_row = QHBoxLayout()
        run_row.addWidget(self._run_btn, 1)
        run_row.addWidget(self._cancel_btn)
        root.addLayout(run_row)
        root.addWidget(self._prog_box)
        root.addWidget(self._results_box)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_session(self, conn: sqlite3.Connection, session_path: str) -> None:
        """Supply open session connection and the path to its .db file."""
        self._conn = conn
        self._session_path = session_path
        self._binary_edit.setText(str(_offered_binary(session_path)))
        self._config_widget.set_connection(conn)
        self._refresh_skeletons()
        self._refresh_trials()
        self._update_run_btn()

    def is_running(self) -> bool:
        return self._thread is not None

    def cancel(self, *, wait: bool = False) -> None:
        """Stop the tracker process of the run in progress, if any.

        With *wait*, also record the stopped run before returning, for a caller
        that is about to discard the widget.
        """
        thread = self._thread
        if thread is None:
            return
        self._cancel_btn.setEnabled(False)
        self._phase.set("Cancelling")
        thread.cancel()
        if wait:
            thread.tracking_finished.disconnect()
            thread.wait()
            self._finish_cancelled()

    def preselect_sequence(self, seq_id: str) -> None:
        """Pre-select and lock the Trial/Person/Detection run that *seq_id*
        resolves to, so the person whose panel this dialog was opened from
        stays included in the run.

        Call after set_session(). Trial and the matched person's row are
        locked so the user cannot change them away when this widget is
        embedded in a PersonPanel; Skeleton stays editable.

        In capture_persons mode (a checkbox per defined person -- see
        _insert_capture_person_rows()) every *other* row is left in place
        and toggleable, so cross-person tracking started from one person's
        panel can still add the rest of the roster. Regression, fixed
        2026-08-24: this used to unconditionally drop every row but the
        matched one, a behavior that predates the checkbox roster and
        silently collapsed every capture_persons-mode run down to one
        person, with "Add person..." hidden in that mode leaving no way
        back.
        """
        row = self._conn.execute(
            "SELECT dr.trial_id, dr.id AS detection_run_id, sp.person_name"
            " FROM pose_observation_sequences pos"
            " JOIN detection_runs dr ON dr.id = pos.detection_run_id"
            " LEFT JOIN sequence_persons sp"
            "        ON sp.sequence_id = pos.id AND sp.person_id = 0"
            " WHERE pos.id = ?",
            (seq_id,),
        ).fetchone()
        if row is None or row["person_name"] is None:
            return
        if row["trial_id"] is None:
            self._select_sequence_without_trial(seq_id, row["person_name"])
            return

        for i in range(self._trial_combo.count()):
            if self._trial_combo.itemData(i)["trial_id"] == row["trial_id"]:
                self._trial_combo.setCurrentIndex(i)
                break
        self._trial_combo.setEnabled(False)

        # Column 0 holds a QComboBox (legacy free-text-person mode, one row)
        # or a QCheckBox per row (capture_persons mode, one row per defined
        # person) -- see _row_included()/_row_person_name(). Find whichever
        # row matches this sequence's person.
        target_row: int | None = None
        for r in range(self._people_table.rowCount()):
            widget = self._people_table.cellWidget(r, 0)
            if isinstance(widget, QCheckBox):
                if widget.text() == row["person_name"]:
                    target_row = r
            elif widget is not None:
                for i in range(widget.count()):
                    if widget.itemData(i) == row["person_name"]:
                        widget.setCurrentIndex(i)
                        target_row = r
                        break
            if target_row is not None:
                break

        if target_row is not None:
            person_widget = self._people_table.cellWidget(target_row, 0)
            if isinstance(person_widget, QCheckBox):
                # capture_persons mode: the roster is fixed and every other
                # person's row must stay selectable for cross-person
                # tracking -- only lock the one row this sequence resolves
                # to, instead of discarding the rest of the roster.
                person_widget.setChecked(True)
            else:
                # Legacy free-text mode has no fixed roster to preserve --
                # collapse down to the single matched row, as before.
                while self._people_table.rowCount() > 1:
                    if target_row == 0:
                        self._people_table.removeRow(1)
                    else:
                        self._people_table.removeRow(0)
                        target_row -= 1
            person_widget.setEnabled(False)

            dr_combo = self._people_table.cellWidget(target_row, 1)
            if dr_combo is not None:
                for i in range(dr_combo.count()):
                    if dr_combo.itemData(i)[3] == row["detection_run_id"]:
                        dr_combo.setCurrentIndex(i)
                        break
                dr_combo.setEnabled(False)

        self._update_run_btn()

    def _select_sequence_without_trial(self, seq_id: str, person_name: str) -> None:
        """Offer the one sequence of a detection run that belongs to no trial, locked."""
        info = sequence_run_info(self._conn, seq_id)
        label = info["capture_label"] or f"capture{info['capture_number']:03d}"
        self._trial_combo.addItem(
            f"{label} — no trial: {person_name}",
            {"trial_id": None, "sequence_id": seq_id, "person_name": person_name,
             "capture_id": info["shot_id"]})
        self._trial_combo.setCurrentIndex(self._trial_combo.count() - 1)
        self._trial_combo.setEnabled(False)

    def _insert_sequence_row(self, data: dict) -> None:
        sequence = sequence_run_info(self._conn, data["sequence_id"])
        self._people_table.insertRow(0)
        include = QCheckBox(data["person_name"])
        include.setChecked(True)
        include.setEnabled(False)
        self._people_table.setCellWidget(0, 0, include)
        runs = _ElidedComboBox()
        self._add_detection_run(runs, sequence, (data["sequence_id"], sequence["time_start_s"],
                                                 sequence["time_end_s"], sequence["detection_run_id"]))
        runs.setEnabled(False)
        self._people_table.setCellWidget(0, 1, runs)
        skeletons = self._make_skeleton_combo()
        self._preselect_skeleton(
            skeletons, sequence["shot_id"], sequence["capture_person_id"],
            data["person_name"], sequence["default_skeleton_id"])
        skeletons.currentIndexChanged.connect(self._update_run_btn)
        self._people_table.setCellWidget(0, 2, skeletons)
        self._people_table.setCellWidget(0, 3, self._make_placement_combo(skeletons, data["sequence_id"]))

    def _show_binary_info(self) -> None:
        self._binary_info.setText(_binary_info_text(Path(self._binary_edit.text())))

    def _refresh_plan(self) -> None:
        """Show the timing and cameras of a run on a time map, and what blocks it."""
        plans = []
        for row in range(self._people_table.rowCount()):
            data = self._row_detection_run_data(row)
            if self._conn is not None and self._row_included(row) and data is not None:
                plans.append((self._row_person_name(row),
                              policy_run_plan(self._conn, data[0], self._row_skeleton_id(row))))
        timed = [(name, plan) for name, plan in plans if plan is not None]
        self._timing_box.setVisible(bool(timed))
        if not timed:
            self._plan = None
            return
        first = timed[0][1]
        refusals = list(dict.fromkeys(r for _, plan in timed for r in plan.refusals))
        if len(timed) != len(plans) or any(
                plan.timing.sync_config_id != first.timing.sync_config_id for _, plan in timed):
            refusals.append("The included people run on different timings; track them separately.")
        self._plan = PolicyRunPlan(first.timing, first.cameras, first.summary, tuple(refusals))
        self._timing_label.setText("\n\n".join(
            plan.summary if len(timed) == 1 else f"{name}\n{plan.summary}" for name, plan in timed))
        self._refusal_label.setText("\n".join(refusals))
        self._refusal_label.setVisible(bool(refusals))

    def _refresh_run_cameras(self) -> None:
        """Give the velocity-mode picker the cameras as the tracker numbers them: those with
        observations in any included sequence, in label order."""
        labels: set[str] = set()
        for row in range(self._people_table.rowCount()):
            data = self._row_detection_run_data(row)
            if self._conn is not None and self._row_included(row) and data is not None:
                timing = resolve_run_timing(self._conn, data[0])
                labels.update(_get_sequence_cameras(self._conn, timing.sync_config_id, data[0]))
        self._config_widget.follow_run_cameras(sorted(labels))

    # ------------------------------------------------------------------
    # Data refresh
    # ------------------------------------------------------------------

    def _refresh_skeletons(self) -> None:
        from posetrak.db.manage_skeleton import skeleton_picker_labels

        self._all_skeletons = []
        if self._conn is None:
            return
        # Need parent_id/created_at too -- skeleton_picker_labels() uses them
        # to flag a skeleton that has a same-named, newer descendant (see
        # that function's docstring for the real bug this avoids).
        rows = self._conn.execute(
            "SELECT id, name, parent_id, created_at FROM skeletons"
        ).fetchall()
        labels = skeleton_picker_labels(rows)
        self._all_skeletons = sorted(
            ((r["id"], labels[r["id"]]) for r in rows), key=lambda pair: pair[1]
        )

    def _skeleton_name(self, skel_id: str | None) -> str | None:
        for sid, name in self._all_skeletons:
            if sid == skel_id:
                return name
        return None

    def _refresh_trials(self) -> None:
        self._trial_combo.blockSignals(True)
        self._trial_combo.clear()
        if self._conn is not None:
            rows = self._conn.execute(
                # DISTINCT: a trial can have several detection runs (re-runs);
                # each just needs to have produced at least one sequence.
                "SELECT DISTINCT t.id AS trial_id, t.name AS trial_name,"
                "       t.time_start_s, t.time_end_s,"
                "       cap.label AS capture_label, cap.capture_number,"
                "       cap.extrinsic_calibration_id"
                " FROM trials t"
                " JOIN captures cap ON cap.id = t.capture_id"
                " JOIN detection_runs dr ON dr.trial_id = t.id"
                " JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
                " ORDER BY cap.capture_number, t.time_start_s"
            ).fetchall()
            for r in rows:
                self._trial_combo.addItem(self._trial_label(r), r)
        self._trial_combo.blockSignals(False)
        self._on_trial_changed()

    @staticmethod
    def _trial_label(r: sqlite3.Row) -> str:
        capture = r["capture_label"] or f"capture{r['capture_number']:03d}"
        trial_name = r["trial_name"] or "(unnamed trial)"
        duration = r["time_end_s"] - r["time_start_s"]
        label = (
            f"{capture} — {trial_name}"
            f"  [{r['time_start_s']:.1f}–{r['time_end_s']:.1f}s, {duration:.1f}s]"
        )
        if not r["extrinsic_calibration_id"]:
            label += "  ⚠ no extrinsics"
        return label

    def _current_trial_id(self) -> str | None:
        data = self._trial_combo.currentData()
        return data["trial_id"] if data is not None else None

    def _person_names_for_trial(self, trial_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT sp.person_name"
            " FROM sequence_persons sp"
            " JOIN pose_observation_sequences pos ON pos.id = sp.sequence_id"
            " JOIN detection_runs dr ON dr.id = pos.detection_run_id"
            " WHERE dr.trial_id = ? AND sp.person_id = 0"
            " ORDER BY sp.person_name",
            (trial_id,),
        ).fetchall()
        return [r["person_name"] for r in rows]

    def _detection_runs_for_person(self, trial_id: str, person_name: str) -> list[sqlite3.Row]:
        return list(self._conn.execute(
            "SELECT dr.id AS detection_run_id, dr.created_at, dr.detector_model,"
            "       dr.pose_model, dr.status,"
            "       pos.id AS seq_id, pos.time_start_s, pos.time_end_s"
            " FROM detection_runs dr"
            " JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
            " JOIN sequence_persons sp ON sp.sequence_id = pos.id"
            " WHERE dr.trial_id = ? AND sp.person_name = ? AND sp.person_id = 0"
            " ORDER BY dr.created_at DESC",
            (trial_id, person_name),
        ).fetchall())

    def _capture_id_for_trial(self, trial_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT capture_id FROM trials WHERE id = ?", (trial_id,)
        ).fetchone()
        return row["capture_id"] if row is not None else None

    def _detection_runs_for_capture_person(
        self, trial_id: str, capture_person_id: str, name: str
    ) -> list[sqlite3.Row]:
        """Detection runs in *trial_id* with observations for the capture
        person *capture_person_id* -- matches by that link where set,
        falling back to an exact person_name match for sequences written
        before capture_persons existed (capture_person_id IS NULL)."""
        return list(self._conn.execute(
            "SELECT dr.id AS detection_run_id, dr.created_at, dr.detector_model,"
            "       dr.pose_model, dr.status,"
            "       pos.id AS seq_id, pos.time_start_s, pos.time_end_s"
            " FROM detection_runs dr"
            " JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
            " JOIN sequence_persons sp ON sp.sequence_id = pos.id"
            " WHERE dr.trial_id = ? AND sp.person_id = 0"
            "   AND (sp.capture_person_id = ?"
            "        OR (sp.capture_person_id IS NULL AND sp.person_name = ?))"
            " ORDER BY dr.created_at DESC",
            (trial_id, capture_person_id, name),
        ).fetchall())

    def _add_detection_run(self, combo: QComboBox, r: sqlite3.Row, data: tuple) -> None:
        """Add a detection run to *combo* under its name and range as the session tree shows them.

        Args:
            combo: The row's detection run box.
            r: The run's ``detection_run_id``, ``created_at``, ``detector_model``, ``pose_model`` and ``status``.
            data: The item's data: (sequence id, start, end, detection run id).
        """
        name, start, end = self._conn.execute(
            "SELECT name, time_start_s, time_end_s FROM detection_runs WHERE id = ?",
            (r["detection_run_id"],)).fetchone()
        label = name or "Detection"
        if start is not None and end is not None:
            label += f"  {start:.1f}–{end:.1f} s"
        if r["status"] != "complete":
            label += f"  ⚠ {r['status']}"
        combo.addItem(label, data)
        combo.setItemData(combo.count() - 1,
                          f"{r['detection_run_id']}\ncreated {r['created_at'][:19]}\n"
                          f"{r['detector_model']}/{r['pose_model']}", Qt.ItemDataRole.ToolTipRole)

    def _make_skeleton_combo(self) -> QComboBox:
        combo = _ElidedComboBox()
        for skel_id, name in self._all_skeletons:
            combo.addItem(name, skel_id)
        return combo

    def _preselect_skeleton(
        self, combo: QComboBox, capture_id: str, person_id: str | None, name: str,
        default_id: str | None,
    ) -> None:
        """Select the person's default skeleton, else that of their newest tracking run,
        else a "(choose)" entry without a skeleton: never merely the first one listed."""
        if combo.itemText(0) != _CHOOSE_SKELETON:
            combo.insertItem(0, _CHOOSE_SKELETON, None)
        index, source = 0, ""
        last = last_tracked_skeleton(self._conn, capture_id, person_id, name)
        ran_at = None
        if last is not None:
            ran_at = datetime.fromisoformat(last["ran_at"].replace("Z", "+00:00")).astimezone()
        # A person of a capture added after the calibration has no default yet.
        calibration = None
        if default_id is None and person_id is not None:
            calibration = calibration_in_use(self._conn, person_id)
            default_id = calibration and calibration["skeleton_id"]
        if default_id is not None and combo.findData(default_id) > 0:
            index = combo.findData(default_id)
            source = (f"the skeleton calibrated on trial {calibration['trial_name']}" if calibration
                      else "the person's default skeleton")
            if last is not None and last["skeleton_id"] != default_id:
                used = dict(self._all_skeletons).get(last["skeleton_id"], "another one")
                source += f"; the last tracking run, {ran_at:%Y-%m-%d %H:%M}, used {used}"
        elif last is not None:
            index = combo.findData(last["skeleton_id"])
            source = f"skeleton of the last tracking run, {ran_at:%Y-%m-%d %H:%M}"
        combo.setProperty("preselected", (combo.itemData(index), source))
        combo.setCurrentIndex(index)

    def _show_skeleton_notes(self) -> list[str]:
        """Say where each included person's skeleton came from; return who still lacks one."""
        notes, missing = [], []
        for row in range(self._people_table.rowCount()):
            combo = self._people_table.cellWidget(row, 2)
            if combo is None or not self._row_included(row):
                continue
            name = self._row_person_name(row)
            if combo.currentData() is None:
                missing.append(name)
                continue
            preselected, source = combo.property("preselected") or (None, "")
            placements = self._people_table.cellWidget(row, 3)
            if self._row_placement_set(row) is not None:
                source = f"the skeleton of placement set {placements.currentText().strip()}"
            elif combo.currentData() != preselected:
                source = "skeleton chosen here"
            if self._row_dots_ignored(row):
                source += "; it has no dot slots, so the tracker will not use the dots of this sequence"
            notes.append(f"{name}: {source}")
        self._skeleton_source_label.setText("\n".join(notes))
        self._skeleton_source_label.setVisible(bool(notes))
        reason = ""
        if missing and not self._all_skeletons:
            reason = "This session has no skeletons. Add one with Session > Manage skeletons…"
        elif missing:
            reason = f"Choose a skeleton for {', '.join(missing)} to run the tracker."
        self._skeleton_reason_label.setText(reason)
        self._skeleton_reason_label.setVisible(bool(reason))
        return missing

    def _row_detection_run_data(self, row: int) -> tuple[str, float, float, str] | None:
        combo = self._people_table.cellWidget(row, 1)
        return combo.currentData() if combo is not None else None

    def _row_skeleton_id(self, row: int) -> str | None:
        combo = self._people_table.cellWidget(row, 2)
        return combo.currentData() if combo is not None else None

    def _row_included(self, row: int) -> bool:
        """Whether *row* should be tracked. Column 0 holds a QComboBox
        (person picker) in the legacy free-text-person mode -- always
        included, no per-row opt-out -- or a QCheckBox (person name as its
        label) in the capture_persons mode, where inclusion is the whole
        point of the checkbox. See _insert_capture_person_rows()."""
        widget = self._people_table.cellWidget(row, 0)
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        return True

    def _row_person_name(self, row: int) -> str:
        widget = self._people_table.cellWidget(row, 0)
        if widget is None:
            return ""
        return widget.text() if isinstance(widget, QCheckBox) else widget.currentText()

    def _insert_person_row(
        self, trial_id: str, used_names: set[str], *, removable: bool
    ) -> int | None:
        names = [n for n in self._person_names_for_trial(trial_id) if n not in used_names]
        if not names:
            return None

        row = self._people_table.rowCount()
        self._people_table.insertRow(row)

        person_combo = QComboBox()
        for n in names:
            person_combo.addItem(n, n)
        self._people_table.setCellWidget(row, 0, person_combo)

        dr_combo = _ElidedComboBox()
        dr_combo.currentIndexChanged.connect(self._update_run_btn)
        self._people_table.setCellWidget(row, 1, dr_combo)
        skeleton_combo = self._make_skeleton_combo()
        self._people_table.setCellWidget(row, 2, skeleton_combo)
        placement_combo = self._make_placement_combo(skeleton_combo, None)
        self._people_table.setCellWidget(row, 3, placement_combo)
        capture_id = self._capture_id_for_trial(trial_id)

        def _person_changed() -> None:
            # Found by widget: removing a row above moves this one up.
            for r in range(self._people_table.rowCount()):
                if self._people_table.cellWidget(r, 0) is person_combo:
                    self._preselect_skeleton(
                        skeleton_combo, capture_id, None, person_combo.currentData(), None)
                    self._refresh_detection_run_combo(r)
                    data = self._row_detection_run_data(r)
                    self._fill_placements(placement_combo, data[0] if data else None)

        person_combo.currentIndexChanged.connect(_person_changed)
        skeleton_combo.currentIndexChanged.connect(self._update_run_btn)

        if removable:
            remove_btn = QPushButton("✕")
            remove_btn.setFixedWidth(28)
            remove_btn.setToolTip("Remove this person")
            remove_btn.clicked.connect(self._make_remove_handler(remove_btn))
            self._people_table.setCellWidget(row, 4, remove_btn)

        _person_changed()
        return row

    def _refresh_detection_run_combo(self, row: int) -> None:
        person_combo = self._people_table.cellWidget(row, 0)
        dr_combo = self._people_table.cellWidget(row, 1)
        if person_combo is None or dr_combo is None:
            return
        trial_id = self._current_trial_id()
        person_name = person_combo.currentData()
        dr_combo.clear()
        if trial_id is not None and person_name is not None:
            for r in self._detection_runs_for_person(trial_id, person_name):
                self._add_detection_run(
                    dr_combo, r, (r["seq_id"], r["time_start_s"], r["time_end_s"], r["detection_run_id"]))
        self._update_run_btn()

    def _make_remove_handler(self, button: QPushButton):
        def _remove() -> None:
            for r in range(self._people_table.rowCount()):
                if self._people_table.cellWidget(r, 4) is button:
                    self._people_table.removeRow(r)
                    break
            self._update_run_btn()

        return _remove

    def _add_person_row(self) -> None:
        trial_id = self._current_trial_id()
        if trial_id is None:
            QMessageBox.information(
                self, "Select a trial first", "Choose a Trial before adding people."
            )
            return
        used_names = {
            self._people_table.cellWidget(r, 0).currentData()
            for r in range(self._people_table.rowCount())
            if self._people_table.cellWidget(r, 0) is not None
        }
        row = self._insert_person_row(trial_id, used_names, removable=True)
        if row is None:
            QMessageBox.information(
                self, "No other people", "No other person names found for this trial."
            )

    def _insert_capture_person_rows(self, trial_id: str, persons: list[sqlite3.Row]) -> None:
        """Populate the people table from *persons* (the trial's capture's
        defined capture_persons), one row per person with observations in
        this trial -- data-source switch described in the config-improvements
        design doc, "Person model", D3. Unlike the legacy free-text mode,
        the roster here is fixed (defined via CapturePanel's Persons
        section, not ad hoc per run): each row is a checkbox for whether to
        include that person in this run, a detection-run picker (only
        enabled when more than one exists for this person in this trial),
        and a skeleton combo (see _preselect_skeleton()).
        """
        capture_id = self._capture_id_for_trial(trial_id)
        for person in persons:
            detection_runs = self._detection_runs_for_capture_person(
                trial_id, person["id"], person["name"]
            )
            if not detection_runs:
                continue  # nothing to track for this person in this trial

            row = self._people_table.rowCount()
            self._people_table.insertRow(row)

            include_chk = QCheckBox(person["name"])
            include_chk.setChecked(True)
            include_chk.toggled.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 0, include_chk)

            dr_combo = _ElidedComboBox()
            for r in detection_runs:
                self._add_detection_run(
                    dr_combo, r, (r["seq_id"], r["time_start_s"], r["time_end_s"], r["detection_run_id"]))
            dr_combo.setEnabled(len(detection_runs) > 1)
            dr_combo.currentIndexChanged.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 1, dr_combo)

            skeleton_combo = self._make_skeleton_combo()
            self._preselect_skeleton(
                skeleton_combo, capture_id, person["id"], person["name"],
                person["default_skeleton_id"])
            skeleton_combo.currentIndexChanged.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 2, skeleton_combo)
            self._people_table.setCellWidget(
                row, 3, self._make_placement_combo(skeleton_combo, detection_runs[0]["seq_id"]))

    def _insert_object_rows(self, trial_id: str) -> None:
        """One row per capture object with a sequence in the trial, not included until ticked: an
        object is tracked together with the persons, its dots assigned jointly with theirs."""
        capture_id = self._capture_id_for_trial(trial_id)
        for obj in self._conn.execute(
                "SELECT id, name, default_skeleton_id FROM capture_objects WHERE capture_id = ? ORDER BY name",
                (capture_id,)).fetchall():
            runs = self._conn.execute(
                "SELECT dr.id AS detection_run_id, dr.created_at, dr.detector_model, dr.pose_model, dr.status,"
                "       pos.id AS seq_id, pos.time_start_s, pos.time_end_s"
                " FROM detection_runs dr JOIN pose_observation_sequences pos ON pos.detection_run_id = dr.id"
                " WHERE dr.trial_id = ? AND dr.capture_object_id = ? ORDER BY dr.created_at DESC",
                (trial_id, obj["id"])).fetchall()
            if not runs:
                continue
            row = self._people_table.rowCount()
            self._people_table.insertRow(row)
            include_chk = QCheckBox(obj["name"])
            include_chk.setProperty("object", True)
            include_chk.setToolTip("An object: tracked together with the persons ticked here.")
            include_chk.toggled.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 0, include_chk)
            dr_combo = _ElidedComboBox()
            for r in runs:
                self._add_detection_run(
                    dr_combo, r, (r["seq_id"], r["time_start_s"], r["time_end_s"], r["detection_run_id"]))
            dr_combo.setEnabled(len(runs) > 1)
            dr_combo.currentIndexChanged.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 1, dr_combo)
            skeleton_combo = self._make_skeleton_combo()
            self._preselect_skeleton(skeleton_combo, capture_id, None, obj["name"], obj["default_skeleton_id"])
            skeleton_combo.currentIndexChanged.connect(self._update_run_btn)
            self._people_table.setCellWidget(row, 2, skeleton_combo)
            self._people_table.setCellWidget(row, 3, self._make_placement_combo(skeleton_combo, runs[0]["seq_id"]))

    def _make_placement_combo(self, skeletons: QComboBox, sequence_id: str | None) -> QComboBox:
        """The placement sets of the subject of *sequence_id*; choosing one selects its skeleton in
        *skeletons*, and choosing another skeleton there leaves the set."""
        combo = _ElidedComboBox()

        def chosen() -> None:
            set_id = combo.currentData()
            if set_id is not None:
                skeleton = load_set(self._conn, set_id)[0].skeleton_id
                if skeletons.findData(skeleton) < 0:
                    skeletons.addItem(self._skeleton_name(skeleton) or skeleton[:12], skeleton)
                skeletons.setCurrentIndex(skeletons.findData(skeleton))
            self._update_run_btn()

        def skeleton_changed() -> None:
            set_id = combo.currentData()
            if set_id is not None and load_set(self._conn, set_id)[0].skeleton_id != skeletons.currentData():
                combo.setCurrentIndex(0)

        self._fill_placements(combo, sequence_id)
        combo.currentIndexChanged.connect(chosen)
        skeletons.currentIndexChanged.connect(skeleton_changed)
        chosen()
        return combo

    def _fill_placements(self, combo: QComboBox, sequence_id: str | None) -> None:
        """List the subject's placement sets that composed a skeleton, newest first, and select the
        one it is tracked with by default (see ``default_placement_set``)."""
        subject = subject_id_for_sequence(self._conn, sequence_id) if sequence_id else None
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("(none)", None)
        if subject is not None:
            sets = self._conn.execute(
                "SELECT id, name, created_at FROM marker_placement_sets WHERE subject_id = ?"
                " AND skeleton_id IS NOT NULL ORDER BY created_at DESC, rowid DESC", (subject,)).fetchall()
            repeated = Counter(r["name"] for r in sets)
            for r in sets:
                when = r["created_at"][:16].replace("T", " ")
                # The time tells apart sets saved under one name.
                combo.addItem(f"{r['name']}  {when}" if repeated[r["name"]] > 1 else r["name"], r["id"])
                combo.setItemData(combo.count() - 1, f"{r['name']}\n{r['id']}\ncreated {when}",
                                  Qt.ItemDataRole.ToolTipRole)
        default = default_placement_set(self._conn, subject) if subject is not None else None
        combo.setCurrentIndex(max(combo.findData(default), 0) if default else 0)
        combo.blockSignals(False)

    def _row_placement_set(self, row: int) -> str | None:
        combo = self._people_table.cellWidget(row, 3)
        return combo.currentData() if isinstance(combo, QComboBox) else None

    def _row_is_object(self, row: int) -> bool:
        return bool(self._people_table.cellWidget(row, 0).property("object"))

    def _row_has_dots(self, row: int) -> bool:
        """Whether the row's subject is tracked with dot slots."""
        skeleton = self._row_skeleton_id(row)
        if self._row_placement_set(row) is not None:
            return True
        if skeleton is None:
            return False
        if skeleton not in self._dot_skeletons:
            try:
                self._dot_skeletons[skeleton] = has_dot_slots(self._conn, skeleton)
            except (ValueError, TypeError, yaml.YAMLError):
                self._dot_skeletons[skeleton] = False
        return self._dot_skeletons[skeleton]

    def _row_dots_ignored(self, row: int) -> bool:
        """Whether the row's sequence holds dots that its skeleton, having no dot slots, leaves unused.

        Args:
            row: The row of the people table.

        Returns:
            True when the sequence has dots and neither the skeleton nor a placement set gives it dot slots.
        """
        data = self._row_detection_run_data(row)
        if data is None or self._row_skeleton_id(row) is None or self._row_has_dots(row):
            return False
        if data[0] not in self._sequence_dots:
            self._sequence_dots[data[0]] = bool(sequence_dot_runs(self._conn, data[0]))
        return self._sequence_dots[data[0]]

    def _run_range(self) -> tuple[float | None, float | None]:
        """The time range typed for the run; None where the field is empty."""
        return tuple(None if not e.text().strip() or e.error() else e.value()
                     for e in (self._start_edit, self._end_edit))

    def _refresh_markers(self) -> None:
        """Offer the Markers group for the included subjects with dot slots."""
        subjects = [DotSubject(self._row_person_name(r), data[0]) for r in range(self._people_table.rowCount())
                    if self._row_included(r) and (data := self._row_detection_run_data(r)) is not None
                    and self._row_has_dots(r)]
        config = self._conn.execute(
            "SELECT * FROM tracker_configs WHERE id = ?",
            (self._config_widget.loaded_config_id or BASELINE_CONFIG_ID,)).fetchone() if self._conn else None
        self._markers_box.follow(self._conn, self._current_trial_id(), subjects, config)
        self._show_independence()

    def _show_independence(self) -> None:
        """Say which score ranges and truth sets the followed decisions make the run's score dependent on."""
        if self._conn is None or self._markers_box.isHidden():
            return
        choice = self._markers_box.choice()
        lines: list[str] = []
        if choice.edits_trial is not None:
            start, end = self._run_range()
            for r in range(self._people_table.rowCount()):
                data = self._row_detection_run_data(r)
                if not (self._row_included(r) and data is not None and self._row_has_dots(r)):
                    continue
                key = (choice.detection_run, choice.edits_trial, data[0], start, end)
                if key not in self._independence:
                    try:
                        dot = dot_inputs(self._conn, DotChoice(choice.detection_run, choice.edits_trial),
                                         subject_id_for_sequence(self._conn, data[0]))
                        self._independence[key] = independence_warnings(self._conn, dot, start, end)
                    except (ValueError, sqlite3.Error) as exc:
                        self._independence[key] = [str(exc)]
                lines += [f"{self._row_person_name(r)}: {w}" for w in self._independence[key]]
        self._markers_box.show_warnings(lines)

    def _current_skeleton_ids(self) -> list[str]:
        return [
            sid for row in range(self._people_table.rowCount())
            if self._row_included(row) and (sid := self._row_skeleton_id(row)) is not None
        ]

    def _update_run_btn(self) -> None:
        ok = len(self._all_skeletons) > 0 and any(
            self._row_included(row) and self._row_detection_run_data(row) is not None
            for row in range(self._people_table.rowCount())
        )
        self._refresh_plan()
        self._refresh_run_cameras()
        blocked = self._plan is not None and bool(self._plan.refusals)
        missing = self._show_skeleton_notes()
        self._run_btn.setEnabled(ok and not blocked and not missing and self._thread is None)
        self._config_widget.set_skeleton_ids(self._current_skeleton_ids())
        self._refresh_markers()

    def _on_trial_changed(self) -> None:
        trial_id = self._current_trial_id()
        data = self._trial_combo.currentData()
        without_trial = isinstance(data, dict) and "sequence_id" in data
        self._config_widget.forget_default()
        self._config_widget.clear_velocity_cameras()
        self._independence.clear()
        self._people_table.setRowCount(0)
        self._set_trial_default_chk.setEnabled(not without_trial)
        if without_trial:
            self._add_person_btn.setVisible(False)
            self._insert_sequence_row(data)
        elif trial_id is not None:
            capture_id = self._capture_id_for_trial(trial_id)
            persons = list_persons(self._conn, capture_id) if capture_id else []
            if persons:
                self._insert_capture_person_rows(trial_id, persons)
                self._insert_object_rows(trial_id)
                self._add_person_btn.setVisible(False)
            else:
                # No capture_persons defined for this capture yet (not
                # adopted, or a pre-existing capture) -- fall back to the
                # original free-text-name discovery so existing captures
                # keep working unchanged until someone defines persons for
                # them via CapturePanel's Persons section.
                self._insert_person_row(trial_id, used_names=set(), removable=False)
                self._add_person_btn.setVisible(True)
        self._update_run_btn()
        if without_trial:
            self._config_widget.load_default(
                capture_id=data["capture_id"], skeleton_ids=self._current_skeleton_ids())
        else:
            self._load_trial_default_config(trial_id)
        self._refresh_markers()

    def _load_trial_default_config(self, trial_id: str | None) -> None:
        """Load *trial_id*'s default tracker config for the included people's
        skeletons into the config widget -- see TrackerConfigWidget.load_default().
        Called after _update_run_btn() has built the people table.
        """
        if self._conn is None or trial_id is None:
            return
        self._config_widget.load_default(trial_id=trial_id, skeleton_ids=self._current_skeleton_ids())

    def _maybe_set_trial_default(self, config_id: str) -> None:
        """If "Set as trial default" is checked, repoint the current
        trial's default_tracker_config_id to *config_id* -- the snapshot
        just created for this run."""
        if not self._set_trial_default_chk.isChecked():
            return
        trial_id = self._current_trial_id()
        if trial_id is not None:
            set_default_tracker_config(self._conn, config_id, trial_id=trial_id)

    def _browse_out_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select output directory")
        if path:
            self._out_dir_edit.setText(path)

    def _browse_binary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select posetrak binary", "", "All files (*)")
        if path:
            self._binary_edit.setText(path)

    def _start_tracking(self) -> None:
        if self._conn is None or self._session_path is None:
            return

        binary = Path(self._binary_edit.text())
        if not binary.exists():
            QMessageBox.critical(
                self,
                "Binary not found",
                f"Cannot find tracker binary:\n{binary}\n\n"
                "Build the optimised release first:\n"
                "  meson setup optbuild --buildtype=release\n"
                "  meson compile -C optbuild",
            )
            return

        people: list[tuple[str, str, float, float, str]] = []
        rows: list[int] = []
        for row in range(self._people_table.rowCount()):
            if not self._row_included(row):
                continue
            data = self._row_detection_run_data(row)
            skel_id = self._row_skeleton_id(row)
            if data is None or skel_id is None:
                QMessageBox.critical(
                    self, "Cannot run tracker",
                    "Every included person needs both a detection run and a skeleton selected.",
                )
                return
            seq_id, t0, t1, _dr_id = data
            person_name = self._row_person_name(row)
            dr_label = self._people_table.cellWidget(row, 1).currentText()
            people.append((seq_id, skel_id, t0, t1, f"{person_name} — {dr_label}"))
            rows.append(row)

        if not people:
            QMessageBox.critical(
                self, "Cannot run tracker", "Include at least one person to track."
            )
            return

        primary_seq_id, primary_skel_id, time_start_s, time_end_s, _ = people[0]

        self._refresh_plan()
        plan = self._plan
        if plan is not None:
            refusals = list(plan.refusals)
            if is_debug_build(binary_build_type(binary)):
                refusals.append(f"{binary} is a debug build. Choose an optimized tracker build.")
            if refusals:
                QMessageBox.critical(self, "Cannot run tracker", "\n".join(refusals))
                return
            time_start_s, time_end_s = plan.timing.start_s, plan.timing.end_s
        if len(people) > 1:
            # Subjects are stepped together: the overlap of their sequences, as track run-persons takes
            # it; left to the tracker when the run is pinned to another timing than they were built on.
            built = plan is None or sync_config_argument(
                self._conn, plan.timing.sync_config_id, [p[0] for p in people]) is None
            time_start_s = max(p[2] for p in people) if built else None
            time_end_s = min(p[3] for p in people) if built else None
        start, end = self._run_range()
        time_start_s = time_start_s if start is None else start
        time_end_s = time_end_s if end is None else end
        markers = not self._markers_box.isHidden()
        seg_run_id = self._markers_box.seg_run_id() if markers else None
        sync_config_id = sync_config_argument(
            self._conn, plan.timing.sync_config_id, [p[0] for p in people]) if plan else None
        problem = (self._markers_box.error() if markers else None) or binary_problem(
            binary, Path(self._session_path), [p[0] for p in people],
            tuple(f for f, v in (("--sync-config", sync_config_id), ("--seg-run-id", seg_run_id)) if v))
        if problem:
            QMessageBox.critical(self, "Cannot run tracker", problem)
            return

        err = self._check_sequence_ready(primary_seq_id)
        if err:
            QMessageBox.critical(self, "Cannot run tracker", err)
            return

        config_err = self._config_widget.validation_error()
        if config_err:
            QMessageBox.critical(self, "Cannot run tracker", config_err)
            return

        out_dir = self._resolve_out_dir(primary_seq_id, primary_skel_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        base = self._config_widget.loaded_config_id or BASELINE_CONFIG_ID
        config_id = edit_config(
            self._conn, base, is_named=False, **self._config_widget.collect_overrides()
        )
        self._config_widget.sync_stage_overrides(config_id)
        if markers:
            was_on = self._conn.execute("SELECT dot_seg_mask_enabled FROM tracker_configs WHERE id = ?",
                                        (config_id,)).fetchone()[0]
            strict, off = self._markers_box.strict(bool(was_on))
            apply_strict_mask(self._conn, config_id, strict, off=off)
        if len(people) > 1:
            config_id, _ = run_anchor_config(self._conn, config_id, has_object=any(map(self._row_is_object, rows)),
                                             switch=None)
        try:
            persons, seg_revision = self._subject_specs(people, rows, config_id, seg_run_id, plan)
        except ValueError as exc:
            QMessageBox.critical(self, "Cannot run tracker", str(exc))
            return

        choice_model_path, confidence_scale = None, None
        if plan is not None and len(people) == 1:
            if _uses_window_choice(self._conn, config_id):
                problem = window_choice_problem(self._conn, config_id, seg_run=seg_run_id)
                if problem:
                    QMessageBox.critical(self, "Cannot run tracker", problem)
                    return
                choice_model_path, confidence_scale, _ = prepare_window_choice(
                    self._conn, primary_seq_id, out_dir)

        self._maybe_set_trial_default(config_id)
        _settings().setValue(_BINARY_KEY, str(binary))
        self._runs_before = [(p[0], tracking_run_ids(self._conn, p[0])) for p in people]
        self._run_id = None
        self._multi_run_labels = None

        self._phase.start(time_start_s, time_end_s)
        self._log.clear()
        self._prog_box.setVisible(True)
        self._results_box.setVisible(False)
        self._run_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)

        if len(people) > 1:
            self._multi_run_labels = [label for _, _, _, _, label in people]
            thread = _MultiPersonTrackerThread(
                session_path=self._session_path,
                persons=persons,
                output_dir=out_dir,
                binary_path=binary,
                start_time=time_start_s,
                end_time=time_end_s,
                smooth=True,
                sync_config_id=sync_config_id,
                seg_run_id=seg_run_id,
                seg_revision=seg_revision,
            )
            thread.line_output.connect(self._on_output)
            thread.tracking_finished.connect(self._on_multi_finished)
        else:
            thread = _TrackerThread(
                session_path=self._session_path,
                sequence_id=primary_seq_id,
                skeleton_id=primary_skel_id,
                config_id=config_id,
                output_dir=out_dir,
                binary_path=binary,
                person_id=0,
                start_time=time_start_s,
                end_time=time_end_s,
                smooth=True,
                sync_config_id=sync_config_id,
                kp_choice_model_path=choice_model_path,
                kp_confidence_scale=confidence_scale,
                seg_run_id=seg_run_id,
                seg_mask_label=persons[0].seg_mask_label,
                seg_revision=seg_revision,
                dot=persons[0].dot,
            )
            thread.line_output.connect(self._on_output)
            thread.tracking_finished.connect(self._on_finished)

        if plan is not None:
            thread.wait_for_fine_timing(self._conn, self._fine_timing, [p[0] for p in people],
                                        plan.timing.sync_config_id, time_start_s, time_end_s)
        self._thread = thread
        thread.start()

    def _subject_specs(self, people: list[tuple], rows: list[int], config_id: str, seg_run_id: str | None,
                       plan: PolicyRunPlan | None) -> tuple[list[PersonRunSpec], int | None]:
        """The run's subjects and mask revision, built as ``track run`` and ``track run-persons`` build
        them (``posetrak.tracker.subjects``). Raises ValueError with what blocks the run."""
        markers = not self._markers_box.isHidden()
        revision = None
        if seg_run_id is not None:
            configs = [plan.timing.sync_config_id] if plan else [
                sequence_run_info(self._conn, p[0])["sync_config_id"] for p in people]
            revision = pin_segmentation(self._conn, seg_run_id, self._markers_box.seg_revision(), configs)
        choice = self._markers_box.choice() if markers else DotChoice()
        specs = []
        for (seq_id, skel_id, *_), row in zip(people, rows):
            name = self._row_person_name(row)
            try:
                specs.append(subject_spec(
                    self._conn, seq_id, skel_id, config_id, choice, placement_set=self._row_placement_set(row),
                    seg_run_id=seg_run_id, seg_label=self._markers_box.label_of(name) if markers else None))
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        names = [self._row_person_name(r) for r in rows]
        if problem := joint_problem(self._conn, list(zip(names, specs)), seg_run_id):
            raise ValueError(problem)
        return specs, revision

    def _check_sequence_ready(self, seq_id: str) -> str | None:
        """Return an error message if the sequence is missing sync or extrinsics, else None."""
        row = self._conn.execute(
            "SELECT s.label, s.extrinsic_calibration_id, pos.sync_config_id"
            " FROM pose_observation_sequences pos"
            " JOIN captures s ON s.id = pos.shot_id"
            " WHERE pos.id = ?",
            (seq_id,),
        ).fetchone()
        if row is None:
            return f"Sequence '{seq_id}' not found in the database."
        shot = row["label"] or seq_id[:12]
        if not row["sync_config_id"]:
            return (
                f"Capture \"{shot}\" has no timing.\n\n"
                "Set the timing in the capture page of the main application before "
                "tracking."
            )
        if not row["extrinsic_calibration_id"]:
            return (
                f"Capture \"{shot}\" has no extrinsic calibration.\n\n"
                "Set the camera positions in the capture page of the main application "
                "before tracking."
            )
        return None

    def _resolve_out_dir(self, seq_id: str, skel_id: str) -> Path:
        explicit = self._out_dir_edit.text().strip()
        if explicit:
            return Path(explicit)
        db_dir = Path(self._session_path).parent
        seq_row = self._conn.execute(
            "SELECT sh.label, sh.capture_number"
            " FROM pose_observation_sequences pos"
            " JOIN captures sh ON sh.id = pos.shot_id"
            " WHERE pos.id = ?",
            (seq_id,),
        ).fetchone()
        shot = (
            seq_row["label"] if seq_row and seq_row["label"]
            else f"capture{seq_row['capture_number']:03d}" if seq_row
            else "capture"
        )
        skel_name = (self._skeleton_name(skel_id) or "skeleton").replace(" ", "_")
        return db_dir / "posetrak_results" / shot / skel_name / "tracking"

    def _show_fine_timing(self, text: str, share: float) -> None:
        if self._thread is not None and not self._thread.cancelled:
            self._phase.fine_timing(text, share)

    def _on_output(self, line: str) -> None:
        if not self._phase.line(line):
            self._log.appendPlainText(line)

    def _finish_cancelled(self) -> None:
        """Record a stopped run and return the widget to its idle state."""
        thread, self._thread = self._thread, None
        thread.wait()
        for sequence_id, earlier in self._runs_before:
            fail_cancelled_runs(self._conn, sequence_id, earlier)
        self._phase.stop("Cancelled. A partly written run is kept, marked as failed." if thread.process_started
                         else "Cancelled before the tracking started.", 0)
        self._cancel_btn.setEnabled(False)
        self._update_run_btn()

    def _ended(self, exit_code: int) -> bool:
        """Common end of a run; True when it was cancelled and has no results to handle."""
        if self._thread is not None and self._thread.cancelled and exit_code != 0:
            self._finish_cancelled()
            return True
        self._thread = None
        self._cancel_btn.setEnabled(False)
        self._update_run_btn()
        return False

    def _on_finished(self, exit_code: int, run_id: str) -> None:
        if self._ended(exit_code):
            return
        self._run_id = run_id or None

        if exit_code != 0:
            self._phase.stop(f"Tracker exited with code {exit_code}.", 0)
            detail = _describe_windows_exit_code(exit_code)
            if detail:
                QMessageBox.critical(self, "Tracker failed to start", detail)
            return

        self._phase.stop("Tracking complete.", 100)
        self._show_results()
        if self._run_id:
            self.run_finished.emit(self._run_id)

    def _on_multi_finished(self, exit_code: int, run_ids: list) -> None:
        if self._ended(exit_code):
            return

        if exit_code != 0:
            self._phase.stop(f"Tracker exited with code {exit_code}.", 0)
            detail = _describe_windows_exit_code(exit_code)
            if detail:
                QMessageBox.critical(self, "Tracker failed to start", detail)
            return

        self._phase.stop("Tracking complete.", 100)
        self._show_multi_results(run_ids)
        # Emit run_finished for the primary person's run only -- e.g. so a
        # PersonPanel embedding this widget can select the new run for the
        # person it's showing. Other people's runs are separate tracking_runs
        # rows visible in the main tree.
        if run_ids and run_ids[0]:
            self.run_finished.emit(run_ids[0])

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _show_multi_results(self, run_ids: list) -> None:
        if self._conn is None or not self._multi_run_labels:
            return
        lines = []
        for label, run_id in zip(self._multi_run_labels, run_ids):
            if not run_id:
                lines.append(f"{label}: (no run_id — tracker exited early)")
                continue
            # person_id = 0 always -- every person lives in their own sequence.
            row = self._conn.execute(
                "SELECT COUNT(*) AS total,"
                "       SUM(CASE WHEN tracking_lost = 0 THEN 1 ELSE 0 END) AS tracked,"
                "       AVG(COALESCE(n_inlier_observations, 0)) AS avg_inliers"
                " FROM tracking_results"
                " WHERE run_id = ? AND person_id = 0 AND is_smoothed = 0",
                (run_id,),
            ).fetchone()
            if row and row["total"]:
                total = row["total"]
                tracked = row["tracked"] or 0
                pct = 100.0 * tracked / total
                avg = row["avg_inliers"] or 0.0
                lines.append(
                    f"{label} — run {run_id[:12]}…: "
                    f"{tracked}/{total} steps ({pct:.1f}%), avg inliers {avg:.1f}"
                )
            else:
                lines.append(f"{label} — run {run_id[:12]}…: (no per-frame stats)")
        self._results_label.setText("\n".join(lines))
        self._results_box.setVisible(True)
        # BVH export below only knows about a single run_id -- default it to
        # the primary person; export for the other people's runs from
        # wherever those tracking_runs rows surface in the main tree.
        self._run_id = run_ids[0] if run_ids else None

    def _show_results(self) -> None:
        if self._conn is None or self._run_id is None:
            return
        # person_id = 0 always -- every person lives in their own sequence.
        row = self._conn.execute(
            "SELECT COUNT(*) AS total,"
            "       SUM(CASE WHEN tracking_lost = 0 THEN 1 ELSE 0 END) AS tracked,"
            "       AVG(COALESCE(n_inlier_observations, 0)) AS avg_inliers"
            " FROM tracking_results"
            " WHERE run_id = ? AND person_id = 0 AND is_smoothed = 0",
            (self._run_id,),
        ).fetchone()
        if row and row["total"]:
            total = row["total"]
            tracked = row["tracked"] or 0
            pct = 100.0 * tracked / total
            avg = row["avg_inliers"] or 0.0
            text = (
                f"Run: {self._run_id[:16]}…\n"
                f"Tracked: {tracked}/{total} steps ({pct:.1f}%)\n"
                f"Average inliers per step: {avg:.1f}"
            )
        else:
            text = f"Run: {self._run_id[:16]}…\n(No per-frame stats available.)"
        self._results_label.setText(text)
        self._results_box.setVisible(True)

    # ------------------------------------------------------------------
    # BVH export
    # ------------------------------------------------------------------

    def _export_bvh(self) -> None:
        if self._run_id is None or self._session_path is None:
            return
        out_path, _ = QFileDialog.getSaveFileName(self, "Save BVH file", "", "BVH files (*.bvh)")
        if not out_path:
            return

        export_script = _TOOLS_DIR / "export_bvh.py"
        self._status_label.setText("Exporting BVH…")
        self._export_bvh_btn.setEnabled(False)

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._bvh_process = proc

        def _done(code: int, _status) -> None:
            self._bvh_process = None
            self._export_bvh_btn.setEnabled(True)
            if code == 0:
                self._status_label.setText(f"BVH exported: {Path(out_path).name}")
                QMessageBox.information(self, "Export complete",
                                        f"BVH file written to:\n{out_path}")
            else:
                output = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
                self._status_label.setText("BVH export failed.")
                QMessageBox.critical(
                    self, "Export failed",
                    f"export_bvh.py exited with code {code}.\n\n{output[-800:]}",
                )

        proc.finished.connect(_done)
        proc.start(
            sys.executable,
            [
                str(export_script),
                "--session-db", self._session_path,
                "--run-id",     self._run_id,
                "--person-id",  "0",  # every person lives in their own sequence
                "--smoothed",
                "--output",     out_path,
            ],
        )


# ---------------------------------------------------------------------------
# Dialog
# ---------------------------------------------------------------------------


class RunTrackerDialog(QDialog):
    """Standalone dialog for running the tracker (accessible from pose window)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_path: str,
        sequence_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run Tracker")
        # Wide enough for the widest Hierarchical-solver-tab-included config
        # tab strip (West-positioned, horizontal labels -- see
        # _HorizontalTabBar) to show every tab name at once instead of
        # falling back to scroll arrows; tall enough, screen permitting, for
        # the whole setup part, the "Timing and cameras" box and the Run
        # button without needing an immediate manual resize.
        self.setMinimumWidth(900)
        self.setMinimumHeight(700)
        screen = self.screen().availableGeometry()
        self.resize(min(1200, screen.width() - 40), min(920, screen.height() - 40))

        self._widget = RunTrackerWidget()
        self._widget.set_session(conn, session_path)
        if sequence_id is not None:
            self._widget.preselect_sequence(sequence_id)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self._widget, 1)
        layout.addWidget(buttons)

    def done(self, result: int) -> None:
        """Closing during a run cancels it, after confirmation."""
        if self._widget.is_running():
            answer = QMessageBox.question(
                self, "Tracker is running", "Closing this dialog cancels the tracker run. Cancel it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            self._widget.cancel(wait=True)
        super().done(result)


class ObjectRunTrackerDialog(QDialog):
    """Run the tracker against a single marker-based-mocap object sequence
    (marker-based-mocap design doc §7.1) -- the GUI entry point for
    tracking an object.

    Deliberately not RunTrackerWidget: that widget is built entirely around
    multi-person tracking (a trial → people table, cross-person coupling,
    hierarchical child stages), none of which applies to a rigid prop --
    one object is always exactly one sequence, one skeleton, one track
    (person_id=0), tracked alone. This dialog is the same idea stripped to
    what an object actually needs: pick a skeleton, adjust the tracker
    config (TrackerConfigWidget is generic, not person-specific -- its
    cross-person/hierarchical tabs are simply unused here), pick a time
    range, run. Reuses the exact same execution path
    (run_tracker()/_TrackerThread) PersonPanel's single-person case uses,
    so nothing here is throwaway if a trial-level launcher (running the
    tracker across several detection runs) later calls into this same
    machinery from a different entry point.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        session_path: str,
        sequence_id: str,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Run Tracker")
        self.setMinimumWidth(820)
        self.setMinimumHeight(650)
        self.resize(880, 760)

        self._conn = conn
        self._session_path = session_path
        self._sequence_id = sequence_id
        self._thread: _TrackerThread | None = None
        self._run_id: str | None = None
        self._fine_timing = FineTiming()
        self._runs_before: set[str] = set()

        seq = conn.execute(
            "SELECT time_start_s, time_end_s FROM pose_observation_sequences WHERE id = ?",
            (sequence_id,),
        ).fetchone()
        time_start_s = seq["time_start_s"] if seq else 0.0
        time_end_s = seq["time_end_s"] if seq else 0.0

        from posetrak.db.manage_skeleton import skeleton_picker_labels

        rows = conn.execute("SELECT id, name, parent_id, created_at FROM skeletons").fetchall()
        labels = skeleton_picker_labels(rows)
        self._skeletons = sorted(
            ((r["id"], labels[r["id"]]) for r in rows), key=lambda pair: pair[1]
        )

        self._config_widget = TrackerConfigWidget()
        self._config_widget.set_connection(conn)

        self._skeleton_combo = QComboBox()
        for skel_id, name in self._skeletons:
            self._skeleton_combo.addItem(name, skel_id)
        self._skeleton_combo.currentIndexChanged.connect(self._on_skeleton_changed)

        self._start_spin = DecimalSpinBox()
        self._start_spin.setRange(0.0, 100_000.0)
        self._start_spin.setDecimals(2)
        self._start_spin.setSuffix(" s")
        self._start_spin.setValue(time_start_s)
        self._end_spin = DecimalSpinBox()
        self._end_spin.setRange(0.0, 100_000.0)
        self._end_spin.setDecimals(2)
        self._end_spin.setSuffix(" s")
        self._end_spin.setValue(time_end_s)
        time_row = QHBoxLayout()
        time_row.addWidget(self._start_spin)
        time_row.addWidget(QLabel("to"))
        time_row.addWidget(self._end_spin)
        time_widget = QWidget()
        time_widget.setLayout(time_row)

        self._out_dir_edit = QLineEdit()
        self._out_dir_edit.setPlaceholderText(
            "Leave empty for <session-dir>/posetrak_results/<shot>/<skeleton>/tracking"
        )
        out_browse_btn = QPushButton("Browse…")
        out_browse_btn.clicked.connect(self._browse_out_dir)
        out_row = QHBoxLayout()
        out_row.addWidget(self._out_dir_edit, 1)
        out_row.addWidget(out_browse_btn)

        self._binary_edit = QLineEdit(str(_DEFAULT_BINARY))
        bin_browse_btn = QPushButton("Browse…")
        bin_browse_btn.clicked.connect(self._browse_binary)
        bin_row = QHBoxLayout()
        bin_row.addWidget(self._binary_edit, 1)
        bin_row.addWidget(bin_browse_btn)

        self._binary_info = QLabel()
        self._binary_edit.textChanged.connect(self._show_binary_info)
        self._show_binary_info()

        form = QFormLayout()
        form.addRow("Skeleton:", self._skeleton_combo)
        form.addRow("Time range:", time_widget)
        form.addRow("Output directory:", out_row)
        form.addRow("Tracker binary:", bin_row)
        form.addRow("", self._binary_info)
        top_box = QGroupBox("Run")
        top_box.setLayout(form)

        self._run_btn = QPushButton("Run Tracker")
        self._run_btn.setEnabled(bool(self._skeletons))
        if not self._skeletons:
            self._run_btn.setToolTip(
                "No skeletons in this session yet -- import the generated prop "
                "skeleton via Session > Manage skeletons…"
            )
        self._run_btn.clicked.connect(self._start_tracking)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._status_label = QLabel("")
        self._phase = _RunPhase(self._progress_bar, self._status_label)
        self._fine_timing.waiting.connect(self._show_fine_timing)
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(9)
        self._log.setFont(mono)
        prog_layout = QVBoxLayout()
        prog_layout.addWidget(self._progress_bar)
        prog_layout.addWidget(self._status_label)
        prog_layout.addWidget(SkipButton(self._fine_timing, "Track now with quick timing"),
                              alignment=Qt.AlignmentFlag.AlignLeft)
        prog_layout.addWidget(self._log, 1)
        self._prog_box = QGroupBox("Progress")
        self._prog_box.setLayout(prog_layout)
        self._prog_box.setVisible(False)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)

        root = QVBoxLayout(self)
        root.addWidget(top_box)
        root.addWidget(self._config_widget, 1)
        root.addWidget(self._run_btn)
        root.addWidget(self._prog_box)
        root.addWidget(buttons)

        info = sequence_run_info(conn, sequence_id)
        if info is not None:
            skeleton_id = self._skeleton_combo.currentData()
            self._config_widget.load_default(
                trial_id=info["trial_id"], capture_id=info["shot_id"],
                skeleton_ids=[skeleton_id] if skeleton_id else [])

    def _on_skeleton_changed(self, index: int) -> None:
        skel_id = self._skeleton_combo.itemData(index)
        if skel_id:
            self._config_widget.set_skeleton_ids([skel_id])

    def _browse_out_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select output directory")
        if path:
            self._out_dir_edit.setText(path)

    def _show_binary_info(self) -> None:
        self._binary_info.setText(_binary_info_text(Path(self._binary_edit.text())))

    def _browse_binary(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select posetrak binary", "", "All files (*)")
        if path:
            self._binary_edit.setText(path)

    def _resolve_out_dir(self, skel_id: str) -> Path:
        explicit = self._out_dir_edit.text().strip()
        if explicit:
            return Path(explicit)
        db_dir = Path(self._session_path).parent
        seq_row = self._conn.execute(
            "SELECT sh.label, sh.capture_number"
            " FROM pose_observation_sequences pos"
            " JOIN captures sh ON sh.id = pos.shot_id"
            " WHERE pos.id = ?",
            (self._sequence_id,),
        ).fetchone()
        shot = (
            seq_row["label"] if seq_row and seq_row["label"]
            else f"capture{seq_row['capture_number']:03d}" if seq_row
            else "capture"
        )
        skel_name = dict(self._skeletons).get(skel_id, "skeleton").replace(" ", "_")
        return db_dir / "posetrak_results" / shot / skel_name / "tracking"

    def _start_tracking(self) -> None:
        skel_id = self._skeleton_combo.currentData()
        if not skel_id:
            QMessageBox.critical(self, "Cannot run tracker", "Choose a skeleton first.")
            return

        binary = Path(self._binary_edit.text())
        if not binary.exists():
            QMessageBox.critical(
                self,
                "Binary not found",
                f"Cannot find tracker binary:\n{binary}\n\n"
                "Build the optimised release first:\n"
                "  meson setup optbuild --buildtype=release\n"
                "  meson compile -C optbuild",
            )
            return

        problem = binary_problem(binary, Path(self._session_path), [self._sequence_id])
        if problem:
            QMessageBox.critical(self, "Cannot run tracker", problem)
            return
        _settings().setValue(_BINARY_KEY, str(binary))

        config_err = self._config_widget.validation_error()
        if config_err:
            QMessageBox.critical(self, "Cannot run tracker", config_err)
            return

        out_dir = self._resolve_out_dir(skel_id)
        out_dir.mkdir(parents=True, exist_ok=True)

        base = self._config_widget.loaded_config_id or BASELINE_CONFIG_ID
        config_id = edit_config(
            self._conn, base, is_named=False, **self._config_widget.collect_overrides()
        )
        self._config_widget.sync_stage_overrides(config_id)

        self._run_id = None
        self._phase.start(self._start_spin.value(), self._end_spin.value())
        self._log.clear()
        self._prog_box.setVisible(True)
        self._run_btn.setEnabled(False)

        thread = _TrackerThread(
            session_path=self._session_path,
            sequence_id=self._sequence_id,
            skeleton_id=skel_id,
            config_id=config_id,
            output_dir=out_dir,
            binary_path=binary,
            person_id=0,
            start_time=self._start_spin.value(),
            end_time=self._end_spin.value(),
            smooth=True,
        )
        thread.line_output.connect(self._on_output)
        thread.tracking_finished.connect(self._on_finished)
        sequence = sequence_run_info(self._conn, self._sequence_id)
        if sequence["sync_config_id"]:
            thread.wait_for_fine_timing(self._conn, self._fine_timing, [self._sequence_id], sequence["sync_config_id"],
                                        self._start_spin.value(), self._end_spin.value())
        self._runs_before = tracking_run_ids(self._conn, self._sequence_id)
        self._thread = thread
        thread.start()

    def done(self, result: int) -> None:
        """Closing during a run cancels it, after confirmation."""
        if self._thread is not None:
            answer = QMessageBox.question(
                self, "Tracker is running", "Closing this dialog cancels the tracker run. Cancel it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if self._thread is not None:  # it may have ended while the question was open
            thread, self._thread = self._thread, None
            thread.tracking_finished.disconnect()
            thread.cancel()
            thread.wait()
            fail_cancelled_runs(self._conn, self._sequence_id, self._runs_before)
        super().done(result)

    def _show_fine_timing(self, text: str, share: float) -> None:
        if self._thread is not None and not self._thread.cancelled:
            self._phase.fine_timing(text, share)

    def _on_output(self, line: str) -> None:
        if not self._phase.line(line):
            self._log.appendPlainText(line)

    def _on_finished(self, exit_code: int, run_id: str) -> None:
        self._run_id = run_id or None
        self._thread = None
        self._run_btn.setEnabled(True)

        if exit_code != 0:
            self._phase.stop(f"Tracker exited with code {exit_code}.", 0)
            detail = _describe_windows_exit_code(exit_code)
            if detail:
                QMessageBox.critical(self, "Tracker failed to start", detail)
            return

        self._phase.stop(f"Tracking complete. Run id: {self._run_id}" if self._run_id else "Tracking complete.", 100)


class DefaultConfigDialog(QDialog):
    """Edit the default tracker config for a capture or trial.

    Config-improvements design doc, phase 3, section C: loads the resolved
    effective default (this scope's own, else its capture's, else the
    checked-in baseline -- see manage_config.resolve_default_tracker_config())
    into a standalone TrackerConfigWidget, and on "Set as default" always
    produces a *new* tracker_configs row via edit_config() (copy-on-write,
    matching the design doc's "editing a default is always copy-on-write,
    never in-place mutation") and repoints *only* this scope's own
    default_tracker_config_id -- never the other level's. The embedded
    widget's own "Load…"/"Save as…" buttons still work as usual, for loading
    a totally different named template as the new default, or additionally
    saving the tweaked default under a name for reuse elsewhere; neither of
    those repoints this scope's default by itself -- only "Set as default"
    does that.

    Exactly one of *trial_id*/*capture_id* must be given.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        trial_id: str | None = None,
        capture_id: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if (trial_id is None) == (capture_id is None):
            raise ValueError("DefaultConfigDialog: supply exactly one of trial_id/capture_id")
        self._conn = conn
        self._trial_id = trial_id
        self._capture_id = capture_id

        self.setWindowTitle("Edit Default Tracker Configuration")
        self.setMinimumWidth(560)
        self.setMinimumHeight(420)
        self.resize(640, 600)

        resolved_id = resolve_default_tracker_config(
            conn, trial_id=trial_id, capture_id=capture_id
        )
        row = conn.execute(
            "SELECT * FROM tracker_configs WHERE id = ?", (resolved_id,)
        ).fetchone()

        self._config_widget = TrackerConfigWidget()
        self._config_widget.set_connection(conn)
        # A default isn't tied to any one person's skeleton choice (that's
        # picked per-run), so offer every skeleton's eligible stage groups
        # here rather than none -- without this, the Hierarchical solver tab
        # had nothing to discover and stages could never be set from this
        # dialog at all.
        all_skeleton_ids = [r["id"] for r in conn.execute("SELECT id FROM skeletons").fetchall()]
        self._config_widget.set_skeleton_ids(all_skeleton_ids)
        self._config_widget.load_config_row(
            resolved_id, row["name"] if row["is_named"] else None, row
        )

        set_default_btn = QPushButton("Set as default")
        set_default_btn.setToolTip(
            "Save the current tab values as a new configuration and make it this\n"
            "scope's default -- never mutates the configuration in place."
        )
        set_default_btn.clicked.connect(self._set_as_default)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        buttons.addButton(set_default_btn, QDialogButtonBox.ButtonRole.AcceptRole)

        layout = QVBoxLayout(self)
        layout.addWidget(self._config_widget, 1)
        layout.addWidget(buttons)

    def _set_as_default(self) -> None:
        from posetrak.db.manage_config import set_default_tracker_config

        error = self._config_widget.validation_error()
        if error:
            QMessageBox.warning(self, "Cannot set the default", error)
            return
        base = self._config_widget.loaded_config_id or BASELINE_CONFIG_ID
        new_id = edit_config(self._conn, base, is_named=False, **self._config_widget.collect_overrides())
        self._config_widget.sync_stage_overrides(new_id)
        set_default_tracker_config(
            self._conn, new_id, trial_id=self._trial_id, capture_id=self._capture_id
        )
        self.accept()


def build_default_config_row(
    conn: sqlite3.Connection,
    *,
    trial_id: str | None = None,
    capture_id: str | None = None,
    parent: QWidget | None = None,
) -> QWidget:
    """Build a "Default tracker settings: ‹name› [Edit] [Change…]" row for a
    TrialPanel or CapturePanel (config-improvements design doc, phase 3,
    section C). Exactly one of *trial_id*/*capture_id* should be given.

    "Edit" opens DefaultConfigDialog (tweak values, "Set as default" saves a
    new copy-on-write row and repoints this scope). "Change…" repoints to an
    existing *named* configuration directly, with no new row created --
    distinct from "Edit", which always creates one even if nothing was
    changed (matching the design doc's "editing a default is always
    copy-on-write" rule -- "Change…" is not an edit, so it isn't bound by
    that rule).
    """
    row_widget = QWidget(parent)
    row = QHBoxLayout(row_widget)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(QLabel("Default tracker settings:"))
    status_label = QLabel()
    row.addWidget(status_label, 1)
    edit_btn = QPushButton("Edit…")
    change_btn = QPushButton("Change…")
    row.addWidget(edit_btn)
    row.addWidget(change_btn)

    def _refresh_status() -> None:
        resolved_id = resolve_default_tracker_config(
            conn, trial_id=trial_id, capture_id=capture_id
        )
        cfg_row = conn.execute(
            "SELECT name, is_named FROM tracker_configs WHERE id = ?", (resolved_id,)
        ).fetchone()
        if cfg_row is None:
            status_label.setText("(unresolved)")
            return
        own = conn.execute(
            "SELECT default_tracker_config_id FROM "
            + ("trials" if trial_id is not None else "captures")
            + " WHERE id = ?",
            (trial_id if trial_id is not None else capture_id,),
        ).fetchone()
        source = "" if own and own["default_tracker_config_id"] else " (inherited)"
        name = cfg_row["name"] if cfg_row["is_named"] else "(unnamed snapshot)"
        status_label.setText(f"{name}{source}")

    def _on_edit() -> None:
        dlg = DefaultConfigDialog(
            conn, trial_id=trial_id, capture_id=capture_id, parent=row_widget
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            _refresh_status()

    def _on_change() -> None:
        rows = [r for r in list_configs(conn) if r["is_named"]]
        if not rows:
            QMessageBox.information(
                row_widget, "No saved configs", "No named tracker configurations are saved yet."
            )
            return
        rows.sort(key=lambda r: r["created_at"], reverse=True)
        labels = [f"{r['name']}  ({r['created_at'][:19]})" for r in rows]
        choice, ok = QInputDialog.getItem(
            row_widget, "Change default configuration", "Configuration:", labels, 0, False
        )
        if not ok:
            return
        chosen = rows[labels.index(choice)]
        set_default_tracker_config(
            conn, chosen["id"], trial_id=trial_id, capture_id=capture_id
        )
        _refresh_status()

    edit_btn.clicked.connect(_on_edit)
    change_btn.clicked.connect(_on_change)
    _refresh_status()
    return row_widget


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tab_page(content: QFormLayout | QVBoxLayout | QWidget) -> QScrollArea:
    """Wrap a layout or widget in a scrollable page for one QTabWidget tab."""
    if isinstance(content, QWidget):
        page = content
    else:
        page = QWidget()
        page.setLayout(content)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setWidget(page)
    return scroll


# Windows NTSTATUS codes with the Error severity bits set (top two bits) are
# always > 2**31 -- a normal program's own exit code never reaches that range,
# so seeing one here means Windows killed the process before main() ran
# (missing DLL, bad image, etc.), not that the tracker itself failed.
_STATUS_DLL_NOT_FOUND = 0xC0000135


def _describe_windows_exit_code(exit_code: int) -> str | None:
    """Return a human-readable explanation for a Windows process-launch
    failure exit code, or None if *exit_code* looks like an ordinary exit
    code the tracker itself returned (nothing further to explain here).
    """
    if exit_code < 0x8000_0000:
        return None
    if exit_code == _STATUS_DLL_NOT_FOUND:
        return (
            "The tracker binary could not load a required DLL "
            "(boost_serialization.dll and/or yaml-cpp.dll).\n\n"
            "See CONTRIBUTING.md's \"Windows (native, MSVC)\" section — "
            "these need to be copied next to posetrak-tracker.exe, not just "
            "added to PATH (re-running setup-windows.ps1 does this)."
        )
    return (
        f"Windows terminated the tracker process before it could run "
        f"(NTSTATUS 0x{exit_code:08X}), rather than the tracker exiting "
        f"with an error of its own. This usually means a missing or "
        f"mismatched runtime dependency -- see CONTRIBUTING.md's "
        f"\"Windows (native, MSVC)\" section."
    )
