# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""main_window.py — Shell window for the unified posetrak-ui application."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSettings
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt, Signal

from posetrak.db.db import (
    DEFAULT_REGISTRY_PATH,
    MocapSession,
    check_registry_file,
    create_mocap_session,
    create_registry,
    create_session,
    open_registry,
    open_session,
    read_mocap_session,
    seed_bundled_defaults,
    update_mocap_session,
)
from app.fine_timing import FineTimingJob
from app.ui.about import show_about
from app.ui.session_tree import SessionTreeWidget
from app.ui.upgrade_notice import backup_text, show_upgrade_notice

_MAX_RECENT = 8
_SETTINGS_ORG = "posetrak"
_SETTINGS_APP = "posetrak-ui"
_REGISTRY_SETTING = "registry_path"  # the registry the user chose
_REGISTRY_ENV = "POSETRAK_REGISTRY"
TREE_MIN_WIDTH = 220  # narrowest the project tree can be dragged to
CONTENT_MIN_WIDTH = 320  # what the right-hand pages ask of the splitter, whatever their own minimum size hints


class SessionDetailsDialog(QDialog):
    """Location and notes of a session, with a summary of one that exists."""

    def __init__(self, parent=None, session: MocapSession | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Session details" if session else "New session")
        self.resize(480, 260)
        self.location_edit = QLineEdit(session.location if session else "")
        self.location_edit.setPlaceholderText("Studio, gym, outdoors… (optional)")
        self.notes_edit = QPlainTextEdit(session.notes if session else "")
        self.notes_edit.setPlaceholderText("Optional notes about this session")
        self.notes_edit.setTabChangesFocus(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form = QFormLayout(self)
        if session:
            self.recorded_label = QLabel(session.recorded_at)
            self.captures_label = QLabel(str(session.capture_count))
            form.addRow("Recorded:", self.recorded_label)
            form.addRow("Captures:", self.captures_label)
        form.addRow("Location:", self.location_edit)
        form.addRow("Notes:", self.notes_edit)
        form.addRow(self.buttons)

    @property
    def location(self) -> str:
        return self.location_edit.text().strip()

    @property
    def notes(self) -> str:
        return self.notes_edit.toPlainText().strip()


class MainWindow(QMainWindow):
    """Top-level application window.

    Owns the registry connection (always open) and the current session
    connection (None until the user opens or creates a session DB).
    Left pane: SessionTreeWidget. Right pane: QStackedWidget (filled by T3.4).
    """

    _whole_shown = Signal(str, str, bool)  # as WholeFallback shows it, from its thread

    def __init__(self, registry_conn: sqlite3.Connection, registry_source: str = "") -> None:
        """*registry_source* names what set the registry, "" for the user's own choice."""
        super().__init__()
        self.setWindowTitle("posetrak")
        self.resize(1200, 800)

        self._registry_conn: sqlite3.Connection = registry_conn
        self._registry_source = registry_source
        self._session_conn: Optional[sqlite3.Connection] = None
        self._session_path: Optional[Path] = None
        self._session_id: Optional[str] = None
        self._whole = None  # the WholeFallback of the open session
        self._fine_job = FineTimingJob()

        self._settings = QSettings(_SETTINGS_ORG, _SETTINGS_APP)
        self._recent: list[str] = self._load_recent()

        self._build_central()
        self._build_menu()
        self._build_toolbar()
        self._build_status_bar()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def reload_tree(self) -> None:
        self._tree.reload()

    @property
    def registry_conn(self) -> sqlite3.Connection:
        return self._registry_conn

    @property
    def session_conn(self) -> Optional[sqlite3.Connection]:
        return self._session_conn

    @property
    def session_path(self) -> Optional[Path]:
        return self._session_path

    def open_session_file(self, path: Path) -> bool:
        """Open *path* as the current session DB. Returns True on success."""
        if not path.exists():
            QMessageBox.warning(
                self,
                "File not found",
                f"Session database not found:\n{path}",
            )
            self._remove_recent(str(path))
            return False

        backups: list[Path] = []
        moves: list[str] = []
        try:
            conn = open_session(path, on_backup=backups.append, on_move=moves.append)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Cannot open session",
                f"Failed to open session database:\n{exc}\n\n{backup_text(backups)}".rstrip(),
            )
            return False

        self._set_session(conn, path)
        self._status_label.setText(" · ".join([self._status_label.text(), *moves]))
        show_upgrade_notice(self, backups)
        return True

    # ------------------------------------------------------------------
    # Private — layout
    # ------------------------------------------------------------------

    def _build_central(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self._tree = SessionTreeWidget()
        self._tree.fine_job = self._fine_job
        self._tree.capture_selected.connect(self._show_capture)
        self._tree.trial_selected.connect(self._show_trial)
        self._tree.segmentation_run_selected.connect(self._show_segmentation_run)
        self._tree.segmentation_run_open_requested.connect(self._open_segmentation_run)
        self._tree.detection_run_selected.connect(self._show_detection_run)
        self._tree.person_track_selected.connect(self._show_person_track)
        self._tree.object_track_selected.connect(self._show_object_track)
        self._tree.tracking_run_selected.connect(self._show_tracking_run)
        self._tree.calibrate_requested.connect(lambda seq: self._marker_job(seq, "calibrate"))
        self._tree.mask_from_pose_requested.connect(lambda seq: self._marker_job(seq, "mask"))
        self._tree.subject_calibration_requested.connect(self._calibrate_subject)
        self._tree.selection_changed.connect(self._save_tree_selection)
        self._tree.selection_lost.connect(self._close_content)
        self._tree_search = QLineEdit()
        self._tree_search.setPlaceholderText("Search by name or id…")
        self._tree_search.setClearButtonEnabled(True)
        self._tree_search.textChanged.connect(self._tree.set_filter)
        tree_pane = QWidget()
        tree_layout = QVBoxLayout(tree_pane)
        tree_layout.setContentsMargins(0, 0, 0, 0)
        tree_layout.addWidget(self._tree_search)
        tree_layout.addWidget(self._tree, 1)
        splitter.addWidget(tree_pane)

        self._content = QStackedWidget()
        placeholder = QWidget()
        empty = QVBoxLayout(placeholder)
        empty.addStretch()
        self._empty_label = QLabel("Open a session database to see its contents.")
        self._empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_label.setWordWrap(True)
        empty.addWidget(self._empty_label)
        self._empty_capture_btn = QPushButton("New capture…")
        self._empty_capture_btn.clicked.connect(self._launch_capture_wizard)
        self._empty_capture_btn.hide()
        empty.addWidget(self._empty_capture_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        empty.addStretch()
        self._content.addWidget(placeholder)
        splitter.addWidget(self._content)

        # The tree keeps its width when the window or the page on the right changes: the pages' minimum size
        # hints (the dot view asks for over a thousand pixels) must not squeeze it, so the right side is
        # given a small minimum of its own and a page too wide for it is clipped.
        tree_pane.setMinimumWidth(TREE_MIN_WIDTH)
        self._content.setMinimumWidth(CONTENT_MIN_WIDTH)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([260, 940])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self._splitter = splitter

        self.setCentralWidget(splitter)

    # ------------------------------------------------------------------
    # Private — menu
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        bar = self.menuBar()

        # ---- File menu ----
        file_menu = bar.addMenu("&File")

        new_act = QAction("&New session database…", self)
        new_act.setShortcut(QKeySequence.StandardKey.New)
        new_act.triggered.connect(self._on_new_session)
        file_menu.addAction(new_act)

        open_act = QAction("&Open session database…", self)
        open_act.setShortcut(QKeySequence.StandardKey.Open)
        open_act.triggered.connect(self._on_open_session)
        file_menu.addAction(open_act)

        save_act = QAction("&Save", self)
        save_act.setShortcut(QKeySequence.StandardKey.Save)
        save_act.triggered.connect(self._on_save)
        file_menu.addAction(save_act)

        self._open_folder_act = QAction("Open &capture folder…", self)
        self._open_folder_act.setToolTip("Bring a capture recorded on another computer into this session")
        self._open_folder_act.setEnabled(False)
        self._open_folder_act.triggered.connect(self._on_open_capture_folder)
        file_menu.addAction(self._open_folder_act)

        file_menu.addSeparator()

        self._recent_menu = QMenu("Open &recent", self)
        file_menu.addMenu(self._recent_menu)
        self._rebuild_recent_menu()

        file_menu.addSeparator()

        registry_act = QAction("Re&gistry…", self)
        registry_act.triggered.connect(self._on_registry)
        file_menu.addAction(registry_act)

        file_menu.addSeparator()

        quit_act = QAction("&Quit", self)
        quit_act.setShortcut(QKeySequence.StandardKey.Quit)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(quit_act)

        # ---- Cameras menu ----
        cameras_menu = bar.addMenu("&Cameras")
        manage_cam_act = QAction("Manage cameras…", self)
        manage_cam_act.triggered.connect(self._on_manage_cameras)
        cameras_menu.addAction(manage_cam_act)

        # ---- Session menu ----
        session_menu = bar.addMenu("&Session")

        self._new_capture_act = QAction("New &Capture…", self)
        self._new_capture_act.setEnabled(False)
        self._new_capture_act.triggered.connect(self._launch_capture_wizard)
        session_menu.addAction(self._new_capture_act)

        self._session_details_act = QAction("Session &details…", self)
        self._session_details_act.setEnabled(False)
        self._session_details_act.triggered.connect(self._on_session_details)
        session_menu.addAction(self._session_details_act)

        self._manage_skeletons_act = QAction("Manage &skeletons…", self)
        self._manage_skeletons_act.setEnabled(False)
        self._manage_skeletons_act.triggered.connect(self._on_manage_skeletons)
        session_menu.addAction(self._manage_skeletons_act)

        session_menu.addSeparator()

        reload_act = QAction("&Reload tree", self)
        reload_act.setShortcut("F5")
        reload_act.triggered.connect(self._tree.reload)
        session_menu.addAction(reload_act)

        # ---- Help menu ----
        help_menu = bar.addMenu("&Help")
        about_act = QAction("&About PoseTrak…", self)
        about_act.triggered.connect(lambda: show_about(self))
        help_menu.addAction(about_act)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        open_act = QAction("Open session…", self)
        open_act.triggered.connect(self._on_open_session)
        tb.addAction(open_act)

        self._reload_act = QAction("Reload", self)
        self._reload_act.setEnabled(False)
        self._reload_act.triggered.connect(self._tree.reload)
        tb.addAction(self._reload_act)

    def _build_status_bar(self) -> None:
        bar = QStatusBar(self)
        self.setStatusBar(bar)
        self._status_label = QLabel("No session open")
        bar.addWidget(self._status_label)
        self._whole_label, self._whole_stop = QLabel(), QPushButton("Stop")
        self._whole_stop.setToolTip("Stop reading this video; it is read when the session is opened again")
        self._whole_stop.clicked.connect(lambda: self._whole and self._whole.stop())
        for widget in (self._whole_label, self._whole_stop):
            widget.hide()
            bar.addPermanentWidget(widget)
        self._whole_shown.connect(self._show_whole)
        self._fine_label, self._fine_stop = QLabel(), QPushButton("Stop")
        self._fine_stop.clicked.connect(self._fine_job.stop)
        for widget in (self._fine_label, self._fine_stop):
            widget.hide()
            bar.addPermanentWidget(widget)
        self._fine_job.changed.connect(self._show_fine)
        self._fine_job.ended.connect(self._on_fine_ended)
        self._registry_label = QLabel()
        bar.addPermanentWidget(self._registry_label)
        self._show_registry()

    # ------------------------------------------------------------------
    # Private — registry
    # ------------------------------------------------------------------

    def _show_registry(self) -> None:
        if self._registry_conn is None:
            return
        set_by = f" (set by {self._registry_source})" if self._registry_source else ""
        self._registry_label.setText(f"Registry: {_registry_file(self._registry_conn)}{set_by}")

    def _on_registry(self) -> None:
        in_use = f"Registry in use:\n{_registry_file(self._registry_conn)}"
        if self._registry_source:
            QMessageBox.information(
                self, "Registry",
                f"{in_use}\n\nIt is set by {self._registry_source}, which takes priority "
                "over a choice made here. Start posetrak without it to choose another.")
            return
        backups: list[Path] = []
        conn = ask_registry(self, in_use, on_backup=backups.append)
        if conn is None:
            return
        from app.ui.content_panels import CapturePanel

        # A capture page holds the registry connection it was made with.
        panel = self._content.widget(1)
        capture_id = panel._capture_id if isinstance(panel, CapturePanel) else None
        if capture_id:
            self._remove_content()
        self._registry_conn.close()
        self._registry_conn = conn
        follow_registry(conn)
        self._show_registry()
        if capture_id:
            self._show_capture(capture_id)
        show_upgrade_notice(self, backups)

    # ------------------------------------------------------------------
    # Private — save
    # ------------------------------------------------------------------

    def _on_save(self) -> None:
        if self._content.count() > 1:
            current = self._content.widget(1)
            if hasattr(current, "save_changes"):
                current.save_changes()

    # ------------------------------------------------------------------
    # Private — session management
    # ------------------------------------------------------------------

    def _on_new_session(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "New session database",
            str(Path.home()),
            "SQLite databases (*.db);;All files (*)",
        )
        if not path:
            return
        p = Path(path)
        if p.exists():
            if QMessageBox.question(
                self,
                "File exists",
                f"{p.name} already exists. Overwrite?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                return
        details = SessionDetailsDialog(self)
        if details.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            p.unlink(missing_ok=True)
            conn = create_session(p)
            create_mocap_session(conn, location=details.location, notes=details.notes)
            seed_bundled_defaults(conn)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot create session", str(exc))
            return
        self._set_session(conn, p)

    def _on_session_details(self) -> None:
        if self._session_conn is None or self._session_id is None:
            return
        dlg = SessionDetailsDialog(
            self, read_mocap_session(self._session_conn, self._session_id))
        # A failed write brings the dialog back with what was typed.
        while dlg.exec() == QDialog.DialogCode.Accepted:
            try:
                update_mocap_session(self._session_conn, self._session_id,
                                     location=dlg.location, notes=dlg.notes)
                return
            except (sqlite3.Error, ValueError) as exc:
                QMessageBox.critical(self, "Cannot save session details", str(exc))

    def _on_open_session(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open session database",
            str(Path.home()),
            "SQLite databases (*.db);;All files (*)",
        )
        if path:
            self.open_session_file(Path(path))

    def _read_whole_videos(self, path: Path | None) -> None:
        """Read the whole videos that the timing of a session needs, in the background; None ends it."""
        from posetrak.analysis.whole_fallback import WholeFallback

        if self._whole is not None:
            self._whole.close()
        self._whole = WholeFallback(path, self._whole_shown.emit) if path else None
        if self._whole is not None:
            self._whole.start()

    def _show_whole(self, capture_id: str, line: str, read: bool) -> None:
        """Show which video is being read whole, and the finished timing on the page of its capture."""
        self._whole_label.setText(line)
        for widget in (self._whole_label, self._whole_stop):
            widget.setVisible(bool(line))
        page = self._content.widget(1)
        if read and getattr(page, "capture_id", None) == capture_id:
            page.take_new_timing()

    def _show_fine(self, text: str) -> None:
        """Show how far the fine timing is, or how it ended, whatever page is open."""
        self._fine_label.setText(text)
        self._fine_label.setVisible(bool(text))
        self._fine_stop.setVisible(self._fine_job.busy)
        self._fine_stop.setEnabled(text != "Stopping…")

    def _on_fine_ended(self, _whole: bool) -> None:
        page = self._content.widget(1)
        if hasattr(page, "show_timing"):  # a trial's page; the capture's follows the job itself
            page.show_timing()

    def _end_fine_timing(self) -> None:
        self._fine_job.shutdown()
        self._show_fine("")

    def _set_session(self, conn: sqlite3.Connection, path: Path) -> None:
        self._end_fine_timing()
        if self._session_conn is not None:
            self._close_content()
            self._session_conn.close()
        self._session_conn = conn
        self._session_path = path
        row = conn.execute(
            "SELECT id FROM mocap_sessions ORDER BY recorded_at LIMIT 1"
        ).fetchone()
        self._session_id = row["id"] if row else None
        self._status_label.setText(f"Session: {path}")
        self.setWindowTitle(f"posetrak — {path.name}")
        self._add_recent(str(path))
        self._tree.load(conn)
        self._reload_act.setEnabled(True)
        self._new_capture_act.setEnabled(True)
        self._open_folder_act.setEnabled(self._session_id is not None)
        self._manage_skeletons_act.setEnabled(True)
        self._session_details_act.setEnabled(self._session_id is not None)
        self._empty_label.setText(
            "Select a capture, trial or run in the list on the left, or add a new capture.")
        self._empty_capture_btn.show()
        # Restoring the selection shows its panel, so it comes after the empty pane.
        self._show_placeholder()
        self._restore_tree_selection(path)
        self._read_whole_videos(path)

    def auto_open_last_session(self) -> None:
        """Open the most-recently-used session DB on startup if one exists."""
        if self._recent:
            self.open_session_file(Path(self._recent[0]))

    def _save_tree_selection(self, _kind: str, item_id: str) -> None:
        if self._session_path is not None:
            self._settings.setValue(
                f"selection/{_path_key(self._session_path)}", item_id
            )

    def _restore_tree_selection(self, path: Path) -> None:
        item_id = self._settings.value(f"selection/{_path_key(path)}")
        if item_id:
            self._tree.restore_selection(item_id)

    def _show_placeholder(self) -> None:
        self._content.setCurrentIndex(0)

    def _on_manage_skeletons(self) -> None:
        if self._session_conn is None or self._session_id is None:
            return
        from app.setup.page_skeleton import SkeletonSetupDialog
        dlg = SkeletonSetupDialog(
            conn=self._session_conn,
            session_id=self._session_id,
            registry_conn=self._registry_conn,
            parent=self,
        )
        dlg.exec()

    def _on_manage_cameras(self) -> None:
        from app.setup.camera_registry import CameraRegistryWidget
        conn = self._registry_conn or self._session_conn
        if conn is None:
            return
        session_conn = self._session_conn if conn is not self._session_conn else None
        dlg = CameraRegistryWidget(conn, session_conn=session_conn, parent=self)
        dlg.exec()

    def _launch_capture_wizard(self) -> None:
        if self._session_conn is None or self._session_id is None:
            return
        from PySide6.QtWidgets import QWizard
        from app.setup.camera_registry import CameraRegistryWidget
        from app.setup.db_context import DBContext
        from app.setup.page_persons import PersonsPage
        from app.setup.page_shots import ShotsPage
        from app.setup.video_hash import video_hasher

        wizard = QWizard(self)
        wizard.setWindowTitle("New capture")
        wizard.resize(1000, 700)

        wizard.session_conn = self._session_conn
        wizard.session_id   = self._session_id
        wizard.db_context   = DBContext(
            self._session_conn, self._session_id, self._registry_conn
        )
        wizard.registry_conn = self._registry_conn
        wizard.new_shot_ids  = []

        wizard.setOption(QWizard.WizardOption.HaveCustomButton1, True)
        wizard.setButtonText(QWizard.WizardButton.CustomButton1, "Manage cameras…")
        wizard.setButtonText(QWizard.WizardButton.FinishButton, "Create capture")

        # Nothing of the capture is written before "Create capture".
        shots_page = ShotsPage(write_on_finish=True)

        def _open_camera_registry() -> None:
            conn = wizard.registry_conn or wizard.session_conn
            session_conn = wizard.session_conn if conn is not wizard.session_conn else None
            dlg = CameraRegistryWidget(conn, session_conn=session_conn, parent=wizard)
            dlg.cameras_changed.connect(shots_page.refresh_camera_combos)
            dlg.exec()

        wizard.customButtonClicked.connect(lambda _btn: _open_camera_registry())

        # Timing and camera positions are set from the capture page.
        wizard.addPage(shots_page)
        wizard.addPage(PersonsPage(videos=shots_page))
        wizard.currentIdChanged.connect(
            lambda _id: wizard.button(QWizard.WizardButton.CustomButton1).setVisible(
                wizard.currentPage() is shots_page))

        accepted = wizard.exec() == QWizard.DialogCode.Accepted
        # An open page transaction would hide what the file check writes.
        wizard.db_context.rollback_page()
        for capture_id in wizard.new_shot_ids:
            video_hasher().check(self._session_conn, capture_id)
        if accepted:
            self._tree.reload()
            for capture_id in wizard.new_shot_ids[:1]:
                self._tree.restore_selection(capture_id)  # opens its page

    def _show_capture(self, capture_id: str) -> None:
        from app.ui.content_panels import CapturePanel
        panel = CapturePanel(
            self._session_conn, capture_id, self._session_path,
            registry_conn=self._registry_conn, settings=self._settings, fine_job=self._fine_job,
        )
        panel.data_changed.connect(self.reload_tree)
        panel.navigate_segmentation.connect(self._show_segmentation_run)
        panel.navigate_trial.connect(self._tree.restore_selection)
        panel.videos_changed.connect(lambda find_timing: self._remake_capture(capture_id, find_timing))
        self._swap_content(panel)

    def _remake_capture(self, capture_id: str, find_timing: bool = False) -> None:
        """Show a capture whose videos changed, and open the window that finds their timing if that is wanted."""
        self._tree.reload()
        self._show_capture(capture_id)
        if find_timing:
            self._content.widget(1).find_timing()

    def _on_open_capture_folder(self) -> None:
        from app.ui.open_capture_folder import OpenCaptureFolderDialog

        name = QFileDialog.getExistingDirectory(self, "Capture folder, or a folder with several")
        if not name:
            return
        registry = Path(_registry_file(self._registry_conn)) if self._registry_conn is not None else None
        dialog = OpenCaptureFolderDialog(Path(name), self._session_path, self._session_id, registry, self)
        dialog.exec()
        if dialog.capture_ids:
            self._close_content()  # what it shows may be older than the import
            self._tree.reload()
            self._tree.setCurrentItem(None)
            self._tree.restore_selection(dialog.capture_ids[0])  # opens its page

    def _show_trial(self, trial_id: str) -> None:
        from app.ui.content_panels import TrialPanel
        panel = TrialPanel(self._session_conn, trial_id, session_path=self._session_path)
        panel.data_changed.connect(self.reload_tree)
        panel.navigate_detection.connect(self._show_detection_run)
        panel.navigate_tracking.connect(self._show_tracking_run)
        panel.navigate_segmentation.connect(self._show_segmentation_run)
        self._swap_content(panel)

    def _marker_job(self, sequence_id: str, which: str) -> None:
        """Open the calibrate or the mask-from-pose dialog for the subject of a person or object sequence."""
        from app.ui import marker_windows as jobs
        found = jobs.sequence_context(self._session_conn, sequence_id)
        if found is None:
            return
        capture_id, subject_id, trial_id = found
        opener = jobs.open_calibrate if which == "calibrate" else jobs.open_mask_from_pose
        dlg = opener(self._session_conn, capture_id, self, subject_id=subject_id, trial_id=trial_id)
        if dlg is not None:
            dlg.job_finished.connect(lambda _result: self.reload_tree())

    def _calibrate_subject(self, trial_id: str, sequence_id: str):
        """Open the Subject calibration window for a calibration trial or for the person of a sequence."""
        from app.ui.subject_calibration_window import SubjectCalibrationWindow
        person_id = None
        if sequence_id:
            row = self._session_conn.execute(
                "SELECT capture_person_id FROM sequence_persons WHERE sequence_id = ? "
                "AND capture_person_id IS NOT NULL ORDER BY person_id LIMIT 1", (sequence_id,)).fetchone()
            person_id = row and row[0]
        window = SubjectCalibrationWindow(
            self._session_conn, str(self._session_path), self._registry_conn, trial_id=trial_id or None,
            person_id=person_id, other_sessions=tuple(self._recent), parent=self)
        window.data_changed.connect(self.reload_tree)
        window.show()
        return window

    def _show_detection_run(self, run_id: str) -> None:
        from app.ui.content_panels import StandaloneRunPanel
        panel = StandaloneRunPanel(self._session_conn, run_id)
        panel.data_changed.connect(self.reload_tree)
        panel.navigate_object_track.connect(self._show_object_track)
        self._swap_content(panel)

    def _show_segmentation_run(self, seg_run_id: str) -> None:
        from app.ui.content_panels import SegmentationRunPanel
        panel = SegmentationRunPanel(self._session_conn, seg_run_id, self._session_path)
        panel.data_changed.connect(self.reload_tree)
        panel.open_requested.connect(self._open_segmentation_run)
        self._swap_content(panel)

    def _open_segmentation_run(self, seg_run_id: str) -> None:
        """Open CutieInitPanel continuing an existing segmentation (Issue 2:
        every prior panel open started a brand-new seg_quality_runs row
        instead of extending the one selected here)."""
        from app.pose.cutie_init_panel import CutieInitPanel
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        row = self._session_conn.execute(
            "SELECT shot_id, trial_id FROM seg_quality_runs WHERE id = ?", (seg_run_id,)
        ).fetchone()
        if row is None:
            return
        win = QWidget(self, _Qt.WindowType.Window)
        win.setWindowTitle("Cutie Segmentation Init")
        win.resize(1200, 750)
        layout = QVBoxLayout(win)
        layout.setContentsMargins(0, 0, 0, 0)
        panel = CutieInitPanel(
            self._session_conn, row["shot_id"], parent=win,
            trial_id=row["trial_id"], seg_init_run_id=seg_run_id,
        )
        layout.addWidget(panel)
        win.setAttribute(_Qt.WidgetAttribute.WA_DeleteOnClose)
        win.destroyed.connect(panel.shutdown)
        win.destroyed.connect(self.reload_tree)
        win.show()

    def _show_person_track(self, sequence_id: str) -> None:
        from app.ui.content_panels import PersonPanel
        panel = PersonPanel(self._session_conn, sequence_id, self._session_path)
        panel.data_changed.connect(self.reload_tree)
        self._swap_content(panel)

    def _show_object_track(self, sequence_id: str) -> None:
        from app.ui.content_panels import ObjectPanel
        panel = ObjectPanel(self._session_conn, sequence_id, self._session_path)
        self._swap_content(panel)

    def _show_tracking_run(self, run_id: str) -> None:
        from app.ui.content_panels import TrackingRunPanel
        panel = TrackingRunPanel(self._session_conn, run_id, self._session_path)
        panel.data_changed.connect(self.reload_tree)
        self._swap_content(panel)

    def _swap_content(self, widget) -> None:
        """Replace the content panel, removing the previous non-placeholder widget."""
        # Prompt if the outgoing panel has unsaved changes (e.g. TrialPanel dirty).
        if self._content.count() > 1:
            current = self._content.widget(1)
            if (hasattr(current, "has_unsaved_changes")
                    and current.has_unsaved_changes()):
                msg = QMessageBox(self)
                msg.setWindowTitle("Unsaved changes")
                msg.setText("You have unapplied assignments.")
                apply_btn = msg.addButton("Apply & Leave", QMessageBox.ButtonRole.AcceptRole)
                discard_btn = msg.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
                msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
                msg.exec()
                clicked = msg.clickedButton()
                if clicked is apply_btn:
                    if hasattr(current, "save_changes") and not current.save_changes():
                        return  # apply failed — stay on the panel
                elif clicked is discard_btn:
                    pass  # fall through to swap
                else:
                    return  # cancel

        self._remove_content()
        self._content.addWidget(widget)
        self._content.setCurrentIndex(1)

    def _close_content(self) -> None:
        """The shown item no longer exists: remove its panel without asking about unsaved changes."""
        self._remove_content()
        self._show_placeholder()

    def _remove_content(self) -> None:
        """Shut down and delete every content panel."""
        # Index 0 is always the permanent placeholder; everything else is transient.
        while self._content.count() > 1:
            old = self._content.widget(1)
            self._content.removeWidget(old)
            if hasattr(old, "shutdown"):
                old.shutdown()
            old.deleteLater()

    # ------------------------------------------------------------------
    # Private — recent files
    # ------------------------------------------------------------------

    def _load_recent(self) -> list[str]:
        val = self._settings.value("recent_sessions", [])
        if isinstance(val, str):
            val = [val]
        return list(val)

    def _save_recent(self) -> None:
        self._settings.setValue("recent_sessions", self._recent)

    def _add_recent(self, path: str) -> None:
        if path in self._recent:
            self._recent.remove(path)
        self._recent.insert(0, path)
        self._recent = self._recent[:_MAX_RECENT]
        self._save_recent()
        self._rebuild_recent_menu()

    def _remove_recent(self, path: str) -> None:
        if path in self._recent:
            self._recent.remove(path)
            self._save_recent()
            self._rebuild_recent_menu()

    def _rebuild_recent_menu(self) -> None:
        self._recent_menu.clear()
        if not self._recent:
            no_act = QAction("(none)", self)
            no_act.setEnabled(False)
            self._recent_menu.addAction(no_act)
            return
        for path_str in self._recent:
            p = Path(path_str)
            act = QAction(p.name, self)
            act.setToolTip(path_str)
            act.triggered.connect(
                lambda checked=False, ps=path_str: self.open_session_file(Path(ps))
            )
            self._recent_menu.addAction(act)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        self._read_whole_videos(None)
        self._end_fine_timing()
        # Panels own decoder threads, which must end before the widgets are destroyed.
        self._remove_content()
        self._tree.unload()
        if self._session_conn is not None:
            self._session_conn.close()
            self._session_conn = None
        if self._registry_conn is not None:
            self._registry_conn.close()
            self._registry_conn = None
        super().closeEvent(event)


def _path_key(path: Path) -> str:
    """Stable, slash-free QSettings key fragment for a filesystem path."""
    return hashlib.sha1(str(path).encode()).hexdigest()[:16]


def open_or_create_registry(
    path: Path, *, on_backup: Callable[[Path], None] | None = None
) -> sqlite3.Connection:
    """Open the registry at *path*, creating it (and parent dirs) if absent.

    *on_backup* gets the path of the copy made before an older registry is upgraded.
    """
    if path.exists():
        return _open_existing_registry(path, on_backup=on_backup)
    return create_registry(path)


def _open_existing_registry(
    path: Path, *, on_backup: Callable[[Path], None] | None = None
) -> sqlite3.Connection:
    check_registry_file(path)
    return open_registry(path, on_backup=on_backup)


def _create_new_registry(path: Path, *, on_backup=None) -> sqlite3.Connection:
    return create_registry(path)  # nothing older to copy


def _registry_file(conn: sqlite3.Connection) -> str:
    return conn.execute("PRAGMA database_list").fetchone()[2]


def follow_registry(conn: sqlite3.Connection) -> None:
    """Make processes started from here, and what is kept beside the registry, use it too."""
    os.environ[_REGISTRY_ENV] = _registry_file(conn)


def startup_registry(
    argument: str | None = None, *, on_backup: Callable[[Path], None] | None = None
) -> tuple[sqlite3.Connection, str] | None:
    """The registry to start with, and what set it ("" for the user's own choice).

    ``--registry`` (*argument*) comes first, then ``POSETRAK_REGISTRY``, then the
    registry the user chose earlier, then the default one if it exists. When there
    is none of these, or the chosen or default one cannot be opened, the user is
    asked; None means that nothing was chosen.
    *on_backup* gets the path of the copy made before an older registry is upgraded.
    """
    for source, named in (("--registry", argument),
                          (_REGISTRY_ENV, os.environ.get(_REGISTRY_ENV))):
        if named:
            path = Path(named).absolute()
            try:
                return open_or_create_registry(path, on_backup=on_backup), source
            except Exception as exc:
                raise ValueError(f"{path} (set by {source})\n{exc}") from exc
    message = "Choose the registry for posetrak to use."
    chosen = QSettings(_SETTINGS_ORG, _SETTINGS_APP).value(_REGISTRY_SETTING)
    # A chosen registry that is gone is asked about, not replaced by the default.
    if chosen or DEFAULT_REGISTRY_PATH.exists():
        path = Path(chosen or DEFAULT_REGISTRY_PATH)
        try:
            return _reporting_copies(_open_existing_registry, path, on_backup), ""
        except Exception as exc:
            which = "registry you chose" if chosen else "default registry"
            message = f"The {which} cannot be opened:\n{path}\n{exc}"
    conn = ask_registry(None, message, on_backup=on_backup)
    return None if conn is None else (conn, "")


def _reporting_copies(opener, path: Path, on_backup) -> sqlite3.Connection:
    """Open a registry, passing on the copies made only if that succeeds.

    The message of a failure names them, so that a copy is not announced as that of
    an upgraded database when the database could not be opened.
    """
    copies: list[Path] = []
    try:
        conn = opener(path, on_backup=copies.append)
    except Exception as exc:
        if not copies:
            raise
        raise ValueError(f"{exc}\n\n{backup_text(copies)}") from exc
    for copy in copies:
        if on_backup is not None:
            on_backup(copy)
    return conn


def ask_registry(
    parent: QWidget | None, message: str, *,
    on_backup: Callable[[Path], None] | None = None,
) -> sqlite3.Connection | None:
    """Let the user choose or create a registry; open it and remember the choice.

    Returns None, having written nothing, when the user cancels.
    """
    while True:
        box = QMessageBox(parent)
        box.setWindowTitle("Registry")
        box.setText(message)
        box.setInformativeText(
            "The registry holds the cameras, calibrations, skeletons and tracker settings "
            f"that sessions share.\nThe default one is {DEFAULT_REGISTRY_PATH}")
        default = box.addButton("Use default", QMessageBox.ButtonRole.ActionRole)
        existing = box.addButton("Open existing…", QMessageBox.ButtonRole.ActionRole)
        new = box.addButton("Create new…", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is default:
            name, opener = str(DEFAULT_REGISTRY_PATH), open_or_create_registry
        elif clicked is existing:
            name, _ = QFileDialog.getOpenFileName(
                parent, "Open registry database", str(Path.home()),
                "SQLite databases (*.db);;All files (*)")
            opener = _open_existing_registry
        elif clicked is new:
            # create_registry refuses an existing file, so nothing is overwritten.
            name, _ = QFileDialog.getSaveFileName(
                parent, "Create registry database", str(Path.home() / "registry.db"),
                "SQLite databases (*.db);;All files (*)",
                options=QFileDialog.Option.DontConfirmOverwrite)
            opener = _create_new_registry
        else:
            return None
        if not name:
            continue
        try:
            conn = _reporting_copies(opener, Path(name).absolute(), on_backup)
        except Exception as exc:
            QMessageBox.critical(parent, "Cannot use this registry", f"{name}\n{exc}")
            continue
        QSettings(_SETTINGS_ORG, _SETTINGS_APP).setValue(_REGISTRY_SETTING, _registry_file(conn))
        return conn
