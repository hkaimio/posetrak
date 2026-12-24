# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""posetrak-ui — Unified application entry point.

The registry is the one named by ``--registry``, else by the ``POSETRAK_REGISTRY``
environment variable, else the one chosen in the application (File > Registry),
else ``~/.posetrak/registry.db``. Without that file either, it is asked for.

``posetrak-setup`` starts the same application.
"""

from __future__ import annotations

import argparse
import faulthandler
import logging
import logging.handlers
import sys
import threading
from pathlib import Path

_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
_LOG_DIR.mkdir(exist_ok=True)
_LOG_PATH = _LOG_DIR / "posetrak-ui.log"

_formatter = logging.Formatter(
    "%(asctime)s %(name)s %(levelname)s: %(message)s", datefmt="%H:%M:%S",
)
_stream_handler = logging.StreamHandler(sys.stderr)
_stream_handler.setFormatter(_formatter)
# Rotate at 20MB so a long session doesn't grow the file unboundedly; a few
# backups is enough to grep back through recent runs without hunting for a
# per-run filename.
_file_handler = logging.handlers.RotatingFileHandler(
    _LOG_PATH, maxBytes=20_000_000, backupCount=5, encoding="utf-8",
)
_file_handler.setFormatter(_formatter)

logging.basicConfig(level=logging.WARNING, handlers=[_stream_handler, _file_handler])
for _name in (
    "app.setup", "app.setup.led_sync", "app.pose", "app.ui",
    "app.setup.db_context", "app.setup.page_sync",
    "posetrak.detection",  # hand_refinement's detect_hand_in_crop gate logging
):
    logging.getLogger(_name).setLevel(logging.DEBUG)

print(f"Logging to {_LOG_PATH}", file=sys.stderr)

_crash_file = None


def install_crash_diagnostics(log_dir: Path = _LOG_DIR) -> Path:
    """Leave a trace of a crash: native faults (and a hang, on request) dump every Python thread's stack to
    ``posetrak-ui-crash.log`` beside the UI log, and an exception no code caught, in a Qt slot or a thread,
    goes to the UI log with its traceback. Returns the crash file's path."""
    global _crash_file
    path = log_dir / "posetrak-ui-crash.log"
    if _crash_file is not None:
        _crash_file.close()
    _crash_file = open(path, "a", buffering=1, encoding="utf-8")
    faulthandler.enable(file=_crash_file, all_threads=True)
    log = logging.getLogger("app.ui.crash")

    def uncaught(kind, value, tb) -> None:
        log.error("uncaught exception", exc_info=(kind, value, tb))
        sys.__excepthook__(kind, value, tb)

    sys.excepthook = uncaught
    threading.excepthook = lambda a: log.error("uncaught exception in thread %s", a.thread and a.thread.name,
                                               exc_info=(a.exc_type, a.exc_value, a.exc_traceback))
    return path


def _parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog, allow_abbrev=False, description="Start the posetrak application.",
    )
    parser.add_argument("session", nargs="?", help="session database to open")
    parser.add_argument("--registry", metavar="PATH", help="registry database to use")
    return parser


def main() -> int:
    from PySide6.QtWidgets import QApplication, QMessageBox

    install_crash_diagnostics()
    from app.qt_garbage import collect_on_main_thread
    from app.ui.main_window import MainWindow, follow_registry, startup_registry
    from app.ui.upgrade_notice import backup_text, show_upgrade_notice

    app = QApplication(sys.argv)
    collect_on_main_thread(app)
    app.setApplicationName("posetrak-ui")
    app.setOrganizationName("posetrak")
    args, _ = _parser("posetrak-ui").parse_known_args()

    backups: list[Path] = []
    try:
        registry = startup_registry(args.registry, on_backup=backups.append)
    except ValueError as exc:
        QMessageBox.critical(
            None, "Cannot open the registry", f"{exc}\n\n{backup_text(backups)}".rstrip()
        )
        return 1
    if registry is None:
        return 0
    follow_registry(registry[0])
    window = MainWindow(*registry)

    window.show()
    show_upgrade_notice(window, backups)

    # CLI arg takes priority; otherwise reopen the last-used session.
    if args.session:
        window.open_session_file(Path(args.session))
    else:
        window.auto_open_last_session()

    return app.exec()


def setup_main() -> int:
    """``posetrak-setup``: the application, refusing arguments it would not act on."""
    _parser("posetrak-setup").parse_args()  # exits with a message on anything else
    return main()


if __name__ == "__main__":
    sys.exit(main())
