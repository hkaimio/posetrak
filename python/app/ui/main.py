# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""posetrak-ui — Unified application entry point.

The registry is ``~/.posetrak/registry.db``; the ``POSETRAK_REGISTRY`` environment
variable names another one, as for the ``posetrak`` command.

``posetrak-setup`` starts the same application.
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import sqlite3
import sys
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


def main() -> int:
    from pathlib import Path

    from PySide6.QtWidgets import QApplication, QMessageBox

    from posetrak.db.db import DEFAULT_REGISTRY_PATH

    from app.ui.main_window import MainWindow, open_or_create_registry
    from app.ui.upgrade_notice import backup_text, show_upgrade_notice

    app = QApplication(sys.argv)
    app.setApplicationName("posetrak-ui")
    app.setOrganizationName("posetrak")

    backups: list[Path] = []
    try:
        registry_conn = open_or_create_registry(
            Path(os.environ.get("POSETRAK_REGISTRY") or DEFAULT_REGISTRY_PATH),
            on_backup=backups.append,
        )
    except (ValueError, sqlite3.Error) as exc:
        QMessageBox.critical(
            None, "Cannot open registry", f"{exc}\n\n{backup_text(backups)}".rstrip()
        )
        return 1
    window = MainWindow(registry_conn)

    window.show()
    show_upgrade_notice(window, backups)

    # CLI arg takes priority; otherwise reopen the last-used session.
    if len(sys.argv) > 1:
        window.open_session_file(Path(sys.argv[1]))
    else:
        window.auto_open_last_session()

    return app.exec()


def setup_main() -> int:
    """``posetrak-setup``: the application, refusing arguments it would not act on."""
    parser = argparse.ArgumentParser(
        prog="posetrak-setup", allow_abbrev=False,
        description="Start the posetrak application.",
    )
    parser.add_argument("session", nargs="?", help="session database to open")
    parser.parse_args()  # exits with a message on anything else
    return main()


if __name__ == "__main__":
    sys.exit(main())
