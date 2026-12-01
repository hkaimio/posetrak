# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""What the applications say after opening a database upgraded it."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PySide6.QtWidgets import QMessageBox, QWidget


def backup_text(backups: Sequence[Path]) -> str:
    """Where the copies made before an upgrade are; empty if nothing was upgraded."""
    if not backups:
        return ""
    return "A copy from before the upgrade is saved as:\n" + "\n".join(map(str, backups))


def show_upgrade_notice(parent: QWidget | None, backups: Sequence[Path]) -> None:
    """Tell the user about upgraded databases; nothing if *backups* is empty."""
    if backups:
        QMessageBox.information(
            parent,
            "Database upgraded",
            "The database was made by an older version of posetrak and has been "
            "upgraded. Older versions cannot open the upgraded file.\n\n"
            + backup_text(backups),
        )
