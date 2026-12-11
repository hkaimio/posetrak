# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""An uncaught exception reaches the UI log and faulthandler writes beside it."""
import faulthandler
import logging
import sys
import threading

from app.ui import main as ui_main


def test_uncaught_exceptions_are_logged_and_faulthandler_writes_to_a_file(tmp_path, caplog):
    saved = sys.excepthook, threading.excepthook
    try:
        path = ui_main.install_crash_diagnostics(tmp_path)
        assert path.parent == tmp_path and faulthandler.is_enabled()
        with caplog.at_level(logging.ERROR, logger="app.ui.crash"):
            try:
                raise ValueError("boom")
            except ValueError:
                sys.excepthook(*sys.exc_info())
        assert any("uncaught exception" in r.message and r.exc_info[1].args == ("boom",) for r in caplog.records)
    finally:
        sys.excepthook, threading.excepthook = saved
        faulthandler.disable()
        ui_main._crash_file.close()
        ui_main._crash_file = None
