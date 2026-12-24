# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Closed windows are destroyed on the main thread, also while another thread allocates."""

import gc
import threading

import pytest
from PySide6.QtCore import QObject
from PySide6.QtWidgets import QDialog

from app.qt_garbage import collect_on_main_thread
from tests.app.conftest import wait_until


@pytest.fixture()
def automatic_collection():
    before = gc.isenabled(), gc.get_threshold()
    gc.enable()
    yield
    gc.set_threshold(*before[1])
    (gc.enable if before[0] else gc.disable)()


def test_a_closed_window_is_destroyed_on_the_main_thread(qapp, automatic_collection):
    destroyed_on = []

    class Window(QDialog):
        def __init__(self):
            super().__init__()
            self.cycle = self

        def __del__(self):
            destroyed_on.append(threading.current_thread())

    def allocate():
        kept = [[] for _ in range(300_000)]
        assert kept

    parent = QObject()
    collect_on_main_thread(parent)
    Window().close()
    worker = threading.Thread(target=allocate)
    worker.start()
    worker.join()
    assert destroyed_on == []  # Python would have collected on the worker

    gc.set_threshold(10, 1, 1)
    wait_until(qapp, lambda: destroyed_on)
    assert destroyed_on == [threading.main_thread()] and not gc.isenabled()
