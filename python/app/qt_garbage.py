# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Collect cyclic garbage on the main thread only.

Python runs its cyclic garbage collector on whichever thread happens to allocate. A closed window is often
part of a reference cycle, so a decoding or loading thread could destroy it while the main thread is inside
Qt, which ends the process with an access violation and no useful stack. Qt allows widgets to be destroyed on
the main thread only.
"""

import gc

from PySide6.QtCore import QCoreApplication, QTimer

_INTERVAL_MS = 250


def collect_if_due() -> None:
    """Collect what Python would have collected by now, on the calling thread, and keep its own collector off."""
    gc.disable()  # each time: a library may have turned it on again
    (new, young, middle), (per_young, per_middle, per_old) = gc.get_count(), gc.get_threshold()
    per_old = per_old or 10  # 0 in versions of Python that collect the old ones in steps
    # Much can be allocated between two calls, so the count of new objects can stand for several collections.
    if middle > per_old or new > per_young * per_middle * per_old:
        gc.collect(2)
    elif young > per_middle or new > per_young * per_middle:
        gc.collect(1)
    elif new > per_young:
        gc.collect(0)


def collect_on_main_thread(app: QCoreApplication) -> None:
    """Call from the main thread, once *app* exists: from then on no other thread collects.

    Args:
        app: The application; its event loop runs the collections.
    """
    gc.disable()
    timer = QTimer(app)
    timer.timeout.connect(collect_if_due)
    timer.start(_INTERVAL_MS)
