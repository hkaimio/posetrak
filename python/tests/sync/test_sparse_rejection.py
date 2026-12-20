# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Edges of the sparse-rejection rule and the displayed state words."""

import numpy as np

from posetrak.sync.qualification_text import state_word
from posetrak.sync.wand_qualification import (
    SPARSE_REJECTION_MAX_PER_SECOND as PER_SECOND,
    SPARSE_REJECTION_MAX_SHARE as SHARE,
    rejection_load,
)


def test_no_rejections_load_nothing():
    assert rejection_load([], 1000, 30) == (0.0, 0)


def test_share_edge_is_inclusive():
    share, _ = rejection_load(np.arange(0, 2000, 100), 1000, 30)  # 20 of 1000
    assert share == SHARE
    assert rejection_load(np.arange(0, 2100, 100), 1000, 30)[0] > SHARE  # 21 of 1000


def test_window_counts_frames_within_one_window_only():
    fps = 30
    burst = np.arange(PER_SECOND)
    assert rejection_load(burst, 10000, fps)[1] == PER_SECOND
    assert rejection_load(np.arange(PER_SECOND + 1), 10000, fps)[1] == PER_SECOND + 1
    # The same count spread so that no window of fps frames holds more than 12.
    spread = np.concatenate([burst, burst + fps])
    assert rejection_load(spread, 10000, fps)[1] == PER_SECOND
    # A window holds frames n .. n + fps - 1: a frame fps later is outside it.
    assert rejection_load([0, fps - 1], 100, fps)[1] == 2
    assert rejection_load([0, fps], 100, fps)[1] == 1


def test_state_words():
    assert [state_word(s) for s in ("ready", "partial", "needs-attention")] == [
        "Ready", "Ready, see notes", "Needs a look"]
    assert state_word("other") == "other"
