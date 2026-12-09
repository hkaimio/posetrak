# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""sync_lookup.py — frame-to-time lookup for one sync configuration."""
from __future__ import annotations

import sqlite3


def load_sync_table(session: sqlite3.Connection, sync_config_id: str):
    """Build the ``SyncTable`` that maps a video's frame numbers to global time.

    Parameters
    ----------
    session:
        Open connection to a posetrak session database.
    sync_config_id:
        The sync configuration whose points to load.

    Returns
    -------
    posetrak.sync.legacy.SyncTable or posetrak.sync.table.PolicySyncTable
        ``frame_to_global_time(frame, shot_video_id)`` returns ``None`` for a
        video the configuration has no points for.
    """
    from .sync_repository import SyncConfigRepository, PolicyConfig
    config = SyncConfigRepository(session).load(sync_config_id)
    if isinstance(config, PolicyConfig):
        from posetrak.sync.table import PolicySyncTable
        return PolicySyncTable(config.clock())
    return config.table()
