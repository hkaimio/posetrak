# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Effective sync selection for a trial."""

from datetime import datetime, timezone
from uuid import uuid4

from .sync_repository import SyncConfigRepository
from .wand_analysis import _transaction


def trial_effective_config(session, trial_id):
    row = session.execute(
        "SELECT h.sync_config_id FROM trial_sync_config_pointers p "
        "JOIN trial_sync_config_history h ON h.id=p.history_id AND h.trial_id=p.trial_id "
        "WHERE p.trial_id=?", (trial_id,)
    ).fetchone()
    return row[0] if row else None


def trial_config_history(session, trial_id):
    return session.execute(
        "SELECT id,trial_id,sync_config_id,set_at,reason FROM trial_sync_config_history "
        "WHERE trial_id=? ORDER BY set_at,id", (trial_id,)
    ).fetchall()


def set_trial_effective_config(session, trial_id, sync_config_id, reason=None):
    """Append a selection and move the pointer atomically."""
    with _transaction(session, "set_trial_effective_config"):
        trial = session.execute(
            "SELECT capture_id FROM trials WHERE id=?", (trial_id,)
        ).fetchone()
        if trial is None:
            raise ValueError("Unknown trial")
        capture = trial[0]
        selection = session.execute(
            "SELECT sync_config_id FROM capture_sync_selections WHERE capture_id=?",
            (capture,),
        ).fetchone()
        if selection is None:
            raise ValueError("Trial capture has no selected synchronization config")
        repository = SyncConfigRepository(session)
        candidate = sync_config_id
        seen = set()
        while candidate not in seen:
            owner = session.execute(
                "SELECT shot_id,format FROM sync_configs WHERE id=?", (candidate,)
            ).fetchone()
            if owner is None or owner[0] != capture:
                raise ValueError("Synchronization config must belong to the trial capture")
            if candidate == selection[0]:
                break
            seen.add(candidate)
            if owner[1] != "policy-time-map-v2":
                raise ValueError("Synchronization config must descend from the capture selection")
            provenance = repository.load_policy(candidate).clock().document.get("provenance", {})
            candidate = provenance.get("parent_sync_config_id")
            if not isinstance(candidate, str) or not candidate:
                raise ValueError("Synchronization config must descend from the capture selection")
        else:
            raise ValueError("Synchronization config lineage contains a cycle")

        entry = uuid4().hex
        session.execute(
            "INSERT INTO trial_sync_config_history(id,trial_id,sync_config_id,set_at,reason) "
            "VALUES (?,?,?,?,?)",
            (entry, trial_id, sync_config_id, datetime.now(timezone.utc).isoformat(), reason),
        )
        session.execute(
            "INSERT INTO trial_sync_config_pointers(trial_id,history_id) VALUES (?,?) "
            "ON CONFLICT(trial_id) DO UPDATE SET history_id=excluded.history_id",
            (trial_id, entry),
        )
        return entry
