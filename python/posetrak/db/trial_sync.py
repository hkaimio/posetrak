# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Effective sync selection for a trial."""

from datetime import datetime, timezone
from math import ceil, floor, isfinite
from uuid import uuid4

from posetrak.sync.policy_frames import shared_range

from .db import generate_id
from .sync_repository import (
    POLICY, SyncConfigRepository, equivalent_config_ids, finest_timing, resolve_config_id, same_timing,
)
from .wand_analysis import _transaction, selected_wand_config_id


def capture_camera_labels(session, capture_id):
    """{capture_videos.id: camera label} of a capture, in label order."""
    rows = session.execute(
        "SELECT cv.id, COALESCE(ci.label, cv.id) AS label FROM capture_videos cv "
        "LEFT JOIN camera_instances ci ON ci.id = cv.camera_instance_id "
        "WHERE cv.shot_id = ? ORDER BY label", (capture_id,)
    ).fetchall()
    return {row[0]: row[1] for row in rows}


def cameras_with_extrinsics(session, capture_id):
    """Ids of the camera instances placed by the extrinsics calibration applied to a capture."""
    rows = session.execute(
        "SELECT e.camera_instance_id FROM captures c JOIN extrinsic_entries e "
        "ON e.extrinsic_calibration_id = c.extrinsic_calibration_id WHERE c.id = ?", (capture_id,))
    return {row[0] for row in rows}


def labels_with_extrinsics(session, capture_id):
    """(applied extrinsics calibration id or None, labels of the cameras it places) of a capture."""
    row = session.execute(
        "SELECT extrinsic_calibration_id FROM captures WHERE id = ?", (capture_id,)).fetchone()
    placed = cameras_with_extrinsics(session, capture_id)
    labels = session.execute("SELECT id, label FROM camera_instances")
    return row[0] if row else None, {label for camera_id, label in labels if camera_id in placed}


def sequence_run_info(session, sequence_id):
    """What a tracker run on a person sequence reads about it, as one row, or None if unknown.

    The capture (shot_id, capture_label, capture_number), the sequence's timing (sync_config_id,
    time_start_s, time_end_s), its detection run (detection_run_id, trial_id, created_at,
    detector_model, pose_model, status), the person's id (capture_person_id) and their
    default_skeleton_id.
    """
    return session.execute(
        "SELECT pos.shot_id, cap.label AS capture_label, cap.capture_number, pos.sync_config_id,"
        " pos.time_start_s, pos.time_end_s, pos.detection_run_id, dr.trial_id, dr.created_at,"
        " dr.detector_model, dr.pose_model, dr.status, sp.capture_person_id,"
        " cp.default_skeleton_id"
        " FROM pose_observation_sequences pos"
        " LEFT JOIN captures cap ON cap.id = pos.shot_id"
        " LEFT JOIN detection_runs dr ON dr.id = pos.detection_run_id"
        " LEFT JOIN sequence_persons sp ON sp.sequence_id = pos.id AND sp.person_id = 0"
        " LEFT JOIN capture_persons cp ON cp.id = sp.capture_person_id"
        " WHERE pos.id = ?", (sequence_id,)).fetchone()


def last_tracked_skeleton(session, capture_id, person_id, person_name):
    """The (skeleton_id, ran_at) of the newest tracking run of a person of a capture, or None.

    The person is the capture person *person_id*; runs that record no subject, and persons
    that have no id (None), are matched by *person_name*. Runs whose skeleton is no longer
    in the session are passed over, and so are calibration poses, which no tracker made.
    """
    return session.execute(
        "SELECT trp.skeleton_id, tr.ran_at FROM tracking_run_persons trp"
        " JOIN tracking_runs tr ON tr.id = trp.run_id"
        " JOIN pose_observation_sequences pos ON pos.id = tr.observation_sequence_id"
        " JOIN skeletons s ON s.id = trp.skeleton_id"
        " LEFT JOIN sequence_persons sp"
        "        ON sp.sequence_id = pos.id AND sp.person_id = trp.person_id"
        " WHERE pos.shot_id = :capture AND trp.capture_object_id IS NULL"
        "   AND IFNULL(tr.posetrak_version, '') NOT LIKE 'calibration pose%'"
        "   AND (trp.subject_id = :person"
        "        OR ((trp.subject_id IS NULL OR :person IS NULL) AND sp.person_name = :name))"
        " ORDER BY tr.ran_at DESC LIMIT 1",
        {"capture": capture_id, "person": person_id, "name": person_name}).fetchone()


def trial_config_choices(session, capture_id):
    """The configurations a new trial can use: the capture selection and its descendants, also those of
    versions with fewer cameras.

    Empty when the capture has no selection.
    """
    selected = selected_wand_config_id(session, capture_id)
    choices, accepted = [], set(equivalent_config_ids(session, selected))
    # Oldest first, so a parent is seen before the maps derived from it.
    for config in SyncConfigRepository(session).list_capture_configs(capture_id):
        if config.config_id == selected or (
                config.format == POLICY and config.parent_config_id in accepted):
            accepted.add(config.config_id)
            choices.append(config)
    return choices


def check_trial_range(timing, start_s, end_s):
    """Return (start, end) if a configuration can serve the range, else raise ValueError.

    *timing* maps video ids to the ``CameraTiming`` of that configuration. A
    range reaching outside its shared time range, or in which no frame has a time, is refused, never clipped.
    """
    if not (isfinite(start_s) and isfinite(end_s)) or start_s >= end_s:
        raise ValueError(
            "Trial start must be earlier than its end; set an end time later than the start time.")
    span = shared_range(timing)
    if span is None:
        raise ValueError(
            "This timing has no time for any frame; choose another one.")
    if start_s < span[0] or end_s > span[1]:
        # Limits are rounded inwards, so the numbers shown are accepted when typed.
        raise ValueError(
            f"Trial range {start_s:.3f} – {end_s:.3f} s is outside the timed part of the videos; "
            f"choose times between {ceil(span[0] * 1000) / 1000:.3f} and "
            f"{floor(span[1] * 1000) / 1000:.3f} s.")
    if not any(((t.times_s >= start_s) & (t.times_s < end_s)).any() for t in timing.values()):
        raise ValueError("No camera has timing in this range; choose another one.")
    return start_s, end_s


def create_pinned_trial(session, capture_id, name, start_s, end_s, sync_config_id, reason,
                        timing):
    """Insert a trial together with its effective sync config; return the trial id.

    *timing* is the per-camera timing of *sync_config_id*. A blank *reason* is
    stored as NULL. Nothing is stored if the range or configuration is refused.
    """
    reason = (reason or "").strip() or None
    check_trial_range(timing, start_s, end_s)
    trial_id = generate_id()
    with _transaction(session, "create_pinned_trial"):
        session.execute(
            "INSERT INTO trials (id, capture_id, name, time_start_s, time_end_s) "
            "VALUES (?, ?, ?, ?, ?)", (trial_id, capture_id, name, start_s, end_s))
        default = reason is None and same_timing(session, sync_config_id, selected_wand_config_id(session, capture_id))
        set_trial_effective_config(session, trial_id, sync_config_id, reason,
                                   selected_by="automatic" if default else "manual")
    session.commit()
    return trial_id


def trial_effective_config(session, trial_id):
    """The timing a trial is pinned to, or None.

    A pin that no person made follows the capture's selected timing to a version that only adds cameras: the
    clocks are the same, and the cameras that came late can be used too. A person's pin stays where it is.
    Either is the version of that timing with all fine stretches measured so far.
    """
    row = session.execute(
        "SELECT h.sync_config_id,h.selected_by,t.capture_id FROM trial_sync_config_pointers p "
        "JOIN trial_sync_config_history h ON h.id=p.history_id AND h.trial_id=p.trial_id "
        "JOIN trials t ON t.id=p.trial_id WHERE p.trial_id=?", (trial_id,)
    ).fetchone()
    if row is None:
        return None
    selected = selected_wand_config_id(session, row[2]) if row[1] == "automatic" else None
    if same_timing(session, row[0], selected):
        return finest_timing(session, _fullest(session, [row[0], selected]))
    return finest_timing(session, resolve_config_id(session, row[0]))


def _fullest(session, configs):
    """Of versions of one timing, the one that times the most videos, the first of equals."""
    return resolve_config_id(session, max(configs, key=lambda c: session.execute(
        "SELECT COUNT(DISTINCT shot_video_id) FROM sync_clock_models WHERE sync_config_id=?", (c,)).fetchone()[0]))


def trial_config_history(session, trial_id):
    return session.execute(
        "SELECT id,trial_id,sync_config_id,set_at,reason FROM trial_sync_config_history "
        "WHERE trial_id=? ORDER BY set_at,id", (trial_id,)
    ).fetchall()


def set_trial_effective_config(session, trial_id, sync_config_id, reason=None, selected_by="manual"):
    """Append a selection and move the pointer atomically; *selected_by* is as in :func:`_append_history`."""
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
            if same_timing(session, candidate, selection[0]):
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

        return _append_history(session, trial_id, sync_config_id, reason, selected_by)


def _append_history(session, trial_id, sync_config_id, reason, selected_by="automatic"):
    """Append a history row and move the trial's pointer to it; the caller has checked the timing.

    *selected_by* says who chose it: ``manual`` for a person, ``automatic`` for the program.
    """
    entry = uuid4().hex
    session.execute(
        "INSERT INTO trial_sync_config_history(id,trial_id,sync_config_id,set_at,reason,selected_by) "
        "VALUES (?,?,?,?,?,?)",
        (entry, trial_id, sync_config_id, datetime.now(timezone.utc).isoformat(), reason, selected_by),
    )
    session.execute(
        "INSERT INTO trial_sync_config_pointers(trial_id,history_id) VALUES (?,?) "
        "ON CONFLICT(trial_id) DO UPDATE SET history_id=excluded.history_id",
        (trial_id, entry),
    )
    return entry


class TimingChoiceRequired(ValueError):
    """The capture has several different timings and none is selected, so none is the default."""


def timing_name(session, config_id):
    """Readable name of a timing: its stored name, else how it was made, else the start of its id."""
    row = session.execute("SELECT name, created_by FROM sync_configs WHERE id=?", (config_id,)).fetchone()
    return (row[0] or row[1] or config_id[:8]) if row else config_id[:8]


def default_trial_timing(session, capture_id):
    """The timing a trial of the capture starts on: the capture's selected timing, else the only timing.

    None when the capture has no timing. Several different timings and no selection raise
    :class:`TimingChoiceRequired`; the caller asks, nothing is guessed.
    """
    selected = selected_wand_config_id(session, capture_id)
    if selected is not None:
        return selected
    configs = SyncConfigRepository(session).list_capture_configs(capture_id)
    if len(configs) > 1:
        raise TimingChoiceRequired(
            "Several timings exist and none is selected for this capture: "
            + ", ".join(c.name for c in configs) + ". Choose one.")
    return configs[0].config_id if configs else None


def trial_work_timings(session, trial_id):
    """{timing: [names of the trial's runs on it]}: the timings of the trial's detection runs, in the order the
    trial first used them. Versions that only add cameras to each other are one timing, named by the fullest
    of them."""
    out = {}
    for name, config in session.execute(
            "SELECT name, sync_config_id FROM detection_runs WHERE trial_id=? AND sync_config_id IS NOT NULL "
            "ORDER BY created_at, id", (trial_id,)):
        key = next((k for k in out if same_timing(session, k, config)), config)
        out.setdefault(key, []).append((config, name or "unnamed run"))
    return {_fullest(session, [c for c, _ in runs]): [name for _, name in runs] for runs in out.values()}


def trial_timing(session, trial_id):
    """The timing of a trial, None if the capture has none: its pin; else the timing its runs are on, if they
    agree; only a trial without runs takes the capture's default.

    Runs on several different timings and no pin raise :class:`TimingChoiceRequired`, naming the runs on each.
    """
    pinned = trial_effective_config(session, trial_id)
    if pinned is not None:
        return pinned
    work = trial_work_timings(session, trial_id)
    if len(work) == 1:
        return next(iter(work))
    if work:
        raise TimingChoiceRequired(
            "The runs of this trial are on different timings: "
            + "; ".join(f"{timing_name(session, c)} ({', '.join(runs)})" for c, runs in work.items())
            + ". Choose one.")
    row = session.execute("SELECT capture_id FROM trials WHERE id=?", (trial_id,)).fetchone()
    return default_trial_timing(session, row[0]) if row else None


def choose_trial_timing(session, trial_id, sync_config_id, reason="Chosen by the user"):
    """Pin the trial to a timing its own runs are on (or the capture's), whatever the capture's selection is."""
    _append_history(session, trial_id, resolve_config_id(session, sync_config_id), reason, "manual")
    session.commit()


def pin_trial_timing(session, trial_id, sync_config_id=None):
    """Pin the trial's timing at its first run; return the trial's timing (None if there is none to pin).

    A trial that is already pinned keeps its timing. Otherwise the pin is the timing of the trial's earlier
    runs (:func:`trial_timing`); a trial without runs is pinned to *sync_config_id*, the timing the run is made
    on, or the capture's default. An earlier run's timing is pinned even when it is not the capture's selection.
    Several timings among the earlier runs pin nothing (:class:`TimingChoiceRequired`).
    """
    current = trial_effective_config(session, trial_id)
    if current is not None:
        return current
    if trial_work_timings(session, trial_id):
        config_id = trial_timing(session, trial_id)
        _append_history(session, trial_id, config_id, "Pinned to the timing of the trial's earlier runs")
        return config_id
    row = session.execute("SELECT capture_id FROM trials WHERE id=?", (trial_id,)).fetchone()
    if row is None:
        return None
    config_id = sync_config_id or default_trial_timing(session, row[0])
    if config_id is None:
        return None
    try:
        set_trial_effective_config(session, trial_id, config_id, "Pinned at the trial's first run", "automatic")
    except ValueError:
        return None
    return resolve_config_id(session, config_id)


def pin_trials_to_their_work(session):
    """Pin every trial that has runs to the timing of its earliest run; return the number of pins written.

    A trial with no pin takes the timing of its runs (several different timings: the earliest run's, the
    migration cannot ask). A pin that is on another timing than the trial's earlier runs, made by a later
    run on the capture's selection, is replaced by a new history row on the earlier work's timing; the old
    row stays. Identical timings count as one, resolved to their representative.
    """
    n = 0
    for (trial_id,) in session.execute(
            "SELECT DISTINCT trial_id FROM detection_runs WHERE trial_id IS NOT NULL "
            "AND sync_config_id IS NOT NULL").fetchall():
        pin = trial_effective_config(session, trial_id)
        runs = session.execute(
            "SELECT sync_config_id, created_at FROM detection_runs WHERE trial_id=? AND sync_config_id IS NOT NULL "
            "ORDER BY created_at, id", (trial_id,)).fetchall()
        first = resolve_config_id(session, runs[0][0])
        if pin is None:
            _append_history(session, trial_id, first, "Pinned to the timing of the trial's earlier runs")
            n += 1
            continue
        # A pin made by a run's first-run rule is wrong if the trial had runs on another timing before the first
        # run on the pinned timing (the run that made the pin is that one).
        reason = session.execute(
            "SELECT h.reason FROM trial_sync_config_pointers p JOIN trial_sync_config_history h "
            "ON h.id=p.history_id AND h.trial_id=p.trial_id WHERE p.trial_id=?", (trial_id,)).fetchone()[0]
        first_on_pin = next((at for c, at in runs if resolve_config_id(session, c) == pin), None)
        earlier = {resolve_config_id(session, c) for c, at in runs if first_on_pin is not None and at < first_on_pin}
        if reason == "Pinned at the trial's first run" and earlier and pin not in earlier and len(earlier) == 1:
            _append_history(session, trial_id, first, "Repaired to the timing of the trial's earlier runs")
            n += 1
    return n
