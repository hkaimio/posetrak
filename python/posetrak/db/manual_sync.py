# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Manual sync of one camera with a timed one, and cameras that are not to be timed.

A person finds pictures of a camera without timing that show the same moments as pictures of a camera that the
beacon or wand timed. ``manual_syncs`` keeps these moments and no clock. As fine timing does, :func:`renew` stores
a version of the capture's timing, which has every other camera's clock unchanged and one of source ``manual`` for
this camera. It is called for every new timing of the capture, and fine timing calls :func:`put` for the versions
it stores, so the clock always follows the newest timing of the other camera.

A camera that the beacon or wand times keeps that clock; its moments then have no effect. How accurate a manual
sync is cannot be known, so nothing here states it.
"""

from collections import namedtuple
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json

import numpy as np

from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.qualification_text import LEFT_OUT_WORD, MANUAL_REASON, MANUAL_WORD
from posetrak.sync.values import time_base_fraction

from .run_names import next_sync_config_name
from .sync_repository import POLICY, SyncConfigRepository, base_timing, finest_timing, resolve_config_id
from .time_maps import import_time_map_result

#: Moments this far apart (s) decide half of the clock's rate, the rest is the nominal one. Cameras run within some
#: 20 ppm of nominal, and a picture is off by up to half a frame, 4 ms: over 60 s that would be a wrong rate of
#: 70 ppm, over 10 min one of 7.
RATE_REACH_S = 200.0
#: Moments that disagree by more than this many frames, and this share of the time between them, are a mistake.
MISTAKE_FRAMES, MISTAKE_RATE = 4, 1e-4

_Row = namedtuple("_Row", "camera_id label left_out video_id reference_video_id reference moments")


@dataclass(frozen=True)
class ManualSync:
    """What a person said about a camera of a capture, and what has become of it."""

    camera_id: str
    camera: str  # its label
    state: str  # "used", "left_out", "beacon" (that timing is used instead) or "waiting" (see why)
    reference: str | None = None  # label of the camera it was matched with; None without a manual sync
    moments: tuple[tuple[int, int], ...] = ()  # (frame of the camera, frame of the other)
    spread_ms: float | None = None  # how far the moments disagree with each other; None for two, which cannot tell
    why: str = ""  # why a waiting one is not used

    @property
    def words(self):
        """The state as it is shown."""
        pairs = f"with {self.reference}, {len(self.moments)} moments"
        return {"used": f"manual sync {pairs}, accuracy not known"
                        + (f"; the moments disagree by up to {self.spread_ms:.0f} ms" if self.spread_ms is not None else ""),
                "left_out": LEFT_OUT_WORD,
                "beacon": "the beacon's timing is used" + (f", not the manual sync {pairs}" if self.moments else ""),
                "waiting": f"manual sync {pairs}, not used: {self.why}"}[self.state]


def _rows(session, capture_id):
    """The capture's ``manual_syncs``, but not one whose video was given to another camera since."""
    return [_Row(r[0], r[1], bool(r[2]), r[3], r[4], r[5], json.loads(r[6] or "[]")) for r in session.execute(
        "SELECT m.camera_instance_id,COALESCE(i.label,m.camera_instance_id),m.left_out,m.video_id,"
        "m.reference_video_id,ri.label,m.moments_json FROM manual_syncs m "
        "LEFT JOIN camera_instances i ON i.id=m.camera_instance_id LEFT JOIN capture_videos v ON v.id=m.video_id "
        "LEFT JOIN capture_videos r ON r.id=m.reference_video_id LEFT JOIN camera_instances ri "
        "ON ri.id=r.camera_instance_id WHERE m.capture_id=? AND (v.id IS NULL OR "
        "v.camera_instance_id=m.camera_instance_id) ORDER BY 2", (capture_id,))]


def left_out_cameras(session, capture_id):
    """``{camera_instances.id: label}`` of the cameras a person left out."""
    return {r.camera_id: r.label for r in _rows(session, capture_id) if r.left_out}


def _record(session, config_id):
    """The manual syncs in a version of a timing: video id -> what its clock was made from."""
    row = session.execute("SELECT json_extract(metadata_json,'$.provenance.manual_sync') FROM sync_map_policies "
                          "WHERE sync_config_id=?", (config_id,)).fetchone()
    return json.loads(row[0]) if row and row[0] else {}


def manual_videos(session, config_id):
    """The videos with a manual sync in a timing.

    Args:
        session: The session database.
        config_id: A version of a timing, which is taken as it is, or the timing itself, whose newest version counts.

    Returns:
        ``capture_videos.id`` -> ``(camera_instances.id, label)``.
    """
    if base_timing(session, config_id) == config_id:
        config_id = finest_timing(session, config_id)
    return {video: tuple(session.execute(
        "SELECT i.id,i.label FROM capture_videos v JOIN camera_instances i ON i.id=v.camera_instance_id WHERE v.id=?",
        (video,)).fetchone()) for video in _record(session, config_id)}


def manual_cameras(session, config_id):
    """The ids of the cameras with a manual sync in a timing, as in :func:`manual_videos`."""
    return frozenset(camera for camera, _ in manual_videos(session, config_id).values())


def _seconds(ledger, ordinals):
    frames = ledger["frames"]
    if not all(0 <= n < len(frames) for n in ordinals):
        raise ValueError(f"there is no frame {max(ordinals, key=abs)}; the video has frames 0 to {len(frames) - 1}")
    return np.array([float(frames[n]["pts"] * time_base_fraction(frames[n]["time_base"])) for n in ordinals])


def _times(video, ordinals, name="the other camera"):
    """The times of frames of a video in a time map that times it with the beacon or wand; *name* is for the error."""
    models = {m["id"]: m for m in video["models"]}
    times = []
    for n, at in zip(ordinals, _seconds(video["ledger"], ordinals)):
        model = next((models[i["model_id"]] for i in video["intervals"] if i["first_frame"] <= n < i["end_frame"]), None)
        if model is None:
            raise ValueError(f"{name} has no timing at its frame {n}")
        times.append(model["rate"] * at + model["offset_s"])
    return np.array(times)


def _clock(seconds, times):
    """``(rate, offset_s)`` of a camera's clock from the seconds of its file at moments of known times."""
    away, late = seconds - seconds.mean(), times - seconds
    slope = float((away * (late - late.mean())).sum() / ((away ** 2).sum() + RATE_REACH_S ** 2))
    return 1 + slope, float(times.mean() - (1 + slope) * seconds.mean())


def _ledger(session, video_id):
    """The frame list of a video, as a timing has it already or from the packets of its file."""
    from posetrak.db.video_hashes import verified_sha256

    path, sha256 = session.execute("SELECT file_path,sha256 FROM capture_videos WHERE id=?", (video_id,)).fetchone()
    sha256 = sha256 or verified_sha256(path)
    row = session.execute("SELECT payload_json FROM sync_frame_ledgers WHERE source_sha256=? ORDER BY rowid",
                          (sha256,)).fetchone()
    if row:
        return json.loads(row[0])
    from posetrak.analysis.native_source import ledger_of
    from posetrak.analysis.native_video import file_view
    from posetrak.analysis.quick_wand import list_frames
    from posetrak.sync.values import NATIVE_VIEWS

    return ledger_of(sha256, list_frames(path, video_id)[0], NATIVE_VIEWS[file_view(path).rotation]).to_dict()


def _entry(session, row, document):
    """The time map's entry of a video with a manual sync.

    Raises:
        ValueError, OSError: If a frame has no time, or the file has to be read and is not there.
    """
    reference = document["videos"][row.reference_video_id]
    entry = document["videos"].get(row.video_id)
    if entry is None:
        mode, = session.execute("SELECT camera_mode_id FROM capture_videos WHERE id=?", (row.video_id,)).fetchone()
        ledger = _ledger(session, row.video_id)
        entry = dict(camera_id=row.camera_id, source_sha256=ledger["source_sha256"], mode_id=mode, ledger=ledger)
    own, others = zip(*row.moments)
    seconds, times = _seconds(entry["ledger"], own), _times(reference, others, row.reference)
    frames = entry["ledger"]["frames"]
    segment = frames[own[0]]["pts_segment"]
    part = [f["ordinal"] for f in frames if f["pts_segment"] == segment]
    if not set(own) <= set(part):
        raise ValueError("the time stamps of the file start again between these frames")
    rate, offset_s = _clock(seconds, times)
    # The reference names the beacon's run, which makes the clocks of a time map comparable.
    model = dict(
        id="manual-sync", pts_segment=segment, source_kind="manual", rate=rate, offset_s=offset_s,
        reference=dict(deepcopy(reference["models"][0]["reference"]), calibration_status="unknown",
                       native_reference=None, contributors=[]),
        uncertainty=dict(covariance=None, systematic_status="unknown", physical_accuracy_bound_s=None,
                         reason="Matched by a person"))
    return dict(entry, outcome="manual", models=[model], intervals=[dict(
        first_frame=part[0], end_frame=part[-1] + 1, model_id=model["id"], support_kind="unqualified",
        evidence="manual", reason=MANUAL_REASON, anchor_pts_s=sorted(map(float, seconds)))])


def _usable(row, document):
    """Whether a time map has a place for a manual sync: no other clock of the camera, and one of the other's."""
    videos = document["videos"]
    return bool(row.moments) and not row.left_out and not videos.get(row.video_id, {}).get("models") and any(
        m["source_kind"] != "manual" for m in videos.get(row.reference_video_id, {}).get("models", ()))


def put(session, capture_id, document, problems=None):
    """Put the capture's manual syncs into a time map that has none; one that does not fit it is left out.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        document: The time map; it is changed.
        problems: Receives why a manual sync was left out, by video id.

    Returns:
        What was put in, as it is in the provenance: video id -> the other video and the moments.
    """
    used = {}
    for row in _rows(session, capture_id):
        if _usable(row, document):
            try:
                document["videos"][row.video_id] = _entry(session, row, document)
            except (ValueError, OSError) as error:  # listed() says that it is not used, and why
                if problems is not None:
                    problems[row.video_id] = (f"the video of {row.label} cannot be read" if isinstance(error, OSError)
                                              else str(error))
                continue
            used[row.video_id] = dict(reference_video_id=row.reference_video_id, moments=row.moments)
        elif problems is not None:
            problems[row.video_id] = f"{row.reference} has no timing"
    if used:
        document["provenance"] = dict(document["provenance"], manual_sync=used)
    return used


def _without(session, config_id):
    """``(newest version, its time map without manual syncs, what these were)`` of a timing."""
    version = finest_timing(session, config_id)
    document = SyncConfigRepository(session).load_policy(version).clock().document
    had = document["provenance"].pop("manual_sync", {})
    base = {r[0] for r in session.execute("SELECT shot_video_id FROM sync_map_videos WHERE sync_config_id=?",
                                          (resolve_config_id(session, base_timing(session, version)),))}
    for video in had:
        if video in base:  # analysed, but without a clock
            document["videos"][video].update(models=[], intervals=[])
        else:
            del document["videos"][video]
    return version, document, had


def renew(session, capture_id, config_id):
    """Give a timing the capture's manual syncs as they are now; the caller commits.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        config_id: The timing, or a version of it.

    Returns:
        The version to use: a new one if they changed. Versions stored before stay as they are.
    """
    version = finest_timing(session, config_id)
    if SyncConfigRepository(session)._header(version)[1] != POLICY or not (
            _record(session, version) or any(r.moments for r in _rows(session, capture_id))):
        return version
    version, document, had = _without(session, config_id)
    now = put(session, capture_id, document)
    if now == had:
        return version
    provenance, base = document["provenance"], resolve_config_id(session, base_timing(session, version))
    provenance.update(candidate_id="manual-" + fingerprint([provenance.get("candidate_id"), now]),
                      parent_sync_config_id=version)
    provenance.setdefault("fine_timing", dict(base_sync_config_id=base, blocks={}))
    key, _ = import_time_map_result(session, capture_id, document, verify_sources=False, reuse=False)
    name, = session.execute("SELECT name FROM sync_configs WHERE id=?", (base,)).fetchone()
    session.execute("UPDATE sync_configs SET name=? WHERE id=?",
                    (next_sync_config_name(session, capture_id, f"{name} manual"), key))
    return key


def _timing(session, capture_id):
    """The capture's timing by a beacon or wand, or None."""
    from .trial_sync import default_trial_timing

    config_id = default_trial_timing(session, capture_id)
    return config_id if config_id and SyncConfigRepository(session)._header(config_id)[1] == POLICY else None


def timed_videos(session, capture_id):
    """The ids of the videos that the beacon or wand timed in the capture's timing."""
    config_id = _timing(session, capture_id)
    return {r[0] for r in session.execute(
        "SELECT DISTINCT shot_video_id FROM sync_clock_models WHERE sync_config_id=?",
        (resolve_config_id(session, base_timing(session, config_id)),))} if config_id else set()


def _changed(session, capture_id):
    """Renew the timings in use: that of the capture, and those its trials are on."""
    from .trial_sync import trial_effective_config

    wanted = [_timing(session, capture_id)] + [trial_effective_config(session, t) for t, in session.execute(
        "SELECT id FROM trials WHERE capture_id=?", (capture_id,)).fetchall()]
    for base in dict.fromkeys(resolve_config_id(session, base_timing(session, c)) for c in wanted if c):
        renew(session, capture_id, base)


def _videos(session, capture_id, camera_id):
    """``(label, [capture_videos.id])`` of a camera.

    Raises:
        ValueError: If it has no video in the capture.
    """
    videos = [r[0] for r in session.execute(
        "SELECT id FROM capture_videos WHERE shot_id=? AND camera_instance_id=? ORDER BY file_path",
        (capture_id, camera_id))]
    label, = session.execute("SELECT label FROM camera_instances WHERE id=?", (camera_id,)).fetchone()
    if not videos:
        raise ValueError(f"{label} has no video in this capture")
    return label, videos


def _check(label, other, own, reference, moments):
    """Refuse moments that cannot be right.

    Args:
        label: The camera's label.
        other: The timed camera's.
        own: The time map's entry of the camera's video.
        reference: That of the other's.
        moments: The pairs of frames, sorted.

    Raises:
        ValueError: With what is wrong and what to do.
    """
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(moments, moments[1:])):
        raise ValueError("These moments are not in the same order in both videos; look at them again")
    mine, others = zip(*moments)
    seconds, times = _seconds(own["ledger"], mine), _times(reference, others)
    whole = _seconds(own["ledger"], range(len(own["ledger"]["frames"])))
    timed = [_times(reference, [i[end] + d])[0] for i in reference["intervals"]
             for end, d in (("first_frame", 0), ("end_frame", -1))]
    frame_s = float(np.median(np.diff(whole)))
    late, apart = times - seconds, float(times[-1] - times[0])
    pair = sorted((int(late.argmin()), int(late.argmax())))
    played = float((seconds[pair[1]] - seconds[pair[0]]) / (times[pair[1]] - times[pair[0]])) if np.ptp(late) else 1.0
    other_s = float(np.median(np.diff(_seconds(reference["ledger"], range(len(reference["ledger"]["frames"]))))))
    if np.ptp(late) > MISTAKE_FRAMES * max(frame_s, other_s) + MISTAKE_RATE * apart:
        factor = max(played, 1 / played)
        if round(factor) >= 2 and abs(factor / round(factor) - 1) < 0.03:
            raise ValueError(
                f"The video of {label} plays {round(factor)} times {'slower' if played > 1 else 'faster'} than it was "
                f"recorded, as {'slow motion' if played > 1 else 'a time lapse'} does. A manual sync of one camera "
                "cannot correct that; “Set manually…” for the whole capture can")
        raise ValueError(
            f"These moments cannot all be right: by them {label} recorded {1 / frame_s * played:.2f} frames in a "
            f"second, but its video has {1 / frame_s:.2f}. Look at them again")
    shift = late.mean()
    both = min(whole[-1] + shift, max(timed)) - max(whole[0] + shift, min(timed))
    if apart < both / 2:
        raise ValueError(
            f"The moments are {apart:.1f} s apart, too close together: {label} and {other} both recorded for "
            f"{both:.0f} s. Take one near the start and one near the end, at least {both / 2:.0f} s apart")


def _store(session, capture_id, camera_id, **values):
    values["updated_at"] = datetime.now(timezone.utc).isoformat()
    session.execute(
        f"INSERT INTO manual_syncs (capture_id,camera_instance_id,{','.join(values)}) "
        f"VALUES (?,?{',?' * len(values)}) ON CONFLICT (capture_id,camera_instance_id) DO UPDATE SET "
        + ",".join(f"{c}=excluded.{c}" for c in values), (capture_id, camera_id, *values.values()))
    session.execute("DELETE FROM manual_syncs WHERE left_out=0 AND moments_json IS NULL")
    _changed(session, capture_id)


def link(session, capture_id, camera_id, reference_id, moments):
    """Set the manual sync of a camera, in place of one it had; the caller commits.

    One moment is refused: nothing would show that it is wrong. The drift of a camera at its nominal rate is the
    smaller matter, 8 ms in 10 minutes at 14 ppm and 30 ms at 50 ppm.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        camera_id: ``camera_instances.id`` of the camera without timing.
        reference_id: That of the timed camera it was matched with.
        moments: ``(frame of the camera, frame of the other)`` of pictures that show the same moment.

    Raises:
        ValueError: If the beacon times the camera or does not time the other, or the moments cannot be right.
        OSError: If the camera's video has to be read and is not there.
    """
    (label, videos), (other, others) = (_videos(session, capture_id, c) for c in (camera_id, reference_id))
    config_id = _timing(session, capture_id)
    if config_id is None:
        raise ValueError("No camera of this capture is timed with a beacon or wand yet. To sync the whole capture "
                         "manually, use “Set manually…”")
    if len(videos) > 1 or len(others) > 1:
        raise ValueError("A manual sync needs cameras with one video each in the capture")
    if len(moments) < 2:
        raise ValueError("A manual sync needs two moments at least, one near the start and one near the end: with "
                         "one, nothing would show that it is wrong")
    _, document, _ = _without(session, config_id)
    row = _Row(camera_id, label, False, videos[0], others[0], other, sorted([int(a), int(b)] for a, b in moments))
    if document["videos"].get(row.video_id, {}).get("models"):
        raise ValueError(f"{label} is timed by the beacon or wand; a manual sync does not replace that")
    if not _usable(row, document):
        raise ValueError(f"{other} has no timing itself; choose a camera that the beacon or wand timed")
    entry = _entry(session, row, document)
    _check(label, other, entry, document["videos"][others[0]], row.moments)
    # With its hash the video is known by its stored frame list, also when the file is away.
    session.execute("UPDATE capture_videos SET sha256=? WHERE id=? AND sha256 IS NULL",
                    (entry["source_sha256"], videos[0]))
    _store(session, capture_id, camera_id, left_out=0, video_id=videos[0], reference_video_id=others[0],
           moments_json=json.dumps(row.moments))


def remove(session, capture_id, camera_id):
    """Take the manual sync of a camera away; the caller commits.

    Raises:
        ValueError: If it has none.
    """
    if not any(r.camera_id == camera_id and r.moments for r in _rows(session, capture_id)):
        raise ValueError("This camera has no manual sync")
    _store(session, capture_id, camera_id, video_id=None, reference_video_id=None, moments_json=None)


def leave_out(session, capture_id, camera_id, left_out=True):
    """Say that a camera is not to be timed, or take that back; the caller commits.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        camera_id: ``camera_instances.id``.
        left_out: False to take it back; a manual sync it had is used again.

    Raises:
        ValueError: If the camera has no video in the capture, or the beacon or wand times it.
    """
    label, videos = _videos(session, capture_id, camera_id)
    config_id = _timing(session, capture_id) if left_out else None
    if config_id and session.execute(
            f"SELECT 1 FROM sync_clock_models WHERE sync_config_id=? AND shot_video_id IN ({','.join('?' * len(videos))})",
            (resolve_config_id(session, base_timing(session, config_id)), *videos)).fetchone():
        raise ValueError(f"{label} is timed by the beacon or wand, so there is nothing to leave out")
    _store(session, capture_id, camera_id, left_out=int(left_out))


def dealt_with(session, capture_id):
    """The cameras without a beacon timing that a person has dealt with: camera id -> "manual sync" or "left out"."""
    words = dict(used=MANUAL_WORD, left_out=LEFT_OUT_WORD)
    return {c.camera_id: words[c.state] for c in listed(session, capture_id) if c.state in words}


def listed(session, capture_id):
    """What a person said about the capture's cameras, as ``ManualSync`` by label."""
    rows, document, had, problems = _rows(session, capture_id), dict(videos={}), {}, {}
    if not rows:
        return []
    try:
        config_id = _timing(session, capture_id)
    except ValueError:  # several timings, and none is selected
        config_id = None
    if config_id:
        _, document, had = _without(session, config_id)
    fits = put(session, capture_id, deepcopy(document), problems)
    found = []
    for row in rows:
        used = had.get(row.video_id) == dict(reference_video_id=row.reference_video_id, moments=row.moments)
        spread, why = None, ""
        timed = document["videos"].get(row.video_id, {}).get("models")
        state = "beacon" if timed else "left_out" if row.left_out else "used" if used else "waiting"
        if state == "waiting":
            why = ("the capture has no timing in use" if not config_id else problems.get(row.video_id)
                   or f"the timing was made while the video of {row.label} could not be read; give the moments again")
        elif state == "used" and len(row.moments) > 2 and row.video_id in fits:
            entry = _entry(session, row, document)
            model, (own, others) = entry["models"][0], zip(*row.moments)
            spread = 1000 * float(np.ptp(_times(document["videos"][row.reference_video_id], others)
                                         - model["rate"] * _seconds(entry["ledger"], own)))
        found.append(ManualSync(row.camera_id, row.label, state, row.reference if row.moments else None,
                                tuple(map(tuple, row.moments)), spread, why))
    return found
