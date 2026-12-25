# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Fine timing of a time range of a capture: its cameras compared with a static beacon frame by frame.

A camera's timing (``camera_timings``), quick or whole, is one straight clock for the whole video. For a
range, the frames of the 2 s blocks it touches, and of one more on each side, are read again at the LED places
that timing found. Each block is stored once per camera timing (``fine_timing_blocks``), so a range that
overlaps an earlier one reads only what is missing, and a stopped run goes on where it was. The corrections
of all blocks (:mod:`posetrak.sync.fine_correction`) make a new version of the capture's timing; the version
before stays as it is, for the runs that were made on it.

Nothing here stops work: a camera that cannot be read finely in a range keeps its quick or whole timing there,
and its state says why.
"""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
import functools
import io
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import threading

import numpy as np

from posetrak.db.camera_timings import read_cameras
from posetrak.db.db import open_session
from posetrak.db.manual_sync import manual_videos, put
from posetrak.db.sync_repository import POLICY, SyncConfigRepository, base_timing, finest_timing, resolve_config_id
from posetrak.db.run_names import next_sync_config_name
from posetrak.db.time_maps import import_time_map_result
from posetrak.sync.fine_correction import BLOCK_S, correct, read_runs, step_words
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.qualification_text import MANUAL_WORD

SEEN_S = 1.0  # so much readable beacon in the range, also in pieces, is enough
THREADS_ALONGSIDE = 4  # dot detection beside it gets 8 % slower with these, 14 % with all of 24
REACH_BLOCKS = 5  # with less, the beacon is looked for this far before and after the range

FINE, OUTSIDE, HIDDEN, UNEVEN, CONTRADICTION, NOT_READ, NO_CLOCK, NO_VIDEO, FAILED, MANUAL = (
    "fine", "fine_from_outside", "hidden", "uneven", "contradiction", "not_read", "no_fine_clock", "no_video",
    "failed", "manual")
_WORDS = {
    FINE: "fine", OUTSIDE: "fine, from just outside the range", HIDDEN: "quick: beacon hidden",
    UNEVEN: "needs a look: uneven frame times", CONTRADICTION: "needs a look: the beacon's slow code and its fast "
    "LEDs do not agree, so the quick timing is used", NOT_READ: "quick", NO_CLOCK: "no fine clock to start from",
    NO_VIDEO: "no video in this range", FAILED: "quick: reading failed", MANUAL: MANUAL_WORD,
}


class NotRefinable(ValueError):
    """The capture's timing cannot be made fine in ranges, with the reason."""


@dataclass(frozen=True)
class CameraState:
    """How well a camera is timed in a range."""

    camera: str  # its label
    video_id: str
    state: str  # one of FINE ... MANUAL
    fine_s: float = 0.0  # how much of the range is timed finely
    seen_s: float = 0.0  # how much of it shows the beacon readably
    notes: tuple[str, ...] = ()  # lost frames, uncertain places, the error of a failed read
    whole: bool = False  # its timing outside the fine stretches comes from the whole video, not a few stretches

    @property
    def fine(self):
        """Whether the whole of its video in the range is timed finely."""
        return self.state in (FINE, OUTSIDE)

    @property
    def words(self):
        """The state as it is shown."""
        words = _WORDS[self.state].replace("quick", "whole video") if self.whole else _WORDS[self.state]
        return words + (f"; {'; '.join(self.notes)}" if self.notes else "")


@dataclass(frozen=True)
class RangeTiming:
    """The timing of a range of a capture."""

    sync_config_id: str  # the version to use for the range: with fine stretches if there are any
    base_sync_config_id: str  # the version without them
    start_s: float
    end_s: float
    cameras: tuple[CameraState, ...]
    frames_read: int = 0  # by this call

    def words_of(self, camera):
        """The state of one of its cameras as it is shown, with how much is fine when that is a part."""
        if camera.state == NOT_READ and camera.fine_s:
            return f"fine for {camera.fine_s:.1f} of {self.end_s - self.start_s:.1f} s"
        return camera.words

    @property
    def words(self):
        """"Timing: fine · 4 of 5 cameras, Left quick (beacon hidden)", as shown for a trial or a run."""
        length = self.end_s - self.start_s
        there = [c for c in self.cameras if c.state != NO_VIDEO]
        fine = [c for c in there if c.fine]
        partly = [c for c in there if c.state == NOT_READ and c.fine_s > 0]
        manual = "".join(f", {c.camera} {c.words}" for c in there if c.state == MANUAL)
        if not fine and not partly:
            measured = [c for c in there if c.state != MANUAL]
            return ("Timing: whole video" if measured and all(c.whole for c in measured) else "Timing: quick") + manual
        if partly:
            return f"Timing: fine for {min(c.fine_s for c in partly + fine):.0f} of {length:.0f} s{manual}"
        rest = [f"{c.camera} " + (f"{'whole video' if c.whole else 'quick'} (beacon hidden)" if c.state == HIDDEN else c.words) for c in there if not c.fine]
        return f"Timing: fine · {len(fine)} of {len(there)} cameras" + "".join(f", {r}" for r in rest)


@dataclass
class _Camera:
    """One camera of the timing that is made fine."""

    label: str
    video_id: str
    path: str
    timing_id: str
    bundle: str
    model: dict | None  # its fine clock in the time map; None without one
    shift_s: float  # time map time minus the beacon's
    ordinals: np.ndarray  # the frames of the clock's part of the file
    times_ms: np.ndarray  # their times by the clock, on the beacon's clock
    whole: bool = False  # whether the clock comes from the whole video

    @property
    def frame_ms(self):
        return float(np.median(np.diff(self.times_ms)))

    def frames(self, block):
        """The native ordinals of a block."""
        a, b = np.searchsorted(self.times_ms, [block * BLOCK_S * 1000, (block + 1) * BLOCK_S * 1000])
        return self.ordinals[a:b]

    def blocks(self, start_s, end_s, margin=0):
        """The blocks a range of the time map touches, with *margin* more on each side."""
        a, b = ((t - self.shift_s) / BLOCK_S for t in (start_s, end_s))
        return range(math.floor(a) - margin, math.ceil(b) + margin)


class _Blocks(Mapping):
    """The stored blocks of a video: block number -> its pieces against the clock of the camera's timing."""

    def __init__(self, session, camera, only=None):
        """*only* are the blocks to take; None takes all."""
        self._readings, self._pieces, self.shutter_ms = {}, {}, {}
        own = {}
        for key, block, pieces, readings, shutter in session.execute(
                "SELECT b.camera_timing_id,b.block,b.pieces_json,b.readings,b.shutter_ms FROM fine_timing_blocks b "
                "JOIN camera_timings t ON t.id=b.camera_timing_id WHERE t.video_id=? "
                "ORDER BY b.camera_timing_id=?, b.created_at", (camera.video_id, camera.timing_id)):
            if only is not None and block not in only:
                continue
            self._readings[block], self.shutter_ms[block] = readings, shutter
            own[block] = json.loads(pieces) if key == camera.timing_id else None
        self._camera = camera
        for block, pieces in own.items():
            if pieces is None:  # read with an earlier timing of the video: compared with this clock now
                from sync_device.wand_fine import block_pieces

                clock, _, values = self.readings([block])
                pieces = block_pieces(clock, values)
            self._pieces[block] = pieces

    def __getitem__(self, block):
        return self._pieces[block]

    def __iter__(self):
        return iter(self._pieces)

    def __len__(self):
        return len(self._pieces)

    def readings(self, blocks):
        """``(times_ms, ordinals, readings)`` of the frames of some blocks, one after the other."""
        parts = []
        for block in blocks:
            if block in self._readings:
                with np.load(io.BytesIO(self._readings[block]), allow_pickle=False) as arrays:
                    parts.append({k: arrays[k] for k in arrays.files})
        values = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        at = np.searchsorted(self._camera.ordinals, values["ordinals"])
        return self._camera.times_ms[at], values["ordinals"], values


def _cameras(session, base):
    """``(time map, [_Camera])`` of a timing.

    Raises:
        NotRefinable: If the cameras are not timed one by one with a static beacon.
    """
    row = session.execute("SELECT manifest_json FROM sync_wand_analyses WHERE sync_config_id=?", (base,)).fetchone()
    timings = json.loads(row[0]).get("camera_timings") if row else None
    if not timings or SyncConfigRepository(session)._header(base)[1] != POLICY:
        raise NotRefinable("The capture has no timing by a beacon that can be made fine; time it with: "
                           "posetrak sync analyze")
    bundle, = session.execute("SELECT bundle FROM camera_timings WHERE id=?", (timings[0],)).fetchone()
    if not json.loads((Path(bundle) / "request.json").read_text(encoding="utf-8"))["target"].get("static"):
        raise NotRefinable("Fine timing of a range needs a target that stays still; a moving wand is refined with "
                           "sync refine --parent")
    document = SyncConfigRepository(session).load_policy(base).clock().document
    cameras = []
    for key in timings:
        video_id, path, label, clocks, bundle, whole = session.execute(
            "SELECT t.video_id,v.file_path,c.label,t.clocks_json,t.bundle,t.mode='whole' FROM camera_timings t "
            "JOIN capture_videos v ON v.id=t.video_id JOIN camera_instances c ON c.id=v.camera_instance_id "
            "WHERE t.id=?", (key,)).fetchone()
        video = document["videos"][video_id]
        models = {m["pts_segment"]: m for m in video["models"]}
        clocks = [c for c in json.loads(clocks) if c["rate"] is not None and c["pts_segment"] in models]
        frames = video["ledger"]["frames"]
        # ponytail: one clock per video; a file whose time stamps start again is fine only in its longest part
        clock = max(clocks, key=lambda c: sum(f["pts_segment"] == c["pts_segment"] for f in frames), default=None)
        camera = _Camera(label, video_id, path, key, bundle, None, 0.0, np.empty(0, int), np.empty(0),
                         bool(whole))
        if clock:
            part = [f for f in frames if f["pts_segment"] == clock["pts_segment"]]
            base_s = {b: float(Fraction(b)) for b in {f["time_base"] for f in part}}
            camera.model = models[clock["pts_segment"]]
            camera.shift_s = camera.model["offset_s"] - clock["offset_s"]
            camera.ordinals = np.array([f["ordinal"] for f in part])
            camera.times_ms = 1000 * (np.array([f["pts"] * base_s[f["time_base"]] for f in part]) * clock["rate"]
                                      + clock["offset_s"])
        cameras.append(camera)
    return document, cameras


def _correction(blocks, camera):
    """The camera's ``Correction``; one that no clock can follow counts as a contradiction."""
    try:
        return correct(camera.times_ms, blocks, blocks.readings)
    except ValueError:
        failed = correct(camera.times_ms, {}, blocks.readings)
        failed.contradicting.update(blocks)
        return failed


def _inner_parts(camera, blocks, correction):
    """The stretches read of a camera without the blocks that only support them.

    Yields:
        ``(start_ms, end_ms, timed)`` on the beacon's clock; *timed* is whether the beacon could be read in it.
    """
    block_ms = BLOCK_S * 1000
    for run in read_runs(camera.times_ms, blocks):
        yield ((run[0] + 1) * block_ms, run[-1] * block_ms,
               any(run[0] * block_ms <= t < (run[-1] + 1) * block_ms for t in correction.levels))


def _state(camera, blocks, correction, start_s, end_s, error=None):
    """The ``CameraState`` of a camera in a range of the time map."""
    make = functools.partial(CameraState, camera.label, camera.video_id, whole=camera.whole)
    if camera.model is None:
        return make(NO_CLOCK)
    t0, t1 = (min(max((t - camera.shift_s) * 1000, camera.times_ms[0]), camera.times_ms[-1]) for t in (start_s, end_s))
    if t1 <= t0:
        return make(NO_VIDEO)
    length, block_ms = t1 - t0, BLOCK_S * 1000
    covered = fine = 0.0
    for a, b, timed in _inner_parts(camera, blocks, correction):
        overlap = max(0.0, min(t1, b) - max(t0, a))
        covered += overlap
        fine += overlap * timed
    inside = [n for n in blocks if n * block_ms < t1 and (n + 1) * block_ms > t0]
    seen = 0.0
    if inside:
        times, _, values = blocks.readings(sorted(inside))
        seen = float(np.isfinite(values["phase_ms"][(times >= t0) & (times <= t1)]).sum()) * camera.frame_ms / 1000
    notes = []
    for jump in correction.jumps:
        if t0 <= jump["time_ms"] <= t1:
            what = step_words(jump["step_ms"], camera.frame_ms)
            if jump["uncertain"]:
                a, b = (camera.times_ms[np.searchsorted(camera.ordinals, f)] / 1000 + camera.shift_s
                        for f in jump["uncertain"])
                notes.append(f"{what} somewhere between {a:.1f} and {b:.1f} s")
            else:
                notes.append(f"{what} at {jump['time_ms'] / 1000 + camera.shift_s:.1f} s")
    make = functools.partial(make, seen_s=seen)
    if covered < length - 1:
        return make(FAILED if error else NOT_READ, fine_s=fine / 1000, notes=(error,) if error else tuple(notes))
    if correction.contradicting & set(inside):
        return make(CONTRADICTION, notes=tuple(notes))
    if uneven := [correction.uneven[n] for n in inside if n in correction.uneven]:
        return make(UNEVEN, notes=(f"±{max(uneven):.1f} ms", *notes))
    reach = REACH_BLOCKS * block_ms
    near = any(t0 - reach <= t <= t1 + reach for t in correction.levels)
    state = HIDDEN if not near else FINE if seen >= min(SEEN_S, length / 2000) else OUTSIDE
    return make(state, fine_s=fine / 1000 if near else 0.0, notes=tuple(notes))


def _with_manual(session, version, states):
    """The states of a timing's cameras with those that have a manual sync in a version of it, which cannot be fine."""
    manual = manual_videos(session, version)
    return tuple(s for s in states if s.video_id not in manual) + tuple(
        CameraState(label, video, MANUAL) for video, (_, label) in manual.items())


def _corrected(video, camera, correction):
    """Put the corrections of a camera into its entry of a time map.

    A clock model is straight, so each stretch with a correction gets a model of its own, and the intervals
    of the frames are split where the model changes. What the map says about the evidence stays.
    """
    model, spans = camera.model, []
    for i, (first, end, slope, constant) in enumerate(correction.spans):
        spans.append((int(camera.ordinals[first]), int(camera.ordinals[end - 1]) + 1, dict(
            model, id=f"{model['id']}-fine-{i}", rate=model["rate"] * (1 + slope),
            offset_s=(model["offset_s"] - camera.shift_s) * (1 + slope) + constant / 1000 + camera.shift_s)))
    intervals = []
    for interval in video["intervals"]:
        at = interval["first_frame"]
        for first, end, fine in spans if interval["model_id"] == model["id"] else ():
            first, end = max(first, at), min(end, interval["end_frame"])
            if first >= end:
                continue
            if first > at:
                intervals.append(dict(interval, first_frame=at, end_frame=first))
            intervals.append(dict(interval, first_frame=first, end_frame=end, model_id=fine["id"]))
            at = end
        if at < interval["end_frame"]:
            intervals.append(dict(interval, first_frame=at))
    video.update(intervals=intervals, models=[*video["models"], *(fine for _, _, fine in spans)])


def _store_version(session, capture_id, base, document, corrected):
    """Store the time map with the corrections of all cameras, unless there is one with the same blocks.

    Args:
        session: The session; the caller commits.
        capture_id: ``captures.id``.
        base: The timing without fine stretches.
        document: Its time map; it is changed.
        corrected: ``[(camera, blocks, correction)]``.

    Returns:
        The id of the version; when nothing is corrected, that of the newest one there is, or *base*.
    """
    if not any(c.spans for _, _, c in corrected):
        return finest_timing(session, base)
    used = {camera.timing_id: fingerprint({str(n): blocks[n] for n in sorted(blocks)})
            for camera, blocks, _ in corrected if len(blocks)}
    previous = finest_timing(session, base)
    for camera, _, correction in corrected:
        if correction.spans:
            _corrected(document["videos"][camera.video_id], camera, correction)
    manual = put(session, capture_id, document)
    document["provenance"] = dict(
        document["provenance"], candidate_id="fine-" + fingerprint([base, used, *([manual] if manual else [])]), parent_sync_config_id=previous,
        fine_timing=dict(
            base_sync_config_id=base,
            blocks={camera.timing_id: sorted(blocks) for camera, blocks, _ in corrected if len(blocks)},
            uncertain_frames={camera.video_id: [j["uncertain"] for j in c.jumps if j["uncertain"]]
                              for camera, _, c in corrected if any(j["uncertain"] for j in c.jumps)}))
    key, reused = import_time_map_result(session, capture_id, document, verify_sources=False)
    if not reused:
        kind = f"{session.execute('SELECT name FROM sync_configs WHERE id=?', (base,)).fetchone()[0]} fine"
        session.execute("UPDATE sync_configs SET name=? WHERE id=?",
                        (next_sync_config_name(session, capture_id, kind), key))
    return key


def _read_worker(task, event, messages):
    """Read the blocks of one camera, in a process of its own; each is sent as soon as it is read."""
    from sync_device.wand_decoder import WandTarget
    from sync_device.wand_fine import block_pieces, frame_readings, held_spans, read_blocks
    from sync_device.wand_models import DecodeOptions

    from .decoder_configuration import DecoderConfiguration, opencv_thread_budget
    from .quick_wand import QuickFrames, video_spec
    from .wand_capture import authenticate

    parent = mp.parent_process()
    cancelled = lambda: event.is_set() or (parent is not None and not parent.is_alive())
    try:
        config = DecoderConfiguration(**task["configuration"])
        timing = next(c for c in read_cameras(task["bundle"]) if c.id == task["timing_id"])
        video = dict(timing.request["videos"][0], source_sha256=timing.source["sha256"])
        spec = video_spec(video)
        [domain] = [d for d in timing.video["domains"] if d["pts_segment"] == task["pts_segment"]]
        clock = domain["clock"]
        with np.load(timing.folder / "traces.npz", allow_pickle=False) as arrays:
            spans = held_spans(timing.video, {k: arrays[k] for k in (
                "ordinals", "points", "front_cosines", "bank_ids")})
        before = authenticate(task["path"], video["source_sha256"], cancelled)
        frames = QuickFrames(task["path"], spec.video_id, spec.source_sha256, decoder_config=config, cancelled=cancelled)
        with opencv_thread_budget(config):
            read = read_blocks(spec, WandTarget.from_dict(timing.request["target"]), frames.references(), frames,
                               spans, [ordinals for _, ordinals in task["blocks"]],
                               DecodeOptions(**timing.request["options"]), cancelled)
            for (block, ordinals), rows in zip(task["blocks"], read):
                readings, shutter = frame_readings(rows, domain, spec)
                pieces = block_pieces((rows["times"] * clock["rate"] + clock["offset_s"]) * 1000, readings)
                if authenticate(task["path"], video["source_sha256"], cancelled) != before:
                    raise ValueError("The video was replaced while it was read")
                buffer = io.BytesIO()
                np.savez_compressed(buffer, **{k: v if k == "ordinals" else v.astype(np.float32)
                                               for k, v in readings.items()})
                messages.put(("progress", task["index"], dict(block=block, first_frame=ordinals[0], shutter_ms=shutter,
                    end_frame=ordinals[-1] + 1, pieces=pieces, readings=buffer.getvalue())))
        messages.put(("done", task["index"], {}))
    except InterruptedError:
        messages.put(("done", task["index"], {}))
    except Exception as error:  # the other cameras go on
        messages.put(("progress", task["index"], dict(error=str(error) or type(error).__name__)))
        messages.put(("done", task["index"], {}))


def _read(session, wanted, workers, threads, cancelled, progress):
    """Read blocks and store each as soon as it is there.

    Args:
        session: The session; each block is committed, unless the caller has a transaction open.
        wanted: ``[(camera, {block: its frames})]``.
        workers: How many cameras are read at once.
        threads: The most threads they use together.
        cancelled: Whether to stop.
        progress: Receives ``dict(stage="fine", camera, video_id, blocks_done, blocks)`` events.

    Returns:
        Video id -> error of the cameras that could not be read.

    Raises:
        InterruptedError: If cancelled; the blocks read until then are kept.
    """
    from .decoder_configuration import DecoderConfiguration
    from .reusable_wand import decoder_identity
    from .wand_capture import _run_workers

    if not wanted:
        return {}
    decoder, commits, errors = json.dumps(decoder_identity()), not session.in_transaction, {}
    workers = min(workers, len(wanted))
    threads = max(1, min(threads, os.cpu_count() or 1) // workers)
    tasks = [dict(index=i, path=camera.path, bundle=camera.bundle, timing_id=camera.timing_id,
                  pts_segment=camera.model["pts_segment"],
                  blocks=[(n, [int(f) for f in frames]) for n, frames in sorted(blocks.items())],
                  configuration=asdict(DecoderConfiguration("FRAME", min(6, max(1, threads - 1)), 1, threads)))
             for i, (camera, blocks) in enumerate(wanted)]
    done = [0] * len(tasks)

    def store(value):
        i = value["worker"]
        camera = wanted[i][0]
        if "error" in value:
            errors[camera.video_id] = value["error"]
            return
        longest = max(value["pieces"], key=lambda p: p["readings"], default={})
        row = dict(camera_timing_id=camera.timing_id, **{k: value[k] for k in (
            "block", "first_frame", "end_frame", "shutter_ms", "readings")},
            correction_ms=longest.get("correction_ms"), spread_ms=longest.get("spread_ms"),
            code_agreement=longest.get("agreement"), pieces_json=json.dumps(value["pieces"]), decoder_json=decoder,
            created_at=datetime.now(timezone.utc).isoformat())
        session.execute(f"INSERT OR IGNORE INTO fine_timing_blocks ({','.join(row)}) VALUES "
                        f"({','.join('?' * len(row))})", tuple(row.values()))
        if commits:
            session.commit()
        done[i] += 1
        progress(dict(stage="fine", camera=camera.label, video_id=camera.video_id, blocks_done=done[i],
                      blocks=len(tasks[i]["blocks"])))

    _run_workers(tasks, workers, cancelled, store, target=_read_worker)
    if cancelled():
        raise InterruptedError("Fine timing cancelled")
    return errors


def _checked_range(start_s, end_s):
    if not (math.isfinite(start_s) and math.isfinite(end_s) and start_s < end_s):
        raise ValueError("The range must start before it ends")


def _base(session, capture_id, config_id):
    from posetrak.db.trial_sync import default_trial_timing

    config_id = config_id or default_trial_timing(session, capture_id)
    if config_id is None:
        raise NotRefinable("The capture has no timing; make one with: posetrak sync analyze")
    return resolve_config_id(session, base_timing(session, config_id))


def range_timing(session, capture_id, start_s, end_s, *, config_id=None, as_stored=False):
    """How a range is timed now; no video is read and nothing is written.

    Args:
        session: The session.
        capture_id: ``captures.id``.
        start_s: Start of the range on the timing's clock, seconds.
        end_s: Its end.
        config_id: The timing, or a version of it; None takes the capture's.
        as_stored: Take only the fine stretches the version *config_id* has, not those measured since.

    Returns:
        The ``RangeTiming``.

    Raises:
        NotRefinable: If the timing cannot be made fine in ranges.
    """
    _checked_range(start_s, end_s)
    base = _base(session, capture_id, config_id)
    version, only = finest_timing(session, base), None
    if as_stored:
        version = resolve_config_id(session, config_id)
        provenance = SyncConfigRepository(session).load_policy(version).clock().document.get("provenance", {})
        only = provenance.get("fine_timing", {}).get("blocks", {})
    _, cameras = _cameras(session, base)
    states = []
    for camera in cameras:
        blocks = _Blocks(session, camera, None if only is None else only.get(camera.timing_id, ()))
        states.append(_state(camera, blocks, _correction(blocks, camera) if camera.model else None, start_s, end_s))
    return RangeTiming(version, base, start_s, end_s, _with_manual(session, version, states))


def timing_of_run(session, run_id):
    """The timing a tracking run was made with, over the time it tracked.

    Args:
        session: The session.
        run_id: ``tracking_runs.id``.

    Returns:
        ``(RangeTiming, better)``: the timing as it was for the run, and whether tracking again would use a finer
        one, measured since or still to be measured.

    Raises:
        NotRefinable: If the run's timing cannot be made fine in ranges, or the run has no results.
    """
    capture_id, config_id, start_s, end_s = session.execute(
        "SELECT c.shot_id, c.id, (SELECT MIN(timestamp_s) FROM tracking_results WHERE run_id=r.id),"
        " (SELECT MAX(timestamp_s) FROM tracking_results WHERE run_id=r.id)"
        " FROM tracking_runs r JOIN sync_configs c ON c.id=r.sync_config_id WHERE r.id=?", (run_id,)).fetchone()
    if start_s is None or start_s >= end_s:
        raise NotRefinable("The run has no results")
    made, now = (range_timing(session, capture_id, start_s, end_s, config_id=config_id, as_stored=stored)
                 for stored in (True, False))
    then = {c.video_id: c for c in made.cameras}
    return made, any(b.state in (FINE, OUTSIDE, NOT_READ) and not (b.video_id in then and then[b.video_id].fine)
                     for b in now.cameras)


def contradicted(session, capture_id):
    """The ids of the videos whose fine stretches show that the capture's timing is wrong about them.

    Args:
        session: The session.
        capture_id: ``captures.id``.

    Returns:
        The videos with a jump of the clock, or whose slow code and fine LEDs do not agree.
    """
    try:
        _, cameras = _cameras(session, _base(session, capture_id, None))
    except (ValueError, OSError):
        return set()
    found = set()
    for camera in cameras:
        blocks = _Blocks(session, camera)
        if camera.model and blocks:
            correction = _correction(blocks, camera)
            if correction.jumps or correction.contradicting:
                found.add(camera.video_id)
    return found


@dataclass(frozen=True)
class VideoTiming:
    """Where on the timing's clock a video is timed, and how."""

    camera: str  # its label
    video_id: str
    whole: bool  # its timing outside the fine stretches comes from the whole video, not a few stretches
    span: tuple[float, float] | None  # its first and last frame, in seconds; None without a clock
    fine: tuple[tuple[float, float], ...] = ()  # the stretches timed finely, in seconds
    manual: bool = False  # a manual sync, which is neither quick nor whole


def video_timings(session, capture_id, config_id=None):
    """How each video of a timing is timed over its whole length; no video is read.

    Args:
        session: The session.
        capture_id: ``captures.id``.
        config_id: The timing, or a version of it; None takes the capture's.

    Returns:
        A ``VideoTiming`` for every video in the timing or with a manual sync. Stretches in which the beacon could not be read
        are not fine.

    Raises:
        NotRefinable: If the timing cannot be made fine in ranges.
    """
    base = _base(session, capture_id, config_id)
    _, cameras = _cameras(session, base)
    manual, found = manual_videos(session, base), []
    if manual:
        clock = SyncConfigRepository(session).load_policy(finest_timing(session, base)).clock()
        for video, (_, label) in manual.items():
            part = clock.videos[video].intervals[0]
            found.append(VideoTiming(label, video, False, tuple(
                clock.time_for_frame(clock.address(video, n)).time_s for n in (part.first_frame, part.end_frame - 1)),
                manual=True))
        cameras = [c for c in cameras if c.video_id not in manual]
    for camera in cameras:
        make = functools.partial(VideoTiming, camera.label, camera.video_id, camera.whole)
        if not camera.model:
            found.append(make(None))
            continue
        blocks, (first, last) = _Blocks(session, camera), camera.times_ms[[0, -1]]
        spans = [(max(a, first), min(b, last))
                 for a, b, timed in _inner_parts(camera, blocks, _correction(blocks, camera)) if timed] if blocks else []
        seconds = [tuple(float(t) / 1000 + camera.shift_s for t in s) for s in [(first, last), *spans] if s[1] > s[0]]
        found.append(make(seconds[0], tuple(seconds[1:])))
    return found


def fine_stretches(session, capture_id, config_id=None):
    """Where the cameras of a capture's timing are timed finely.

    Args:
        session: The session.
        capture_id: ``captures.id``.
        config_id: The timing, or a version of it; None takes the capture's.

    Returns:
        Camera label -> its ``(start, end)`` stretches on the timing's clock, in seconds, without those in
        which the beacon could not be read. Empty for a timing that has none or cannot have any.
    """
    found = {}
    try:
        for video in video_timings(session, capture_id, config_id):
            if video.fine:
                found.setdefault(video.camera, []).extend(video.fine)
    except (ValueError, OSError):
        return {}
    return found


def refine_range(session, capture_id, start_s, end_s, *, config_id=None, workers=3, threads=24, cancelled=lambda: False,
                 progress=lambda event: None):
    """Time a range finely, reading only what no earlier range has read, and store it.

    Args:
        session: The session. What was read is committed block by block, and the new version at the end,
            unless the caller has a transaction open.
        capture_id: ``captures.id``.
        start_s: Start of the range on the timing's clock, seconds.
        end_s: Its end.
        config_id: The timing, or a version of it; None takes the capture's.
        workers: How many cameras are read at once.
        threads: The most threads they use together.
        cancelled: Whether to stop.
        progress: As in :func:`_read`.

    Returns:
        The ``RangeTiming``. A camera that could not be made fine says so in its state.

    Raises:
        NotRefinable: If the timing cannot be made fine in ranges.
        InterruptedError: If cancelled; the next call goes on with what is missing.
    """
    _checked_range(start_s, end_s)
    base = _base(session, capture_id, config_id)
    document, cameras = _cameras(session, base)
    timed = [c for c in cameras if c.model]
    commits, errors, frames_read = not session.in_transaction, {}, 0
    stored = {c.video_id: _Blocks(session, c) for c in timed}
    for margin in (1, REACH_BLOCKS):
        wanted = []
        for camera in timed:
            blocks = stored[camera.video_id]
            if margin > 1 and _state(camera, blocks, _correction(blocks, camera), start_s, end_s).seen_s >= SEEN_S:
                continue
            if _state(camera, blocks, _correction(blocks, camera), start_s, end_s).state == NO_VIDEO:
                continue
            missing = {n: f for n in camera.blocks(start_s, end_s, margin)
                       if n not in blocks and len(f := camera.frames(n))}
            if missing and camera.video_id not in errors:
                wanted.append((camera, missing))
        errors.update(_read(session, wanted, workers, threads, cancelled, progress))
        for camera, _ in wanted:
            stored[camera.video_id] = _Blocks(session, camera)
        frames_read += sum(len(f) for c, blocks in wanted for n, f in blocks.items() if n in stored[c.video_id])
    corrected = [(c, stored[c.video_id], _correction(stored[c.video_id], c)) for c in timed]
    key = _store_version(session, capture_id, base, document, corrected)
    if commits:
        session.commit()
    results = {c.video_id: (blocks, correction) for c, blocks, correction in corrected}
    return RangeTiming(key, base, start_s, end_s, _with_manual(session, key, [
        _state(c, *results.get(c.video_id, (None, None)), start_s, end_s, errors.get(c.video_id)) for c in cameras]),
        frames_read)


def start_alongside(session_path, capture_id, start_s, end_s, config_id, *, say=lambda text: None, **options):
    """Time a range finely in a thread, while other work that does not wait for the result goes on.

    Args:
        session_path: The session file; the thread opens a connection of its own.
        capture_id: ``captures.id``.
        start_s: Start of the range on the timing's clock, seconds.
        end_s: Its end.
        config_id: The timing.
        say: Receives lines of text for the user, from the thread.
        options: As in :func:`refine_range`.

    Returns:
        The started thread. It ends with the program; what it read until then is kept.
    """
    def work():
        try:
            with contextlib.closing(open_session(Path(session_path))) as session:
                timing_for_work(session, capture_id, start_s, end_s, config_id, say=say, workers=1,
                                threads=THREADS_ALONGSIDE, **options)
        except InterruptedError:
            pass
        except Exception as error:  # the session cannot be opened
            say(f"Fine timing failed: {error}")

    thread = threading.Thread(target=work, name="fine timing", daemon=True)
    thread.start()
    return thread


def timing_for_work(session, capture_id, start_s, end_s, config_id, *, say=lambda text: None, **options):
    """The version of a timing that work on a range should use, after timing the range finely.

    Fine timing never stands in the way of the work: whatever goes wrong is said, and the timing is used as it is.

    Args:
        session: The session.
        capture_id: ``captures.id``.
        start_s: Start of the range on the timing's clock, seconds.
        end_s: Its end.
        config_id: The timing the work would use otherwise; None for a capture without one.
        say: Receives lines of text for the user.
        options: As in :func:`refine_range`.

    Returns:
        ``sync_configs.id``: the version with all fine stretches, or *config_id* if it has none.

    Raises:
        InterruptedError: If cancelled.
    """
    if config_id is None:
        return None
    try:
        timing = refine_range(session, capture_id, start_s, end_s, config_id=config_id, **options)
    except InterruptedError:
        raise
    except NotRefinable:
        return config_id
    except Exception as error:
        say(f"Fine timing failed, the timing is used as it is: {error or type(error).__name__}")
        return finest_timing(session, config_id)
    say(timing.words)
    return timing.sync_config_id
