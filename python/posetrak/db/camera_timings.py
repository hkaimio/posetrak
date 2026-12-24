# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The timing of each camera by itself, and the capture's timing put together from them.

A camera's clock follows from its own video, so it is read once and kept as a row of ``camera_timings``.
The capture's timing is a bundle of the same files as an analysis of all videos at once writes
(:func:`posetrak.db.wand_analysis.read_wand_bundle` checks it the same way), made by :func:`choose` and
:func:`write` without decoding: the clock, the evidence and the checks of each camera are copied
unchanged, and only the comparison between the cameras is new.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
import shutil
import statistics
import uuid

import numpy as np

from posetrak.db.wand_analysis import _hash, read_wand_bundle
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.from_wand_analysis import coarse_clock, compile_wand_candidate
from posetrak.sync.wand_clock_validation import SCHEMA, binding
from posetrak.sync.wand_qualification import COMPARED_LIMIT_MS, MIN_TIMED_CAMERAS, qualify_wand_candidate

ARRAYS = ("index", "traces", "evidence", "clock-validation-evidence")
#: How far the logged start of a recording may be from its start on the beacon's clock, relative to the other
#: cameras. A confirmed start is good to a few tenths of a second, an unconfirmed one to a few seconds.
START_TOLERANCE_S = 10.0
OTHER_TAKE = "so it is of another capture"  # how the reason of a camera left out for that ends


@dataclass(frozen=True)
class CameraTiming:
    """One camera of an analysis bundle: everything its timing consists of."""

    id: str  # camera_timings.id
    input_sha256: str
    folder: Path  # with the arrays of ARRAYS, as .npz
    request: dict  # the decode request, for this video only
    source: dict  # its entry of sources.json
    result: dict  # the result without its videos
    video: dict  # its entry of the result's videos
    refit: dict  # its entry of the clock check's refit
    checks: dict  # its entry of the clock check's domains
    method: str  # of the clock check

    @property
    def video_id(self):
        return self.video["video_id"]

    @property
    def camera_id(self):
        return self.video["camera_id"]

    @property
    def quick(self):
        return "quick" in self.video

    @property
    def check_windows(self):
        return self.result["options"]["validation_windows"]


def own_options(options, quick):
    """Decoder options as those of one camera, which was read quickly or whole.

    Args:
        options: The options of a request or result. Those of several cameras name ``quick`` only when all
            were read so; each video of a result has a ``quick`` entry when it was.
        quick: Whether this camera was.

    Returns:
        The options, with ``quick`` set or absent.
    """
    return {k: v for k, v in options.items() if k != "quick"} | ({"quick": True} if quick else {})


def camera_input(request, source, video_id):
    """The fingerprint of what a camera's timing depends on.

    Neither the file's path, which differs between computers, nor the decoder's version, nor the number
    of check windows, of which more than asked for is as good.

    Args:
        request: A decode request that has the video.
        source: The video's entry of the sources.
        video_id: ``capture_videos.id``.

    Returns:
        ``camera_timings.input_sha256``.
    """
    video = next(v for v in request["videos"] if v["video_id"] == video_id)
    options = {k: v for k, v in request.get("options", {}).items() if k != "validation_windows"}
    return fingerprint(dict(
        video={k: v for k, v in video.items() if k != "path"}, source=source, options=options,
        **{k: request.get(k) for k in ("target", "emission_group_id", "run_id")}))


def read_cameras(bundle, content=None):
    """The cameras of a bundle.

    Args:
        bundle: An analysis bundle of one or more videos.
        content: What :func:`read_wand_bundle` returned for it; None reads and checks it here.

    Returns:
        A ``CameraTiming`` per video; empty for a bundle whose clocks have not been checked.

    Raises:
        ValueError, OSError: If the bundle is incomplete or altered.
    """
    bundle = Path(bundle)
    values, _, files = content or read_wand_bundle(bundle)
    if "clock-validation.json" not in files:
        return []
    checked = json.loads((bundle / "clock-validation.json").read_text(encoding="utf-8"))
    result = values["result"]
    cameras = []
    for i, (video, refit) in enumerate(zip(result["videos"], checked["refit_result"]["videos"])):
        key = video["video_id"]
        source, checks = values["sources"][key], checked["domains"][key]
        request = dict(values["request"], options=own_options(values["request"].get("options", {}), "quick" in video))
        digest = camera_input(request, source, key)
        cameras.append(CameraTiming(
            fingerprint([digest, video, refit, checks,
                         [files[f"video-{i:03d}/{name}.npz"]["sha256"] for name in ARRAYS]]),
            digest, bundle / f"video-{i:03d}",
            dict(request, videos=[v for v in request["videos"] if v["video_id"] == key]), source,
            dict({k: v for k, v in result.items() if k != "videos"},
                 options=own_options(result["options"], "quick" in video)), video, refit, checks, checked["method"]))
    return cameras


def register(session, capture_id, bundle, content=None):
    """Store the timing of each camera of a bundle; the caller commits.

    A timing stored before is kept as it is; only its folder becomes this one, whose files were just checked.

    Args:
        session: The session database.
        capture_id: ``captures.id``.
        bundle: The bundle, in the place where it stays.
        content: As in :func:`read_cameras`.

    Returns:
        The ``CameraTiming`` of its videos.

    Raises:
        ValueError, OSError: If the bundle is damaged or of other videos than the capture's.
    """
    cameras = read_cameras(bundle, content)
    for c in cameras:
        if session.execute("SELECT 1 FROM capture_videos WHERE id=? AND shot_id=? AND sha256=?",
                           (c.video_id, capture_id, c.source["sha256"])).fetchone() is None:
            raise ValueError(f"{bundle}: video {c.video_id} is not the capture's")
    for c in cameras:
        if session.execute("UPDATE camera_timings SET bundle=? WHERE id=?", (str(bundle), c.id)).rowcount:
            continue
        clocks = [dict(pts_segment=d["pts_segment"], **{k: (d["clock"] or {}).get(k) for k in ("rate", "offset_s")})
                  for d in c.video["domains"]]
        values = dict(
            id=c.id, video_id=c.video_id, video_sha256=c.source["sha256"], mode="quick" if c.quick else "whole",
            status=c.video["status"],
            input_sha256=c.input_sha256, target_sha256=c.result["target_sha256"], camera_mode_id=c.source["mode_id"],
            intrinsics_calibration_id=c.source["camera_model"].get("id"),
            readout_ms=c.source["camera_model"].get("readout_ms"), options_json=json.dumps(c.result["options"]),
            clocks_json=json.dumps(clocks),
            decoder_json=json.dumps(c.result["decoder"]) if c.result.get("decoder") else None,
            bundle=str(bundle), created_at=datetime.now(timezone.utc).isoformat())
        session.execute(f"INSERT INTO camera_timings ({','.join(values)}) VALUES ({','.join('?' * len(values))})",
                        tuple(values.values()))
    return cameras


def sound(camera, capture_id):
    """Whether a ``CameraTiming`` has a fine clock that passes its own checks."""
    row = combine([camera], capture_id).qualification["cameras"][camera.camera_id]
    return row["level"] == "fine" and not any(d["reasons"] for d in row["domains"])


def stored_camera(session, video_id, input_sha256, check_windows):
    """The stored timing of a video for the given inputs, a fine one before others, then the newest.

    Args:
        session: The session database.
        video_id: ``capture_videos.id``.
        input_sha256: :func:`camera_input`.
        check_windows: The least number of check windows wanted.

    Returns:
        The ``CameraTiming``, or None if there is none whose files are intact.
    """
    for key, bundle, options in session.execute(
            "SELECT id,bundle,options_json FROM camera_timings WHERE video_id=? AND input_sha256=? "
            "ORDER BY status='fine_decoded' DESC, created_at DESC", (video_id, input_sha256)).fetchall():
        if json.loads(options)["validation_windows"] < check_windows:
            continue
        try:
            found = next((c for c in read_cameras(bundle) if c.id == key), None)
        except (OSError, ValueError, KeyError):
            continue
        if found:
            return found
    return None


def folder_names(session, capture_id):
    """The folder in a capture folder's ``timing/`` that holds each stored camera timing.

    Args:
        session: The session database.
        capture_id: ``captures.id``.

    Returns:
        ``camera_timings.id`` -> the candidate id of a stored timing of the capture that includes it, else its own id.
    """
    names = {r[0]: r[0] for r in session.execute(
        "SELECT t.id FROM camera_timings t JOIN capture_videos v ON v.id=t.video_id WHERE v.shot_id=?", (capture_id,))}
    for candidate, key in session.execute(
            "SELECT json_extract(m,'$.candidate_id'),c.value FROM (SELECT a.rowid AS n,"
            "IIF(json_valid(a.manifest_json),a.manifest_json,'{}') AS m FROM sync_wand_analyses a "
            "JOIN sync_configs s ON s.id=a.sync_config_id WHERE s.shot_id=?),json_each(m,'$.camera_timings') c "
            "ORDER BY n DESC", (capture_id,)):
        if key in names:
            names[key] = candidate
    return names


@dataclass(frozen=True)
class Combination:
    """Several cameras as one analysis, in memory."""

    cameras: list
    values: dict  # request, sources, result and candidate
    validation: dict  # clock-validation.json
    qualification: dict


def combine(cameras, capture_id):
    """Put cameras together as one analysis of the capture, and compare them.

    Args:
        cameras: One ``CameraTiming`` or more, each of another camera.
        capture_id: ``captures.id``.

    Returns:
        The ``Combination``; the clocks in it are those of *cameras*, unchanged.

    Raises:
        ValueError: If they were timed with different targets or options.
    """
    cameras = sorted(cameras, key=lambda c: (c.camera_id, c.video_id))
    first = cameras[0]
    windows = max(c.check_windows for c in cameras)

    def shared(c):
        options = {k: v for k, v in c.result["options"].items() if k not in ("validation_windows", "quick")}
        return [options, c.method, c.request["target"], *(c.result.get(k) for k in (
            "schema", "algorithm", "target", "emission_group_id", "run_id", "timeline"))]

    if any(shared(c) != shared(first) for c in cameras):
        raise ValueError("The cameras were timed with different targets or options")
    quick = all(c.quick for c in cameras)
    options = dict(own_options(first.request.get("options", {}), quick), validation_windows=windows)
    request = dict(first.request, options=options,
                   videos=[c.request["videos"][0] for c in cameras])
    detectors = sorted({c.result["detector_fingerprint"] for c in cameras})
    # What differs between the cameras, such as the decoder's version, is in camera_timings only.
    common = {k: v for k, v in first.result.items()
              if k != "host_execution" and all(c.result.get(k) == v for c in cameras)}
    common.update(options=dict(own_options(first.result["options"], quick), validation_windows=windows),
                  detector_fingerprint=detectors[0] if len(detectors) == 1 else fingerprint(detectors),
                  request_sha256=fingerprint(request))
    result = dict(common, videos=[c.video for c in cameras])
    sources = {c.video_id: c.source for c in cameras}
    arrays = {name: {c.video_id: _load(c.folder / f"{name}.npz") for c in cameras}
              for name in ARRAYS if name != "traces"}
    numeric = dict(sources=sources, indexes=arrays["index"], evidence=arrays["evidence"])
    candidate = compile_wand_candidate(request, result, **numeric, capture_id=capture_id)
    traces = {c.video_id: _hash(c.folder / "traces.npz") for c in cameras}
    validation = dict(
        schema=SCHEMA, method=first.method, binding=binding(candidate, request, result, **numeric),
        trace_file_sha256=traces, refit_result=dict(common, videos=[c.refit for c in cameras]),
        domains={c.video_id: c.checks for c in cameras}, producer=dict(name="posetrak.camera-timings.v1"))
    qualification = qualify_wand_candidate(
        candidate, request, result, **numeric, clock_validation=dict(
            manifest=validation, evidence=arrays["clock-validation-evidence"], trace_file_sha256=traces))
    return Combination(cameras, dict(request=request, sources=sources, result=result, candidate=candidate),
                       validation, qualification)


def _load(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {k: arrays[k] for k in arrays.files}


def write(combination, output):
    """Write a combination as an analysis bundle; the same cameras always give the same files.

    Args:
        combination: The ``Combination``.
        output: The new bundle folder; it takes its name when it is complete.
    """
    output = Path(output)
    staging = output.with_name(f".{output.name}-{uuid.uuid4().hex[:8]}")
    staging.mkdir(parents=True)
    for name, value in dict(combination.values, **{"clock-validation": combination.validation}).items():
        (staging / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for i, c in enumerate(combination.cameras):
        folder = staging / f"video-{i:03d}"
        folder.mkdir()
        for name in ARRAYS:
            shutil.copyfile(c.folder / f"{name}.npz", folder / f"{name}.npz")
    staging.rename(output)


def _checked_spans(camera):
    """The (start, end) of a camera's check stretches on the beacon's clock, in seconds."""
    clocks = {d["pts_segment"]: d["clock"] for d in camera.video["domains"] if d["clock"]}
    return [tuple(w[k] * clock["rate"] + clock["offset_s"] for k in ("start_s", "end_s"))
            for w in camera.video["windows"] if w["role"] == "validation" and (clock := clocks.get(w["pts_segment"]))]


def check_moment(cameras, length_s=6.0):
    """When another camera's quick timing should check its clock to be compared with these.

    Args:
        cameras: The ``CameraTiming`` of the capture's other cameras.
        length_s: Length of its check stretch.

    Returns:
        The middle of the stretch, in seconds of the beacon's clock: where most of *cameras* have check footage,
        and of such places the one nearest to the middle of the take. None without a camera to compare with.
    """
    spans = [s for c in cameras if (s := _checked_spans(c))]
    if not spans:
        return None
    first, last = min(s[0][0] for s in spans), max(s[-1][1] for s in spans)
    middles = [first + length_s / 2 + n * 0.5 for n in range(max(1, int((last - first - length_s) * 2) + 1))]

    def shared(m):
        return sum(max(0.0, min(b, m + length_s / 2) - max(a, m - length_s / 2)) for s in spans for a, b in s)

    return max(middles, key=lambda m: (round(shared(m), 1), -abs(m - (first + last) / 2)))


def quick_checks(cameras):
    """The (start, end) of the check stretches of the quick ones among *cameras*, in seconds of their files."""
    return [(w["start_s"], w["end_s"]) for c in cameras if c.quick
            for w in c.video["windows"] if w["role"] == "validation"]


def _span(camera):
    """(start, end) of the camera's video on the beacon's clock in seconds, or None without a clock."""
    for domain in camera.video["domains"]:
        clock = domain["clock"] or coarse_clock(domain, camera.video)
        if clock:
            native = next(d for d in camera.video["native_domains"] if d["pts_segment"] == domain["pts_segment"])
            return tuple(float(native[f"{end}_pts"] * Fraction(native[f"{end}_time_base"])) * clock.get("rate", 1.0)
                         + clock["offset_s"] for end in ("first", "last"))
    return None


def _apart(seconds):
    """ "4 min 12 s after", or "before" for a negative time."""
    minutes, rest = divmod(round(abs(seconds)), 60)
    return (f"{minutes} min " if minutes else "") + f"{rest} s " + ("after" if seconds > 0 else "before")


def _other_takes(spans, trusted, started):
    """The cameras whose videos are of another take than the others', with the reason.

    Args:
        spans: Video id -> (start, end) on the beacon's clock.
        trusted: Video ids known to be of the take.
        started: Video id -> logged start of the recording, seconds on any one clock.

    Returns:
        Video id -> reason.
    """
    groups = []
    for key in sorted(spans, key=spans.get):
        if groups and spans[key][0] <= max(spans[k][1] for k in groups[-1]):
            groups[-1].append(key)
        else:
            groups.append([key])
    take = max(groups, key=lambda g: (len(trusted & set(g)), len(g)), default=[])
    middle = statistics.median(spans[k][0] for k in take) if take else 0
    out = {k: f"its video starts {_apart(spans[k][0] - middle)} the others, {OTHER_TAKE}"
           for k in spans if k not in take}
    lead = {k: spans[k][0] - started[k] for k in take if k in started}
    # A member's own value, so that of two cameras one stays.
    usual = statistics.median_low([lead[k] for k in lead if k in trusted] or lead.values()) if lead else 0
    out.update((k, f"by the beacon its video starts {_apart(v - usual)} the time logged for it, "
                f"compared with the others, {OTHER_TAKE}")
               for k, v in lead.items() if abs(v - usual) > START_TOLERANCE_S)
    return out


def _spoilers(qualification, trusted):
    """The cameras that keep the others from being used, with the reason; empty if that is not decidable.

    Args:
        qualification: Of three timed cameras or more.
        trusted: Camera ids of the timing the capture had before.

    Returns:
        Camera id -> reason.
    """
    out = {}
    levels = qualification["camera_levels"]
    for cam, row in qualification["cameras"].items():
        own = [r for d in row["domains"] for r in d["reasons"]]
        if own or {f"{cam}:ambiguous_time_domain", f"{cam}:no_observed_support"} & set(qualification["reasons"]):
            out[cam] = "its own check footage does not agree with its clock"
    links = {c: {c} for c in levels if levels[c] == "fine" and c not in out}
    refit = {tuple(p["cameras"]): p for p in qualification["refit_pairs"] or qualification["pairs"]}
    for p in qualification["pairs"]:
        a, b = p["cameras"]
        if a in links and b in links and p["comparison_edge"] and refit[a, b]["comparison_edge"]:
            joined = links[a] | links[b]
            for c in joined:
                links[c] = joined
    groups = sorted({tuple(sorted(g)) for g in links.values()})
    keep = max(groups, key=lambda g: (len(trusted & set(g)), len(g)), default=())
    for cam in links.keys() - set(keep):
        differs = any((p["maximum_ms"] or 0) > COMPARED_LIMIT_MS
                      for p in qualification["pairs"] if cam in p["cameras"] and set(p["cameras"]) & set(keep))
        out[cam] = ("its clock disagrees with the other cameras" if differs else
                    "too little check footage shows the beacon to it and the others at once, to compare them")
    return out


def choose(cameras, capture_id, trusted=frozenset(), started=None):
    """Combine the cameras that go together, leaving out those that would spoil the timing of the others.

    A camera of another take is left out. Of three timed cameras or more, those are left out whose clock
    fails its own checks, or that do not agree with the others, if the rest is usable then. Which of two
    is wrong cannot be told, so both stay. A camera without any timing stays too: it changes nothing.

    Args:
        cameras: The ``CameraTiming`` of each camera.
        capture_id: ``captures.id``.
        trusted: Video ids of the timing the capture had before; they stay before others.
        started: Video id -> logged start of its recording in seconds; None if not known.

    Returns:
        ``(combination, left_out)``: *left_out* maps the camera ids left out to the reason.
    """
    spans = {c.video_id: s for c in cameras if (s := _span(c)) is not None}
    trusted = set(trusted) & spans.keys()
    camera_of = {c.video_id: c.camera_id for c in cameras}
    out = {camera_of[k]: why for k, why in _other_takes(spans, trusted, started or {}).items()}
    kept = combine([c for c in cameras if c.camera_id not in out], capture_id)
    timed = [c for c, level in kept.qualification["camera_levels"].items() if level != "none"]
    if kept.qualification["status"] == "needs-attention" and len(timed) > MIN_TIMED_CAMERAS:
        spoilers = _spoilers(kept.qualification, {camera_of[k] for k in trusted})
        if spoilers and len(timed) - len(spoilers) >= MIN_TIMED_CAMERAS:
            rest = combine([c for c in kept.cameras if c.camera_id not in spoilers], capture_id)
            if rest.qualification["status"] != "needs-attention" and "not_compared" not in rest.qualification["reasons"]:
                return rest, {**out, **spoilers}
    return kept, out
