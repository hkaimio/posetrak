# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Generated three-camera observed-only comparison-chain evidence."""

from copy import deepcopy
import hashlib
import numpy as np
from .test_from_wand_analysis import bundle as base_bundle
from posetrak.sync.from_analysis import fingerprint
from posetrak.sync.from_wand_analysis import compile_wand_candidate


def make_bundle(tmp_path, *, chain=True, contradictory=False, disconnected=False):
    request, result, args = base_bundle.__wrapped__()
    q = deepcopy(request)
    r = deepcopy(result)
    q["videos"] = []
    r["videos"] = []
    sources = {}
    indexes = {}
    evidence = {}
    for i in range(3):
        vid = f"v{i}"
        cam = f"camera{i}"
        path = tmp_path / (vid + ".bin")
        path.write_bytes(("generated source " + vid).encode())
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        v = deepcopy(result["videos"][0])
        v.update(video_id=vid, camera_id=cam, source_sha256=sha)
        rv = deepcopy(request["videos"][0])
        rv.update(video_id=vid, camera_id=cam, path=str(path))
        src = deepcopy(args["sources"]["video"])
        src.update(sha256=sha, camera_id=cam)
        ix = deepcopy(args["indexes"]["video"])
        ev = deepcopy(args["evidence"]["video"])
        if not contradictory:
            n = np.arange(100)
            ok = np.ones(100, bool)
            ok[4] = False
            if chain:
                if i == 0 or (disconnected and i == 1):
                    ok[60:] = False
                if i == 2:
                    ok[20:60] = False
            accepted = np.repeat(ok[:, None], 2, axis=1)
            codes = ok.astype(np.int64)
            ev = dict(
                domain0_ordinals=n,
                domain0_domains=np.zeros(100, np.int64),
                domain0_times=n / 10,
                domain0_training=n < 20,
                domain0_shape_accepted=accepted,
                domain0_phase_residual_ms=np.full((100, 2), 0.2),
                domain0_reliable=accepted.copy(),
                domain0_support_code=codes,
            )
            v["windows"][1].update(start_s=2.0, end_s=10.0)
            d = v["domains"][0]
            ranges = []
            for ordinal, code in zip(n, codes):
                reason = "observed" if code else "no_usable_phase"
                if ranges and ranges[-1]["reason"] == reason:
                    ranges[-1]["end_frame"] = int(ordinal) + 1
                else:
                    ranges.append(
                        dict(
                            first_frame=int(ordinal),
                            end_frame=int(ordinal) + 1,
                            pts_segment=0,
                            reason=reason,
                        )
                    )
            d["evidence_ranges"] = ranges
            d["quality"] = dict(observed_frames=int(ok.sum()), contradiction_frames=0)
            held = n[(n >= 20) & ok] / 10
            d["validation"].update(
                shape_accepted_frames=len(held),
                span_s=float(np.ptp(held)),
                bank_contradiction_frames=0,
            )
        q["videos"].append(rv)
        r["videos"].append(v)
        sources[vid] = src
        indexes[vid] = ix
        evidence[vid] = ev
    r["request_sha256"] = fingerprint(q)
    args = dict(sources=sources, indexes=indexes, evidence=evidence)
    candidate = compile_wand_candidate(q, r, **args, capture_id="capture")
    return candidate, q, r, args


def make_interval_bundle(tmp_path):
    from posetrak.sync.wand_clock_validation import SCHEMA, METHOD, binding

    c, q, r, args = make_bundle(tmp_path, contradictory=True)
    for v in r["videos"]:
        vid = v["video_id"]
        n = np.arange(100)
        phase = np.full((100, 2), 0.2)
        phase[[15, 75]] = [2.0, 0.0]
        accepted = np.ones((100, 2), bool)
        accepted[4] = False
        reliable = accepted.copy()
        reliable[[15, 75]] = False
        codes = np.ones(100, np.int64)
        codes[4] = 0
        codes[[15, 75]] = 2
        args["evidence"][vid] = dict(
            domain0_ordinals=n,
            domain0_domains=np.zeros(100, np.int64),
            domain0_times=n / 10,
            domain0_training=n < 60,
            domain0_shape_accepted=accepted,
            domain0_phase_residual_ms=phase,
            domain0_reliable=reliable,
            domain0_support_code=codes,
        )
        v["windows"][0].update(end_s=6.0)
        v["windows"][1].update(start_s=6.0, end_s=10.0)
        d = v["domains"][0]
        d["validation"].update(shape_accepted_frames=40, span_s=3.9)
        update_domain_evidence(d, args["evidence"][vid])
    c = compile_wand_candidate(q, r, **args, capture_id="capture")
    alternate = deepcopy(r)
    alternate_evidence = deepcopy(args["evidence"])
    domains = {}
    for v in alternate["videos"]:
        vid = v["video_id"]
        ev = alternate_evidence[vid]
        drop = ev["domain0_training"] & (ev["domain0_support_code"] == 2)
        ev["domain0_shape_accepted"][drop] = False
        ev["domain0_reliable"][drop] = False
        ev["domain0_phase_residual_ms"][drop] = np.nan
        ev["domain0_support_code"][drop] = 0
        update_domain_evidence(v["domains"][0], ev)
        checks = []
        clock = v["domains"][0]["clock"]
        for w in v["windows"]:
            select = (ev["domain0_times"] >= w["start_s"]) & (
                ev["domain0_times"] < w["end_s"]
            )
            checks.append(
                dict(
                    bank=1,
                    start_s=w["start_s"],
                    end_s=w["end_s"],
                    role=w["role"],
                    ordinals=ev["domain0_ordinals"][select].tolist(),
                    acquisition=dict(
                        locked=True,
                        camera_rate=clock["rate"],
                        camera_offset_ms=clock["offset_s"] * 1000
                        + w["start_s"] * clock["rate"] * 1000,
                        used_symbols=30,
                        agreement=1.0,
                        margin=0.2,
                        reason="confidence_pass",
                    ),
                )
            )
        domains[vid] = {
            "0": dict(excluded_training_ordinals=[15], coarse_checks=checks)
        }
    hashes = {v["video_id"]: "a" * 64 for v in r["videos"]}
    manifest = dict(
        schema=SCHEMA,
        method=METHOD,
        binding=binding(c, q, r, **args),
        trace_file_sha256=deepcopy(hashes),
        refit_result=alternate,
        domains=domains,
    )
    args["clock_validation"] = dict(
        manifest=manifest, evidence=alternate_evidence, trace_file_sha256=hashes
    )
    return c, q, r, args


def update_domain_evidence(domain, ev):
    codes = ev["domain0_support_code"]
    ranges = []
    for ordinal, code in zip(ev["domain0_ordinals"], codes):
        reason = ("no_usable_phase", "observed", "contradiction")[int(code)]
        if (
            ranges
            and ranges[-1]["reason"] == reason
            and ranges[-1]["end_frame"] == ordinal
        ):
            ranges[-1]["end_frame"] = int(ordinal) + 1
        else:
            ranges.append(
                dict(
                    first_frame=int(ordinal),
                    end_frame=int(ordinal) + 1,
                    pts_segment=0,
                    reason=reason,
                )
            )
    domain["evidence_ranges"] = ranges
    domain["quality"] = dict(
        observed_frames=int((codes == 1).sum()),
        contradiction_frames=int((codes == 2).sum()),
    )
