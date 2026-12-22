# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Optional numeric-only validation producer; qualification never calls this module."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import time
import uuid
import numpy as np
from posetrak.sync.from_wand_analysis import coarse_clock, compile_wand_candidate
from posetrak.sync.wand_clock_validation import (
    SCHEMA,
    METHOD,
    NEIGHBORHOOD_METHOD,
    binding,
    coarse_check_banks,
    fitting_exclusions,
)


def compute_clock_validation(
    candidate,
    request,
    result,
    *,
    sources,
    indexes,
    evidence,
    traces,
    trace_file_sha256,
    training_exclusion_margin_s=0.0,
):
    from sync_device.wand_fitting import fit_domain, _ranges
    from sync_device.wand_models import (
        WandTarget,
        CameraModel,
        VideoSpec,
        DecodeOptions,
    )
    from sync_device.coarse_code import acquire_cold
    from sync_device.wand_runner import clean

    if training_exclusion_margin_s not in (0.0, 0.25):
        raise ValueError("Unsupported fixed exclusion margin")
    started = time.monotonic()
    if (
        compile_wand_candidate(
            request,
            result,
            sources=sources,
            indexes=indexes,
            evidence=evidence,
            capture_id=candidate["capture_id"],
            epoch_shift_s=candidate["time_map"]["provenance"]["epoch_shift_s"],
        )
        != candidate
    ):
        raise ValueError("Immutable input candidate mismatch")
    target = WandTarget.from_dict(request["target"])
    options = DecodeOptions(**request.get("options", {}))
    rotations = {v["video_id"]: v.get("image_rotation_deg", 0) for v in request["videos"]}
    alternate = deepcopy(result)
    out_evidence = {}
    domains = {}
    for video, other in zip(result["videos"], alternate["videos"]):
        vid = video["video_id"]
        tr = traces[vid]
        old = evidence[vid]
        domains[vid] = {}
        out_evidence[vid] = {}
        if not tr:  # the target was not found: there is no reading to check
            continue
        altered = dict(tr, available=tr["available"].copy())
        if not np.array_equal(tr["bank_ids"], np.array([b[0] for b in target.banks])):
            raise ValueError("Numeric trace bank identity mismatch")
        for d in video["domains"]:
            dom = d["pts_segment"]
            prefix = f"domain{dom}_"
            take = tr["domains"] == dom
            if prefix + "ordinals" not in old:
                # A domain with no fine fit has no evidence arrays; a coarse clock is still checked.
                if coarse_clock(d, video) is not None:
                    domains[vid][str(dom)] = dict(
                        excluded_training_ordinals=[],
                        coarse_checks=_coarse_checks(tr, take, video["windows"], dom,
                                                     coarse_check_banks(d), acquire_cold, clean))
                continue
            if not np.array_equal(
                tr["ordinals"][take], old[prefix + "ordinals"]
            ) or not np.array_equal(tr["training"][take], old[prefix + "training"]):
                raise ValueError("Numeric trace address/holdout mismatch")
            drop = fitting_exclusions(
                old,
                prefix,
                METHOD if not training_exclusion_margin_s else NEIGHBORHOOD_METHOD,
            )
            ordinals = old[prefix + "ordinals"][drop]
            altered["available"][np.isin(tr["ordinals"], ordinals) & take] = False
            spec = VideoSpec(
                vid,
                video["camera_id"],
                video["source_sha256"],
                CameraModel.from_dict(video["camera_model"]),
                video["chapter_index"],
                image_rotation_deg=rotations[vid],
            )
            try:
                refit, ev = fit_domain(
                    altered, dom, spec, target, options, lambda: False, lambda _: None
                )
            except ValueError as error:
                ev = {
                    k[len(prefix) :]: v.copy()
                    for k, v in old.items()
                    if k.startswith(prefix)
                }
                ev["shape_accepted"][:] = False
                ev["reliable"][:] = False
                ev["phase_residual_ms"][:] = np.nan
                ev["support_code"][:] = 0
                refit = dict(
                    pts_segment=dom,
                    status="not_found",
                    clock=None,
                    candidate_clock=None,
                    banks={},
                    evidence_ranges=_ranges(
                        ev["ordinals"], ev["domains"], ev["support_code"]
                    ),
                    validation=None,
                    quality=dict(observed_frames=0, contradiction_frames=0),
                    reason=str(error),
                )
            # A no-signal refit may have no arrays; preserve native roles in a blank diagnostic.
            if not ev:
                ev = {
                    k[len(prefix) :]: v.copy()
                    for k, v in old.items()
                    if k.startswith(prefix)
                }
                ev["shape_accepted"][:] = False
                ev["reliable"][:] = False
                ev["phase_residual_ms"][:] = np.nan
                ev["support_code"][:] = 0
                refit["evidence_ranges"] = _ranges(
                    ev["ordinals"], ev["domains"], ev["support_code"]
                )
                refit["quality"] = dict(observed_frames=0, contradiction_frames=0)
            other["domains"][
                other["domains"].index(
                    next(x for x in other["domains"] if x["pts_segment"] == dom)
                )
            ] = clean(refit)
            out_evidence[vid].update({prefix + k: v for k, v in ev.items()})
            checks = _coarse_checks(tr, take, video["windows"], dom, _check_orders(d, video), acquire_cold, clean)
            domains[vid][str(dom)] = dict(
                excluded_training_ordinals=ordinals.tolist(), coarse_checks=checks
            )
        states = {d["status"] for d in other["domains"]}
        other["status"] = next(
            s
            for s in ("fine_decoded", "ambiguous", "coarse_only", "not_found")
            if s in states
        )
    manifest = dict(
        schema=SCHEMA,
        method=METHOD if not training_exclusion_margin_s else NEIGHBORHOOD_METHOD,
        binding=binding(candidate, request, result, sources, indexes, evidence),
        trace_file_sha256=trace_file_sha256,
        refit_result=alternate,
        domains=domains,
        producer=dict(
            name="posetrak.numeric-clock-validation.v1",
            elapsed_s=time.monotonic() - started,
        ),
    )
    return dict(
        manifest=manifest, evidence=out_evidence, trace_file_sha256=trace_file_sha256
    )


def _check_orders(domain, video):
    """``{bank: LED order}`` of the banks whose code locks check this domain's clock; empty for none."""
    if domain["clock"] is not None:
        return {x["bank"]: domain["banks"][str(x["bank"])]["physical_order"]
                for x in domain["clock"]["contributors"]}
    if coarse_clock(domain, video) is not None:
        return coarse_check_banks(domain)
    return {}


def _coarse_checks(tr, take, windows, dom, orders, acquire_cold, clean):
    """Independent code acquisitions of each bank in *orders* in every window of the domain.

    Args:
        tr: The video's LED traces.
        take: Mask of the trace rows of this domain.
        windows: The video's training and check windows.
        dom: The PTS domain.
        orders: Bank id to physical LED order; banks not named are not acquired.
        acquire_cold: The decoder's cold code acquisition.
        clean: The decoder's JSON cleaner for its records.

    Returns:
        One record per window and bank with at least 30 frames.
    """
    checks = []
    for w in windows:
        if w["pts_segment"] != dom or w["end_s"] - w["start_s"] < 1:
            continue
        for j, bank in enumerate(tr["bank_ids"]):
            if int(bank) not in orders:
                continue
            mask = (take & tr["available"][:, j] & (tr["times"] >= w["start_s"])
                    & (tr["times"] < w["end_s"]))
            if mask.sum() < 30:
                continue
            order = orders[int(bank)]
            raw = tr["values"][mask, j, :, 2]
            acquisition = acquire_cold((tr["times"][mask] - w["start_s"]) * 1000,
                                       raw[:, order[12]], raw[:, order[13]])
            checks.append(dict(bank=int(bank), start_s=w["start_s"], end_s=w["end_s"], role=w["role"],
                               ordinals=tr["ordinals"][mask].tolist(), acquisition=clean(acquisition)))
    return checks


def augment_bundle(source, destination, *, training_exclusion_margin_s=0.0):
    source = Path(source).resolve()
    destination = Path(destination).resolve()
    if destination.is_relative_to(source):
        raise ValueError("Validation output must be outside the immutable input bundle")
    if destination.exists() or (source / "clock-validation.json").exists():
        raise ValueError("Refuse existing destination or validation record")
    from posetrak.db.wand_analysis import read_wand_bundle, _hash, _files

    values, _, files = read_wand_bundle(source)
    indexes = {}
    evidence = {}
    traces = {}
    hashes = {}
    for i, v in enumerate(values["result"]["videos"]):
        vid = v["video_id"]
        for name, mapping in [
            ("index", indexes),
            ("evidence", evidence),
            ("traces", traces),
        ]:
            with np.load(source / f"video-{i:03d}/{name}.npz", allow_pickle=False) as z:
                mapping[vid] = {k: z[k].copy() for k in z.files}
        hashes[vid] = files[f"video-{i:03d}/traces.npz"]["sha256"]
    validation = compute_clock_validation(
        values["candidate"],
        values["request"],
        values["result"],
        sources=values["sources"],
        indexes=indexes,
        evidence=evidence,
        traces=traces,
        trace_file_sha256=hashes,
        training_exclusion_margin_s=training_exclusion_margin_s,
    )
    if _files(source) != files:
        raise ValueError("Input bundle changed during numeric validation")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / (
        "." + destination.name + "-" + uuid.uuid4().hex[:8]  # short: Windows limits a path to 259 characters
    )
    shutil.copytree(source, staging)
    for i, v in enumerate(values["result"]["videos"]):
        np.savez_compressed(
            staging / f"video-{i:03d}/clock-validation-evidence.npz",
            **validation["evidence"][v["video_id"]],
        )
    (staging / "clock-validation.json").write_text(
        json.dumps(validation["manifest"], indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for name, record in files.items():
        if (
            _hash(source / name) != record["sha256"]
            or _hash(staging / name) != record["sha256"]
        ):
            raise ValueError("Immutable input artifacts changed during augmentation")
    if _files(source) != files:
        raise ValueError("Input bundle changed before validation publication")
    _, qualification, _ = read_wand_bundle(staging)
    staging.rename(destination)
    return qualification


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclusion-neighborhood-ms", type=int, choices=[0, 250], default=0
    )
    args = parser.parse_args()
    qualification = augment_bundle(
        args.bundle,
        args.output,
        training_exclusion_margin_s=args.exclusion_neighborhood_ms / 1000,
    )
    print(
        json.dumps(
            dict(status=qualification["status"], reasons=qualification["reasons"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
