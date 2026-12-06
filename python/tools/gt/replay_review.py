# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Acceptance figures of the background refit (``posetrak.markers.fit``) on stored dot decisions.

Three measurements on a copy of a session database and a frozen truth file of the learn range:

``replay``  the decisions in the order they were made, the refit run after each; counts the decisions
            whose proposal on screen differed from the final decision, with fixed proposals and refitted.
``split``   fit on one half of the range, score the proposals of the other half, both ways round.
``flags``   run the refit over all decisions and list which of the given (camera label, tracklet) are
            flagged; counts the tracklets of the score ranges whose proposal changed.

usage: replay_review.py SESSION.db TRIAL DETECTION_RUN PROPOSAL_SET SLOTS.yaml PLACEMENTS.yaml TRUTH.json
       {replay,split,flags} [--slips LABEL:ID ...]
Ids are full ids. Never point it at a session that is in use: the proposals shown are replaced in memory only.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.ui.dot_review import ReviewData  # noqa: E402
from posetrak.markers.evaluate import evaluate, load_frozen, report  # noqa: E402
from posetrak.markers.review import Edit, load_proposals  # noqa: E402

NOT_MARKER = "<"


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("session", "trial", "detection_run", "proposal_set", "slots", "placements", "truth"):
        ap.add_argument(name)
    ap.add_argument("what", choices=("replay", "split", "flags"))
    ap.add_argument("--slips", nargs="*", default=[])
    a = ap.parse_args()
    conn = sqlite3.connect(a.session)
    conn.row_factory = sqlite3.Row
    d = ReviewData(conn, a.trial, a.detection_run, a.slots, a.placements)
    shown0 = dict(d.stored)
    stored = {(p.camera_id, p.tracklet_id): p for p in load_proposals(conn, a.detection_run, a.proposal_set)}
    d.stored = stored
    truth = load_frozen(a.truth)
    final = {(c, t): lab for c, t, _, _, lab in truth}

    def label(k):
        return None if final[k].startswith(NOT_MARKER) else final[k]

    order = sorted((e for es in d.edits.values() for e in es
                    if e.kind in ("assign", "reject") and (e.camera_id, e.tracklet_id) in final), key=lambda e: e.created_at)
    decisions = list(dict.fromkeys((e.camera_id, e.tracklet_id) for e in order))
    rf = d.refitter()
    if a.what == "replay":
        shown, corr, avoided, added = dict(stored), 0, 0, 0
        so_far: dict = {}
        for k in decisions:
            was, now = stored[k].slot, shown[k].slot
            corr += now != label(k)
            avoided += was != label(k) and now == label(k)
            added += was == label(k) and now != label(k)
            so_far[k] = list(d.edits[k])
            shown = {**shown, **rf.run(so_far, [], flags=False, shown=shown).proposals}
        fixed = sum(stored[k].slot != label(k) for k in decisions)
        print(f"decisions {len(decisions)}: corrections fixed {fixed}, refitted {corr} (avoided {avoided}, caused {added})")
    elif a.what == "split":
        lo, hi = min(d.time_of(c, f) for c, _, f, _, _ in truth), max(d.time_of(c, f) for c, _, _, f, _ in truth)
        mid = (lo + hi) / 2
        halves = [(lo, mid), (mid, hi + 1e-6)]

        def part(r):
            out = []
            for c, t, f0, f1, lab in truth:
                fr = [f for f in range(f0, f1 + 1) if r[0] <= d.time_of(c, f) < r[1]]
                if fr:
                    out.append((c, t, fr[0], fr[-1], lab))
            return out

        scores = []
        for fit_half, test_half in (halves, halves[::-1]):
            edits: dict = {}
            for c, t, f0, f1, lab in part(fit_half):
                if not lab.startswith(NOT_MARKER):
                    edits.setdefault((c, t), []).append(Edit(c, t, "assign", lab, f0, f1, "", "", "one"))
            r = rf.run(edits, [], flags=False)
            props = [p for k, p in stored.items() if k not in r.proposals] + list(r.proposals.values())
            out = evaluate(props, part(test_half))
            scores.append(out)
            print(report(out, 5))
        print("mean precision %.1f %% recall %.1f %%" % tuple(50 * sum(x) for x in zip(*[(o["precision"], o["recall"]) for o in scores])))
    else:
        edits = {k: list(d.edits[k]) for k in decisions}
        score = [x for x in d.ranges if x.role == "score"]
        r = rf.run(edits, score, flags=True, shown=shown0)
        labels = {k: v.replace("gopro", "") for k, v in d.labels.items()}
        flagged = {(labels[f.camera_id], f.tracklet_id): f for f in r.flags}
        print("flags", len(r.flags))
        for s in a.slips:
            cam, tid = s.rsplit(":", 1)
            f = flagged.get((cam, int(tid)))
            print(s, "flagged: " + ", ".join(x[0] for x in f.reasons) if f else "not flagged")
        reaching = [k for k in rf.tracklets if d.in_score_range(d.tracklets[k[0]][k[1]], (d.tracklets[k[0]][k[1]].first_frame, d.tracklets[k[0]][k[1]].last_frame))]
        changed = [k for k in reaching if k in r.proposals and r.proposals[k].slot != shown0[k].slot]
        print(f"tracklets in score ranges {len(reaching)}, proposal changed {len(changed)}")


if __name__ == "__main__":
    main()
