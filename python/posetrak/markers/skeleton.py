# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""skeleton.py — the skeleton the tracker reads for a set of marker placements.

The composed skeleton is the base skeleton plus one ``markers:`` entry per placed dot slot, on the
input track of unlabeled points. The base's joints and its other markers are carried through, so the
result still tracks from pose keypoints and also has named dot slots. A marker's normal is written
only where there is one: the tracker treats a marker without as visible from every side.
"""
from __future__ import annotations

import yaml

from posetrak.markers.catalog import check_module_fits_skeleton

_DOTS_TRACK_ID = "dots"
_DOTS_TRACK_TYPE = "unlabeled_points"


def compose_skeleton(base_yaml: str, markers: list[dict], *, replace_dots: bool = False) -> str:
    """The base skeleton with *markers* (``name``, ``parent_joint``, ``offset`` and maybe
    ``normal``) as dot slots, as YAML text.

    With *replace_dots*, as for a rigid object, the base's own dot markers are left out first.

    Raises
    ------
    MarkerSetError
        If *markers* name joints the skeleton does not have.
    ValueError
        If the base already has a marker of one of the names.
    """
    check_module_fits_skeleton({"module": "placements", "markers": markers}, base_yaml)
    skeleton = yaml.safe_load(base_yaml)
    tracks = skeleton.setdefault("input_tracks", [])
    dot_tracks = [t["id"] for t in tracks if t.get("type") == _DOTS_TRACK_TYPE]
    if not dot_tracks:
        tracks.append({"id": _DOTS_TRACK_ID, "type": _DOTS_TRACK_TYPE})
        dot_tracks = [_DOTS_TRACK_ID]
    found = skeleton.get("markers") or []
    if replace_dots:
        found = [m for m in found if m.get("track") not in dot_tracks]
    skeleton["markers"] = found
    existing = {m["name"] for m in found}
    for m in markers:
        if m["name"] in existing:
            raise ValueError(f"base skeleton already has a marker named '{m['name']}' -- "
                             "refusing to silently shadow it")
        entry = {"name": m["name"], "parent": m["parent_joint"], "offset": list(m["offset"])}
        if m.get("normal"):          # a marker close to its bone's axis has no outward direction
            entry["normal"] = list(m["normal"])
        entry.update({"track": dot_tracks[0], "landmark": m["name"]})
        found.append(entry)
    return yaml.safe_dump(skeleton, sort_keys=False)
