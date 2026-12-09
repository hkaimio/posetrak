# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""explain.py — the explanation topics of a tracking run.

A run records the tables that explain its decisions only for the topics its tracker config
(``tracker_configs.explain``) names; the tables are large, so none is written by default. A topic is
one entry of :data:`TOPICS`: its name, the table the tracker writes and the reader that shows it.
The tracker has the same list (``cpp/include/posetrak/core/explain.hpp``) and refuses an unknown
topic before tracking.

Adding a topic: register it here and in ``explain.hpp``, write its table in the tracker under the
topic's switch, and make its reader say :func:`not_recorded` for a run that has no rows.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExplainTopic:
    name: str
    table: str    # table the tracker writes for the topic
    reader: str   # module that reads the table back for display
    summary: str


TOPICS: dict[str, ExplainTopic] = {t.name: t for t in (
    ExplainTopic("dots", "tracking_dot_outcomes", "posetrak.markers.dot_outcomes",
                 "what the dot assignment did with each dot candidate"),
)}


def parse_explain(text: str | None) -> str | None:
    """The canonical comma list for a ``--explain`` value (``all`` expanded, sorted, no repeats);
    None for no topics. Raises ValueError naming the known topics for an unknown one."""
    names = {n.strip() for n in (text or "").split(",") if n.strip()}
    if "all" in names:
        names = (names - {"all"}) | set(TOPICS)
    unknown = sorted(names - set(TOPICS))
    if unknown:
        raise ValueError(f"unknown explain topic {', '.join(unknown)}; known topics: all, {', '.join(TOPICS)}")
    return ",".join(sorted(names)) or None


def not_recorded(topic: str) -> str:
    """What a reader says for a run that has no rows of *topic*."""
    return f"not recorded; run with --explain {topic}"
