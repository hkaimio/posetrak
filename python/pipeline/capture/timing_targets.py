# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Which beacon or wand the daemon times captures with, and the one each capture was recorded with.

The target is that of the daemon's configuration (``wand_request``) until a person chooses one of those
surveyed for the session (:func:`posetrak.analysis.wand_targets.stored_targets`). A capture is bound to the
target of its START: its timing reads that one, also at a retry after another was chosen or the
configuration changed. A capture recorded without any target takes the present one.

Both are kept in a folder of the daemon's operational state: a copy of each target request that was used,
named by its content, and ``index.json`` with the chosen one and that of each capture. Copies, because the
files they come from can be edited or removed while captures still depend on them.
"""

import hashlib
import json
import logging
from pathlib import Path

from posetrak.analysis.wand_targets import DAEMON_TARGET, describe_target, stored_targets

_log = logging.getLogger(__name__)


def _request(path):
    """The target request in a file, or None when there is none that can be read."""
    try:
        request = json.loads(Path(path).read_text(encoding="utf-8")) if path else None
    except (OSError, ValueError):
        return None
    return request if isinstance(request, dict) and isinstance(request.get("target"), dict) else None


class TimingTargets:
    """The target requests of one session's captures.

    Args:
        database: The session database, beside which the surveyed targets are.
        configured: The request file of the daemon's configuration; None when it has none.
        folder: Where the choice and the copies are kept.
    """

    def __init__(self, database, configured, folder):
        self._database = database
        self.configured = Path(configured) if configured else None
        self._folder = Path(folder)
        self._chosen = None  # name of the copy that is used instead of the configured one
        self._captures = {}  # captures.id -> name of the copy it was recorded with
        try:
            index = json.loads((self._folder / "index.json").read_text(encoding="utf-8"))
            self._chosen, self._captures = index["chosen"], dict(index["captures"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            _log.exception("The chosen timing target cannot be read; the configured one is used")

    @property
    def current(self):
        """The request file for captures that start now; None when there is none."""
        return self._copy(self._chosen) if self._chosen else self.configured

    def of(self, capture):
        """The request file a capture is timed with; None when there is none."""
        return self._copy(self._captures[capture]) if capture in self._captures else self.current

    def bind(self, *captures):
        """Have captures keep the present target; those that have one already are left as they are.

        Raises:
            OSError: If it cannot be written down.
        """
        new = [c for c in captures if c not in self._captures]
        if new and self.current is not None and self.current.is_file():
            name = self._keep(self.current.read_bytes())
            self._save(self._chosen, self._captures | dict.fromkeys(new, name))

    def view(self):
        """The present target as :func:`~posetrak.analysis.wand_targets.describe_target` words it, or None."""
        request = _request(self.current)
        return request and describe_target(self._database, request["target"])

    def choices(self):
        """The targets that can be chosen, the configured one first, each with whether it is ``chosen``."""
        chosen = _request(self.current)
        return [describe_target(self._database, r["target"]) | {
            "chosen": bool(chosen) and r["target"].get("id") == chosen["target"].get("id")} for r in self._known()]

    def choose(self, target_id):
        """Use another target for the captures that start from now on.

        Raises:
            KeyError: If it is not one of :meth:`choices`.
            OSError: If the choice cannot be written down.
        """
        request = next((r for r in self._known() if r["target"].get("id") == target_id), None)
        if request is None:
            raise KeyError(f"beacon or wand {target_id}")
        own = _request(self.configured)
        if own and own["target"].get("id") == target_id:
            self._save(None, self._captures)
        else:
            self._save(self._keep(json.dumps(request, indent=1).encode()), self._captures)

    def _known(self):
        """The requests that can be chosen, one per target id. The surveyed ones run with the configured options."""
        own, chosen = _request(self.configured), _request(self.current)
        options = {k: v for k, v in (own or {}).items() if k == "options"}
        surveyed = [{"target": t, **options} for p, t in stored_targets(self._database) if p.name != DAEMON_TARGET]
        found = {}
        for request in filter(None, (own, chosen, *surveyed)):
            found.setdefault(request["target"].get("id"), request)
        return list(found.values())

    def _copy(self, name):
        return self._folder / f"{name}.json"

    def _keep(self, content):
        """Keep a copy of a request file; returns its name."""
        name = hashlib.sha256(content).hexdigest()
        if not self._copy(name).is_file():
            self._write(self._copy(name), content)
        return name

    def _save(self, chosen, captures):
        self._write(self._folder / "index.json", json.dumps(dict(chosen=chosen, captures=captures), indent=1).encode())
        self._chosen, self._captures = chosen, captures

    def _write(self, path, content):
        self._folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(content)
        temporary.replace(path)
