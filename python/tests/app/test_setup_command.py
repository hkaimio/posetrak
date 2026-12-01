# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""The ``posetrak-setup`` command."""
import sys
import tomllib
from pathlib import Path

import pytest

from app.ui import main as ui_main


def test_command_points_at_the_main_application():
    project = tomllib.loads(
        (Path(__file__).parents[3] / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["posetrak-setup"] == "app.ui.main:setup_main"


@pytest.mark.parametrize("args", [[], ["session.db"], ["--registry", "r.db", "session.db"]])
def test_starts_the_application_with_the_same_arguments(monkeypatch, args):
    seen = []
    monkeypatch.setattr(sys, "argv", ["posetrak-setup", *args])
    monkeypatch.setattr(ui_main, "main", lambda: seen.append(sys.argv[1:]) or 0)
    assert ui_main.setup_main() == 0
    assert seen == [args]


@pytest.mark.parametrize("args", [["a.db", "b.db"], ["--registry"], ["-x"]])
def test_refuses_other_arguments_with_a_message(monkeypatch, capsys, args):
    monkeypatch.setattr(sys, "argv", ["posetrak-setup", *args])
    monkeypatch.setattr(ui_main, "main", lambda: pytest.fail("the application started"))
    with pytest.raises(SystemExit) as stop:
        ui_main.setup_main()
    assert stop.value.code != 0
    assert "error:" in capsys.readouterr().err
