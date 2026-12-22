# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The commands that start the capture daemon and open its port, without a server or a firewall."""

from __future__ import annotations

import subprocess

import pytest
from click.testing import CliRunner

uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from pipeline.capture import cli  # noqa: E402


def test_run_serves_the_web_ui_at_the_address_it_prints(tmp_path, monkeypatch):
    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: served.update(options, app=app))
    monkeypatch.setattr(cli, "setup_logging", lambda *a, **k: tmp_path / "daemon.log")
    result = CliRunner().invoke(cli.main, ["--config", str(tmp_path / "none.toml"), "run", "--demo", "2",
                                           "--host", "127.0.0.1", "--port", "8123"])
    assert result.exit_code == 0, result.output
    assert (served["host"], served["port"]) == ("127.0.0.1", 8123)
    url = next(line.split()[-1] for line in result.output.splitlines() if line.startswith("web UI:"))
    assert url.startswith("http://127.0.0.1:8123/")
    client = TestClient(served["app"])  # not entered: the daemon behind the page is not started
    assert client.get(url.removeprefix("http://127.0.0.1:8123")).status_code == 200


def test_run_refuses_a_missing_configuration(tmp_path):
    result = CliRunner().invoke(cli.main, ["--config", str(tmp_path / "none.toml"), "run"])
    assert result.exit_code == 1 and "Error" in result.output


def test_firewall_rule_shows_the_command_for_the_configured_port_and_runs_nothing(tmp_path, monkeypatch):
    config = tmp_path / "capture.toml"
    assert CliRunner().invoke(cli.main, ["--config", str(config), "init-config"]).exit_code == 0
    config.write_text(config.read_text(encoding="utf-8").replace("port = 8765", "port = 9001"), encoding="utf-8")
    port = cli.load_config(config).daemon.port
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))
    result = CliRunner().invoke(cli.main, ["--config", str(config), "firewall-rule"])
    assert result.exit_code == 0, result.output
    assert "netsh advfirewall firewall add rule" in result.output and f"localport={port}" in result.output
