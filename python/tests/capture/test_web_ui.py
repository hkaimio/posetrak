# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Runs the web UI's tests with Node, when Node is installed.

The client state is tested on its own; the page itself is driven in a headless Chromium-based browser
(``$POSETRAK_TEST_BROWSER``, else the installed Edge or Chrome) against the daemon with scripted cameras.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

WEB_TESTS = Path(__file__).parent / "web"
WEB_DIR = Path(__file__).parents[2] / "pipeline" / "capture" / "web"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_client_store() -> None:
    test_files = sorted(WEB_TESTS.glob("*.test.mjs"))
    assert test_files, "No web client tests found"
    result = subprocess.run(
        ["node", "--test", *(str(path) for path in test_files)],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_ui_files_are_present() -> None:
    for name in ("index.html", "app.js", "store.js", "style.css", "vendor/htm-preact-standalone.js"):
        assert (WEB_DIR / name).is_file(), name


def find_browser() -> str | None:
    """Path of a Chromium-based browser, or None."""
    if chosen := os.environ.get("POSETRAK_TEST_BROWSER"):
        return chosen
    for name in ("msedge", "chromium", "chromium-browser", "google-chrome", "chrome"):
        if found := shutil.which(name):
            return found
    for root in filter(None, (os.environ.get(v) for v in ("ProgramFiles", "ProgramFiles(x86)"))):
        for tail in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            if (path := Path(root) / tail).is_file():
                return str(path)
    return None


def _scripted_app(tmp_path: Path):
    """The daemon with three scripted cameras whose videos are copied, and a route that sets the cameras."""
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from pipeline.capture.api import create_app
    from pipeline.capture.daemon import demo_registrar
    from pipeline.capture.service import CameraSlot, CaptureController
    from posetrak.db.db import create_mocap_session, create_session
    from tests.capture.scripted_driver import ScriptedDriver
    from tests.capture.test_api import TOKEN

    drivers = {f"cam{i}": ScriptedDriver(f"cam{i}") for i in range(3)}
    for driver in drivers.values():
        driver.supports_offload = True
        driver.recorded = {"100GOPRO/GX010001.MP4": b"clip"}

    def factory() -> CaptureController:
        session = create_session(tmp_path / "s.db")
        return CaptureController(
            [CameraSlot(label, f"inst-{label}", d) for label, d in drivers.items()], session,
            create_mocap_session(session, location="test"), command_timeout_s=2.0, offload_dir=tmp_path / "videos",
            auto_offload=True, offload_registrar=demo_registrar)

    async def set_camera(request: Request) -> JSONResponse:
        driver, body = drivers[request.path_params["label"]], await request.json()
        if "on" in body:
            driver.switch(body["on"])
        if "recording" in body:
            driver.push_status(recording=body["recording"])
        driver.download_delay_s = body.get("delay", driver.download_delay_s)
        return JSONResponse({})

    surveyed = tmp_path / "s.wand-targets"
    surveyed.mkdir()
    name = "beacon-58-59-20261221-081807"
    (surveyed / f"{name}.json").write_text(json.dumps({
        "schema": "sync-device.wand-target.v1", "id": name, "static": True, "markers": [{"id": 58}, {"id": 59}]}))
    (surveyed / f"{name}.survey-report.json").write_text(json.dumps({
        "banks": [{"max_residual_pitch": 0.14}, {"max_residual_pitch": 0.06}]}))

    app = create_app(factory, TOKEN, web_dir=WEB_DIR)
    app.router.routes.insert(0, Route("/test/camera/{label}", set_camera, methods=["POST"]))
    return app, TOKEN


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.skipif(find_browser() is None, reason="no Chromium-based browser")
@pytest.mark.parametrize("script", ["take", "captures"])
def test_page_in_a_browser(script: str, tmp_path: Path) -> None:
    """The screens on a phone, for every state of the cameras and of the captures; see the script."""
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")

    app, token = _scripted_app(tmp_path)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.05)
        result = subprocess.run(
            ["node", str(WEB_TESTS / f"{script}.browser.mjs"), find_browser(),
             f"http://127.0.0.1:{port}/#token={token}", str(tmp_path / "profile")],
            capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.should_exit = True
        thread.join(10)
