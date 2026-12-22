# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Runs the web UI's tests with Node, when Node is installed.

The client state is tested on its own; the page itself is driven in a headless Chromium-based browser
(``$POSETRAK_TEST_BROWSER``, else the installed Edge or Chrome) against the daemon with scripted cameras.
"""

from __future__ import annotations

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


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.skipif(find_browser() is None, reason="no Chromium-based browser")
def test_page_in_a_browser(tmp_path: Path) -> None:
    """One-tap start, the stop question, the bookmark list and the timing advice on a phone-sized page."""
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from tests.capture.test_api import TOKEN, make_app

    app, _ = make_app(tmp_path, web_dir=WEB_DIR)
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
            ["node", str(WEB_TESTS / "page.browser.mjs"), find_browser(),
             f"http://127.0.0.1:{port}/#token={TOKEN}", str(tmp_path / "profile")],
            capture_output=True, text=True, encoding="utf-8", timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    finally:
        server.should_exit = True
        thread.join(10)
