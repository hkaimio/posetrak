# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""The daemon records into a session directory, which can be continued and copied."""

from __future__ import annotations

import gc
import shutil
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pytest
from click.testing import CliRunner

uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from pipeline.capture import cli, daemon  # noqa: E402
from pipeline.capture.config import ConfigError, parse_config  # noqa: E402
from pipeline.capture.daemon import session_line, use_directory  # noqa: E402
from posetrak.db import capture_json  # noqa: E402
from posetrak.db.db import SESSION_SCHEMA_VERSION, create_mocap_session, create_registry, create_session  # noqa: E402
from tests.capture.scripted_driver import ScriptedDriver  # noqa: E402
from tests.capture.test_offload_flow import Rig  # noqa: E402

H = {"Authorization": "Bearer t", "X-Client-Id": "phone"}


def _session(path: Path, captures: int = 0) -> Path:
    with closing(create_session(path)) as conn, conn:
        session = create_mocap_session(conn)
        conn.executemany("INSERT INTO captures (id, session_id, capture_number) VALUES (?, ?, ?)",
                         [(f"c{n}", session, n) for n in range(1, captures + 1)])
    return path


def _rows(path: Path, sql: str) -> list:
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql).fetchall()


def test_a_new_directory_gets_a_session_and_the_next_start_continues_it(tmp_path) -> None:
    configured = parse_config({"daemon": {"session_db": "D:/elsewhere/s.db", "offload_dir": "D:/elsewhere/videos",
                                          "wand_output_dir": "D:/elsewhere/wand", "port": 9001}})
    directory = tmp_path / "2026" / "dojo"
    cfg, new = use_directory(configured, directory)
    assert new and cfg.daemon.port == 9001
    assert (cfg.daemon.session_db, cfg.daemon.videos_dir) == (directory / "session.db", directory / "videos")
    assert cfg.daemon.wand_output_dir is None  # beside the session
    assert session_line(cfg, new) == (
        f"new session {directory / 'session.db'} with 0 captures; videos go to {directory / 'videos'}")
    assert {p.name for p in directory.iterdir()} <= {"session.db", "session.db-wal", "session.db-shm"}
    [(session,)] = _rows(directory / "session.db", "SELECT id FROM mocap_sessions")

    with closing(sqlite3.connect(directory / "session.db")) as conn, conn:
        conn.execute("INSERT INTO captures (id, session_id, capture_number) VALUES ('c', ?, 1)", (session,))
    cfg, new = use_directory(configured, directory)
    assert not new and session_line(cfg, new).startswith(f"continuing session {directory / 'session.db'} with 1 capture;")
    assert _rows(directory / "session.db", "SELECT id FROM mocap_sessions") == [(session,)]


def test_a_session_of_another_name_is_found_beside_backups_and_other_files(tmp_path) -> None:
    path = _session(tmp_path / "dojo.db", captures=2)
    shutil.copy(path, tmp_path / "dojo.v112-backup.db")
    shutil.copy(path, tmp_path / "dojo.v112-backup-2.db")
    create_registry(tmp_path / "registry.db").close()
    (tmp_path / "notes.db").write_text("not a database, only named like one")
    cfg, new = use_directory(parse_config({}), tmp_path)
    assert (cfg.daemon.session_db, new) == (path, False) and "with 2 captures" in session_line(cfg)
    assert not (tmp_path / "session.db").exists()


def test_several_sessions_are_named_and_refused(tmp_path) -> None:
    _session(tmp_path / "a.db"), _session(tmp_path / "session.db")
    with pytest.raises(ConfigError, match="has several session databases: a.db, session.db"):
        use_directory(parse_config({}), tmp_path)


@pytest.mark.parametrize("case", ["file", "missing drive", "no write access", "capture folder", "other session.db",
                                  "read-only session", "newer session"])
def test_a_directory_that_cannot_be_used_gives_one_sentence(tmp_path, monkeypatch, case) -> None:
    config, directory = tmp_path / "config.toml", tmp_path / "d"
    config.write_text('[daemon]\ntoken = "t"\n', encoding="utf-8")
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: pytest.fail("the daemon must not start"))
    said = f"{directory} cannot be used"
    if case == "file":
        directory.write_text("x")
        said = "is a file, not a directory"
    elif case in ("missing drive", "no write access"):
        reason = FileNotFoundError(2, "no such drive") if case == "missing drive" else PermissionError(13, "denied")
        monkeypatch.setattr(Path, "mkdir" if case == "missing drive" else "touch",
                            lambda *a, **k: (_ for _ in ()).throw(reason))
        said = f"{directory} cannot be used: {reason.strerror}"
    else:
        directory.mkdir()
        if case == "capture folder":
            (directory / "manifest.json").write_text("{}")
            said = "is the folder of one capture"
        elif case == "other session.db":
            (directory / "session.db").write_text("something else, not empty")
            said = "session.db is not a session database"
        else:
            path = _session(directory / "session.db")
            said = "session.db cannot be used"
            if case == "newer session":
                _rows(path, f"PRAGMA user_version = {SESSION_SCHEMA_VERSION + 1}")
            else:
                path.chmod(0o444)
    result = CliRunner().invoke(cli.main, ["--config", str(config), "serve", str(directory)])
    if case == "read-only session":
        path.chmod(0o666)
    assert result.exit_code == 1 and "Traceback" not in result.output
    assert said in result.output and len(result.output.strip().splitlines()) == 1, result.output


def test_demo_cameras_do_not_record_into_a_directory(tmp_path) -> None:
    result = CliRunner().invoke(cli.main, ["serve", "--demo", "2", str(tmp_path / "d")])
    assert result.exit_code == 2 and not (tmp_path / "d").exists()


class Computer:
    """Starts the daemon by its command, with scripted cameras, and records as a phone does."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        (tmp_path / "rig").mkdir()
        self.rig = Rig(tmp_path / "rig", monkeypatch)
        self.rig.session.close()
        self.config = tmp_path / "config.toml"
        self.elsewhere = tmp_path / "configured"
        self.config.write_text(
            f'[daemon]\ntoken = "t"\nauto_offload = true\nregistry_db = "{self.rig.registry_path.as_posix()}"\n'
            f'session_db = "{(self.elsewhere / "own.db").as_posix()}"\n'
            '[setup.s]\nmode = { "Hero13" = "4K 120 linear" }\n'
            '[[camera]]\nlabel = "cam0"\n[[camera]]\nlabel = "cam1"\n', encoding="utf-8")
        self.takes = 0
        monkeypatch.setattr(daemon, "build_driver", self._driver)
        monkeypatch.setattr(uvicorn, "run", lambda app, **options: setattr(self, "app", app))
        monkeypatch.setattr(cli, "setup_logging", lambda *a, **k: tmp_path / "daemon.log")

    def _driver(self, camera, *_):
        driver = ScriptedDriver(camera.label)
        driver.supports_offload = True
        driver.media = {}
        self.drivers.append(driver)
        return driver

    def start(self, *arguments) -> tuple[TestClient, str]:
        """The daemon's web application and the line that says which session is used."""
        self.drivers = []
        result = CliRunner().invoke(cli.main, ["--config", str(self.config), "serve", *map(str, arguments)])
        assert result.exit_code == 0, result.output
        return TestClient(self.app), result.output.splitlines()[0]

    def take(self, client: TestClient) -> dict:
        """Record a take and wait until its videos are copied; what the phone shows of it."""
        self.takes += 1
        for driver in self.drivers:
            driver.recorded = {f"100GOPRO/GX0100{self.takes:02d}.MP4": f"{driver.label} {self.takes}".encode() * 100}
        client.post("/api/lease", json={}, headers=H)
        assert client.post("/api/capture/arm", headers=H).json()["ready"]
        for command in ("start", "stop"):
            assert client.post(f"/api/capture/{command}", json={}, headers=H).status_code == 200
        end = time.monotonic() + 30
        while client.get("/api/state", headers=H).json()["offload"]["busy"]:
            assert time.monotonic() < end
            time.sleep(0.05)
        newest = client.get("/api/captures", headers=H).json()[0]
        return newest | client.get(f"/api/captures/{newest['id']}", headers=H).json()


def test_three_takes_over_two_starts_and_a_copy_of_the_directory(tmp_path, monkeypatch) -> None:
    computer, directory = Computer(tmp_path, monkeypatch), tmp_path / "dojo"
    client, line = computer.start(directory)
    assert line.startswith(f"new session {directory / 'session.db'} with 0 captures")
    with client:
        for number in (1, 2):
            shown = computer.take(client)
            folder = directory / "videos" / f"capture-00{number}"
            assert (shown["number"], Path(shown["folder"])) == (number, folder)
            assert len(list(folder.rglob("*.MP4"))) == 2 and capture_json.read(folder)["capture"]["id"] == shown["id"]
        assert Path(client.get("/api/state", headers=H).json()["offload"]["destination"]) == directory / "videos"

    client, line = computer.start(directory)
    assert line.startswith(f"continuing session {directory / 'session.db'} with 2 captures")
    with client:
        assert computer.take(client)["number"] == 3
    assert not computer.elsewhere.exists()

    assert not list(directory.rglob("capture.db*"))

    copy = Path(shutil.copytree(directory, tmp_path / "usb" / "dojo"))
    del client, computer.app, computer.drivers
    gc.collect()  # the ended daemon's connection keeps Windows from renaming the directory
    directory = directory.rename(tmp_path / "gone")  # as on another computer
    client, line = computer.start(copy)
    assert line == (f"continuing session {copy / 'session.db'} with 3 captures; videos go to {copy / 'videos'}")
    with client:
        shown = computer.take(client)
        assert (shown["number"], Path(shown["folder"])) == (4, copy / "videos" / "capture-004")
        for capture in client.get("/api/captures", headers=H).json():
            details = client.get(f"/api/captures/{capture['id']}", headers=H).json()
            folder = copy / "videos" / f"capture-00{capture['number']}"
            assert Path(details["folder"]) == folder and [v["state"] for v in details["videos"]] == ["video"] * 2
            assert client.post(f"/api/captures/{capture['id']}/export", headers=H).status_code == 200
            assert (folder / "capture.db").is_file()
    assert _rows(directory / "session.db", "SELECT MAX(capture_number) FROM captures") == [(3,)]
    assert len(list((directory / "videos").iterdir())) == 3


def test_without_a_directory_the_configuration_holds(tmp_path, monkeypatch) -> None:
    computer = Computer(tmp_path, monkeypatch)
    computer.elsewhere.mkdir()
    own = _session(computer.elsewhere / "own.db", captures=1)
    client, line = computer.start()
    assert line == f"continuing session {own} with 1 capture; videos go to {own.parent / 'videos'}"
    with client:
        assert computer.take(client)["number"] == 2
    assert (own.parent / "videos" / "capture-002").is_dir()
