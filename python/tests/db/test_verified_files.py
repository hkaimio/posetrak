# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""When a file is read again for its hash, and when this computer's note of it holds."""

import hashlib
import itertools
import logging
import os
from pathlib import Path
import sqlite3
import tempfile

import pytest

from posetrak.analysis.native_source import NativeSourceError, source_hash
from posetrak.db import video_hashes
from posetrak.db.video_hashes import FileChanged, hash_file, verified_files_path, verified_sha256

CONTENT, OTHER = b"video bytes " * 1000, b"VIDEO BYTES " * 1000
SHA, OTHER_SHA = hashlib.sha256(CONTENT).hexdigest(), hashlib.sha256(OTHER).hexdigest()


@pytest.fixture()
def video(tmp_path):
    path = tmp_path / "cam.mp4"
    path.write_bytes(CONTENT)
    os.utime(path, ns=(10**18, 10**18))
    return path


@pytest.fixture()
def reads(monkeypatch):
    """The files read in full."""
    seen = []

    def counting(path, *args, **kwargs):
        seen.append(path)
        return hash_file(path, *args, **kwargs)

    monkeypatch.setattr(video_hashes, "hash_file", counting)
    return seen


def notes():
    if not verified_files_path().is_file():
        return []
    with sqlite3.connect(verified_files_path()) as store:
        return [row[0] for row in store.execute("SELECT sha256 FROM verified_files")]


def rewrite_keeping_state(path, content):
    stat = path.stat()
    path.write_bytes(content)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_an_unchanged_file_is_read_once(video, reads):
    assert verified_sha256(video, SHA) == SHA
    assert verified_sha256(video, SHA) == SHA
    assert verified_sha256(video) == SHA
    assert len(reads) == 1 and notes() == [SHA]


def test_a_hash_computed_by_reading_the_file_is_noted(video, reads):
    hash_file(video)
    assert verified_sha256(video, SHA) == SHA and not reads


@pytest.mark.parametrize("change", ["size", "time", "identity", "path"])
def test_another_state_is_read_again(video, reads, change):
    verified_sha256(video, SHA)
    if change == "size":
        rewrite_keeping_state(video, OTHER + b"x")
    elif change == "time":
        video.write_bytes(OTHER)
    elif change == "identity":
        new = video.with_name("new")
        new.write_bytes(OTHER)
        os.utime(new, ns=(10**18, 10**18))
        new.replace(video)
    else:
        video = video.rename(video.with_name("moved.mp4"))
    assert verified_sha256(video, SHA) == (SHA if change == "path" else
                                           hashlib.sha256(video.read_bytes()).hexdigest())
    assert len(reads) == 2


def test_a_wrong_hash_is_never_noted(video, reads):
    for _ in range(2):
        assert verified_sha256(video, OTHER_SHA) == SHA != OTHER_SHA
    assert len(reads) == 2 and notes() == []


def test_another_expected_hash_keeps_a_true_note(video, reads):
    verified_sha256(video, SHA)
    assert verified_sha256(video, OTHER_SHA) == SHA
    assert len(reads) == 2 and notes() == [SHA]


@pytest.mark.parametrize("how", ["argument", "environment"])
def test_a_full_check_reads_and_withdraws_a_wrong_note(video, monkeypatch, how):
    verified_sha256(video, SHA)
    rewrite_keeping_state(video, OTHER)
    assert verified_sha256(video, SHA) == SHA  # the trust the note gives
    if how == "environment":
        monkeypatch.setenv("POSETRAK_FULL_HASH", "1")
    assert verified_sha256(video, SHA, full=how == "argument") == OTHER_SHA
    monkeypatch.delenv("POSETRAK_FULL_HASH", raising=False)
    assert notes() == [] and verified_sha256(video, SHA) == OTHER_SHA


def test_a_file_changed_while_read_is_refused_and_not_noted(video):
    with pytest.raises(FileChanged):
        hash_file(video, progress=lambda *p: video.write_bytes(OTHER + b"x"))
    assert notes() == []
    times = itertools.count(1)
    with pytest.raises(NativeSourceError) as caught:
        source_hash(video, lambda: os.utime(video, ns=(1, 1000 * next(times))) and False)
    assert caught.value.code == "source_mismatch" and notes() == []


def test_a_note_of_another_computer_is_not_used(video, reads, monkeypatch):
    verified_sha256(video, SHA)
    monkeypatch.setattr(video_hashes.platform, "node", lambda: "another-computer")
    assert verified_sha256(video, SHA) == SHA and len(reads) == 2


def test_cancelling_also_stops_a_check_that_would_not_read(video):
    verified_sha256(video, SHA)
    with pytest.raises(InterruptedError):
        verified_sha256(video, SHA, lambda: True)


@pytest.mark.parametrize("damage", [
    lambda store: store.write_bytes(b"not a database" * 100),
    lambda store: store.mkdir(),
], ids=["damaged", "unwritable"])
def test_an_unusable_store_means_a_full_read_and_one_warning(
        video, reads, monkeypatch, caplog, damage):
    monkeypatch.setattr(video_hashes, "_store_failure_logged", False)
    damage(verified_files_path())
    with caplog.at_level(logging.WARNING, logger=video_hashes.__name__):
        for _ in range(3):
            assert verified_sha256(video, SHA) == SHA
    assert len(reads) == 3 and len(caplog.records) == 1


def test_the_store_is_beside_the_registry(monkeypatch, tmp_path):
    monkeypatch.delenv("POSETRAK_VERIFIED_FILES")
    monkeypatch.setenv("POSETRAK_REGISTRY", str(tmp_path / "registry.db"))
    assert verified_files_path() == tmp_path / "verified-files.db"
    monkeypatch.delenv("POSETRAK_REGISTRY")
    assert verified_files_path() == Path.home() / ".posetrak" / "verified-files.db"


def test_the_test_suite_never_uses_the_users_store(video, monkeypatch):
    monkeypatch.delenv("POSETRAK_REGISTRY", raising=False)
    assert verified_files_path().is_relative_to(tempfile.gettempdir())
    assert not verified_files_path().is_relative_to(Path.home() / ".posetrak")
    verified_sha256(video)
    assert notes() == [SHA]


def test_two_threads_checking_one_file_read_it_once(video, reads, monkeypatch):
    import threading
    import time

    real = video_hashes.hash_file

    def slow(path, *args, **kwargs):
        time.sleep(0.2)             # the second caller arrives while the first is still reading
        return real(path, *args, **kwargs)

    monkeypatch.setattr(video_hashes, "hash_file", slow)
    results = []
    threads = [threading.Thread(target=lambda: results.append(verified_sha256(video, SHA))) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [SHA] * 3 and len(reads) == 1
