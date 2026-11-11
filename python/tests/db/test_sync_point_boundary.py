# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Literal-SQL guard, not a SQL parser.

Checks Python constants/f-strings and ordinary/adjacent/raw native literals.
Cannot prove fully dynamic SQL, macro-generated queries or external builders.
Known migration and transfer helpers remain explicit exceptions.
Camera reassignment is write-only after policy refusal, with no read exception.
"""

import ast
from pathlib import Path
import re
import warnings
import pytest

ROOT = Path(__file__).resolve().parents[3]
ALLOWED_PYTHON_READS = {
    ("python/posetrak/db/sync_repository.py", "_legacy"),
    ("python/posetrak/db/db.py", "_migrate_session_v1_to_v2"),
    ("python/posetrak/db/trial_export.py", "_copy_by_ids"),
    ("python/posetrak/db/trial_export.py", "_copy_where"),
    ("python/posetrak/db/trial_export.py", "_execute_plan"),
    ("python/posetrak/db/trial_export.py", "_snapshot_rows"),
}
ALLOWED_NATIVE_READS = {"cpp/src/db/sync_repository.cpp"}


def anchor_read(sql):
    for match in re.finditer(r'\b(?:FROM|JOIN)\s+["`\[]?sync_points\b', sql, re.I):
        prefix = sql[: match.start()].rsplit(";", 1)[-1]
        if re.search(r"\bSELECT\b", prefix, re.I):
            return True
    return False


def native_literals(source):
    for match in re.finditer(r'R"([^ ()\\\t\r\n]{0,16})\((.*?)\)\1"', source, re.S):
        yield match.group(2)
    source = re.sub(r'"\s*"', "", source)
    for match in re.finditer(r'"(?:\\.|[^"\\])*"', source):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                value = ast.literal_eval(match.group())
            yield value
        except (SyntaxError, ValueError):
            continue


def violations(path, source):
    if path.endswith(".py"):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return [
                (path, 0) for literal in native_literals(source) if anchor_read(literal)
            ]
        functions = [
            n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        failures = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                sql = node.value
            elif isinstance(node, ast.JoinedStr):
                sql = "".join(
                    part.value
                    if isinstance(part, ast.Constant) and isinstance(part.value, str)
                    else "?"
                    for part in node.values
                )
            else:
                continue
            if not anchor_read(sql):
                continue
            owners = [f for f in functions if f.lineno <= node.lineno <= f.end_lineno]
            owner = (
                min(owners, key=lambda f: f.end_lineno - f.lineno).name
                if owners
                else None
            )
            if (path, owner) not in ALLOWED_PYTHON_READS:
                failures.append((path, node.lineno))
        return failures
    if path.endswith((".cpp", ".hpp")):
        if path in ALLOWED_NATIVE_READS:
            return []
        return [
            (path, 0) for literal in native_literals(source) if anchor_read(literal)
        ]
    if path.endswith(".sql"):
        if "/migrations/" in path:
            return []
        return [(path, 0)] if anchor_read(source) else []
    return []


def test_no_raw_anchor_read_bypasses_repository():
    failures = []
    for folder in (ROOT / "python", ROOT / "cpp/src", ROOT / "cpp/include"):
        for file in folder.rglob("*"):
            if not file.is_file() or file.suffix not in (".py", ".cpp", ".hpp", ".sql"):
                continue
            path = file.relative_to(ROOT).as_posix()
            if "/tests/" in path:
                continue
            failures.extend(violations(path, file.read_text(encoding="utf-8-sig")))
    assert not failures, failures


@pytest.mark.parametrize(
    "path,source",
    [
        (
            "python/app/pose/main.py",
            'def reader():\n    db.execute("SELECT * FROM sync_points")\n',
        ),
        (
            "python/posetrak/db/import_sync_json.py",
            'def writer():\n    db.execute("SELECT * FROM sync_points")\n',
        ),
        (
            "python/app/pose/main.py",
            'def reader():\n    db.execute("SELECT * " "FROM sync_points")\n',
        ),
        ("cpp/src/io/camera_loader.cpp", 'auto sql = "SELECT * " "FROM sync_points";'),
        (
            "python/posetrak/db/reassign_camera.py",
            'def writer():\n    db.execute("SELECT * FROM sync_points")\n',
        ),
        (
            "python/posetrak/db/import_sync_json.py",
            'def writer():\n    db.execute("DELETE FROM x WHERE id IN (SELECT id FROM sync_points)")\n',
        ),
    ],
)
def test_injected_anchor_reads_are_rejected(path, source):
    assert violations(path, source)


@pytest.mark.parametrize(
    "path,source",
    [
        (
            "python/posetrak/db/sync_repository.py",
            'def _legacy():\n    db.execute("SELECT * FROM sync_points")\n',
        ),
        (
            "python/posetrak/db/db.py",
            'def _migrate_session_v1_to_v2():\n    db.execute("INSERT INTO x SELECT * FROM sync_points")\n',
        ),
        (
            "python/posetrak/db/import_sync_json.py",
            'def writer():\n    db.execute("DELETE FROM sync_points WHERE id IN (SELECT id FROM sync_configs)")\n',
        ),
        ("cpp/src/db/sync_repository.cpp", 'auto sql = "SELECT * FROM sync_points";'),
    ],
)
def test_repository_and_documented_operations_are_allowed(path, source):
    assert violations(path, source) == []
