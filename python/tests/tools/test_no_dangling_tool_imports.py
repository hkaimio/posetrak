# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Every ``tools.<module>`` import in the repository names a file that exists, so deleting a
script that something still imports fails here rather than at run time."""
import ast
from pathlib import Path

PYTHON = Path(__file__).resolve().parents[2]


def _exists(module: str) -> bool:
    base = PYTHON / Path(*module.split("."))
    return base.with_suffix(".py").is_file() or base.is_dir()


def test_tool_imports_resolve():
    missing = []
    for path in PYTHON.rglob("*.py"):
        if ".venv" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            else:
                continue
            missing += [f"{path.relative_to(PYTHON)}: {m}" for m in modules
                        if m.split(".")[0] == "tools" and not _exists(m)]
    assert not missing, missing
