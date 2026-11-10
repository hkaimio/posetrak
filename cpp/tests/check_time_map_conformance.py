# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Run the native fixture consumer against the same Python golden results."""
import json
from pathlib import Path
import subprocess
import sys


def compare(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            compare(a[key], b[key], path+"/"+key)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, path+f"/{i}")
    elif isinstance(a, float):
        assert abs(a-b) <= 1e-12, (path, a, b)
    else:
        assert a == b, (path, a, b)


if __name__ == "__main__":
    fixture = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    process = subprocess.run([sys.argv[1]], input=json.dumps(fixture["cases"]), capture_output=True, text=True, check=True)
    compare(fixture["expected"], json.loads(process.stdout))
    print(f'{len(fixture["expected"])} native/Python golden queries agree')
