# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Check literal native ledger identity vectors with the compiled C++ serializer."""
import json
from pathlib import Path
import subprocess
import sys

vectors = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["vectors"]
process = subprocess.run([sys.argv[1]], input=json.dumps({"ledger_digests": [v["ledger"] for v in vectors]}),
                         text=True, capture_output=True, check=True)
for vector, actual in zip(vectors, json.loads(process.stdout), strict=True):
    assert actual["canonical_json"].encode().hex() == vector["utf8_hex"], vector["name"]
    assert actual["sha256"] == vector["sha256"], vector["name"]
print(f"{len(vectors)} fixed native ledger byte/hash vectors agree")
