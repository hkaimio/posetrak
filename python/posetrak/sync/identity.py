# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Byte-stable identities for native frame indexes."""
import hashlib
import json


def frame_ledger_bytes(ledger):
    identity = {key: value for key, value in ledger.items() if key != "id"}
    identity["translations"] = []
    return json.dumps(identity, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def frame_ledger_id(ledger):
    return hashlib.sha256(frame_ledger_bytes(ledger)).hexdigest()
