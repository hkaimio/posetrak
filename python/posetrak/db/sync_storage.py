# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Versioned normalized timing bodies and explicit prototype conversion."""

import json

from posetrak.sync.values import SyncLoadError

MODEL_BODY = "posetrak.sync-model-body.v1"
INTERVAL_BODY = "posetrak.sync-interval-body.v2"
MODEL_COLUMNS = ("id", "pts_segment")
INTERVAL_COLUMNS = ("first_frame", "end_frame", "model_id", "support_kind")


def _error(message):
    return SyncLoadError(message, code="invalid_storage_encoding", path="$.storage")


def _object(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise _error(f"Duplicate stored key {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise _error(f"Nonfinite value {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)
    except (ValueError, TypeError) as error:
        if isinstance(error, SyncLoadError):
            raise
        raise _error("Corrupt timing payload") from error
    if not isinstance(value, dict):
        raise _error("Timing payload must be an object")
    return value


def encode_model(model):
    return {
        "schema": MODEL_BODY,
        "body": {k: v for k, v in model.items() if k not in MODEL_COLUMNS},
    }


def encode_interval(interval):
    return {
        "schema": INTERVAL_BODY,
        "body": {k: v for k, v in interval.items() if k not in INTERVAL_COLUMNS},
        "model_reference_present": "model_id" in interval,
    }


def _decode(text, schema, columns, values, *, legacy):
    envelope = _object(text)
    if "schema" not in envelope and legacy:
        for key, value in zip(columns, values):
            # model_id alone is optional in the wire record.
            if key not in envelope and key != "model_id":
                raise _error(f"Missing legacy field {key}")
            if envelope.get(key) != value:
                raise _error(f"Legacy JSON/column disagreement for {key}")
        return envelope
    expected = {"schema", "body"}
    if schema == INTERVAL_BODY:
        expected.add("model_reference_present")
    if set(envelope) != expected or envelope.get("schema") != schema:
        raise _error("Unsupported timing body envelope; explicit conversion required")
    body = envelope["body"]
    if not isinstance(body, dict) or set(body) & set(columns):
        raise _error("Timing body repeats authoritative SQL fields")
    result = dict(body)
    for key, value in zip(columns, values):
        if key == "model_id":
            present = envelope["model_reference_present"]
            if type(present) is not bool or (not present and value is not None):
                raise _error("Invalid model-reference presence")
            if not present:
                continue
        result[key] = value
    return result


def decode_model(text, model_id, domain, *, legacy=False):
    return _decode(text, MODEL_BODY, MODEL_COLUMNS, (model_id, domain), legacy=legacy)


def decode_interval(text, first, end, model_id, support, *, legacy=False):
    return _decode(
        text,
        INTERVAL_BODY,
        INTERVAL_COLUMNS,
        (first, end, model_id, support),
        legacy=legacy,
    )


def _convert_bodies(connection):
    """Validate before any updates; the caller owns the transaction."""
    from .time_maps import _load_policy_payload, encoded

    if not connection.in_transaction:
        raise RuntimeError("Timing conversion requires an owned transaction")
    configs = [
        r[0] for r in connection.execute("SELECT sync_config_id FROM sync_map_policies")
    ]
    before = {
        key: _load_policy_payload(connection, key, _legacy_bodies=True).document
        for key in configs
    }
    updates = []
    for row in connection.execute(
        "SELECT rowid,model_id,pts_segment,payload_json FROM sync_clock_models"
    ):
        model = decode_model(row[3], row[1], row[2], legacy=True)
        updates.append(("sync_clock_models", encoded(encode_model(model)), row[0]))
    for row in connection.execute(
        "SELECT rowid,first_frame,end_frame,model_id,support,payload_json FROM sync_time_intervals"
    ):
        interval = decode_interval(row[5], *row[1:5], legacy=True)
        updates.append(
            ("sync_time_intervals", encoded(encode_interval(interval)), row[0])
        )
    for table, payload, rowid in updates:
        connection.execute(
            f"UPDATE {table} SET payload_json=? WHERE rowid=?", (payload, rowid)
        )
    for key, document in before.items():
        if _load_policy_payload(connection, key).document != document:
            raise _error("Conversion changed the hydrated wire map")


def convert_policy_bodies(connection):
    """Explicit conversion of disposable, unpublished schema-75 prototypes.

    An owner transaction or a caller-preserving savepoint covers validation,
    writes and hydration. Opening a schema-75 database never invokes this.
    """
    if connection.execute("PRAGMA user_version").fetchone()[0] != 75:
        raise _error("Prototype conversion requires the policy schema")
    nested = connection.in_transaction
    connection.execute(
        "SAVEPOINT convert_policy_bodies" if nested else "BEGIN IMMEDIATE"
    )
    try:
        _convert_bodies(connection)
        connection.execute("RELEASE convert_policy_bodies" if nested else "COMMIT")
    except BaseException:
        if nested:
            connection.execute("ROLLBACK TO convert_policy_bodies")
            connection.execute("RELEASE convert_policy_bodies")
        else:
            connection.rollback()
        raise
