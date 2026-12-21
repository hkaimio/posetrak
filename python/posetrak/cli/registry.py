# SPDX-FileCopyrightText: 2026 Harri Kaimio
#
# SPDX-License-Identifier: Apache-2.0

"""Registry, camera-model, camera-mode, camera, and calib commands."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import sys
from pathlib import Path

import click

from posetrak.db.db import (
    REGISTRY_SCHEMA_VERSION,
    create_camera_instance,
    create_camera_model,
    create_camera_mode,
    update_camera_mode,
    create_registry,
    get_project_root,
    get_schema_version,
    list_camera_instances,
    list_camera_models,
    list_camera_modes,
    current_id,
    matching_ids,
    open_registry,
    resolve_id_prefix,
    set_project_root,
)
from posetrak.db.import_calib_toml import import_calib_toml
from posetrak.db.import_calib_h5 import import_calib_h5

from posetrak.db.intrinsics import resolve_intrinsics
from posetrak.cli._output import abbrev_id, print_record, print_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_registry(path: str) -> sqlite3.Connection:
    """Open registry or exit with a clear error."""
    try:
        return open_registry(Path(path))
    except (FileNotFoundError, ValueError) as exc:
        raise click.ClickException(f"Error opening registry: {exc}") from exc


def _open_source(obj: dict) -> tuple[sqlite3.Connection, str]:
    """Return (conn, label) — session DB if --session is set, else registry."""
    session = obj.get("session")
    if session:
        from posetrak.db.db import open_session
        try:
            return open_session(Path(session)), "session"
        except (FileNotFoundError, ValueError, sqlite3.DatabaseError) as exc:
            raise click.ClickException(f"Error opening session: {exc}") from exc
    return _open_registry(obj["registry"]), "registry"


def _import_table(
    src: sqlite3.Connection,
    dst: sqlite3.Connection,
    table: str,
    *,
    dry_run: bool,
) -> tuple[int, int]:
    """Copy rows from src table into dst using INSERT OR IGNORE.

    Returns (imported, skipped) counts.  Columns present in src but absent
    from dst are silently dropped so schema-version differences don't abort
    the whole import. A row that dst has merged into another counts as skipped,
    and a new row that refers to such a row refers to the kept one.
    """
    from posetrak.db.registry_items import follow_references

    try:
        src_rows = src.execute(f"SELECT * FROM {table}").fetchall()  # noqa: S608
    except sqlite3.DatabaseError as exc:
        raise click.ClickException(f"Cannot read {table} from session: {exc}") from exc

    if not src_rows:
        return 0, 0

    src_cols = list(src_rows[0].keys())
    dst_cols = {row[1] for row in dst.execute(f"PRAGMA table_info({table})")}
    use_cols = [c for c in src_cols if c in dst_cols]

    placeholders = ", ".join("?" for _ in use_cols)
    col_names = ", ".join(use_cols)
    insert_sql = f"INSERT OR IGNORE INTO {table} ({col_names}) VALUES ({placeholders})"  # noqa: S608

    imported = skipped = 0
    existing_ids = {r[0] for r in dst.execute(f"SELECT id FROM {table}")}  # noqa: S608
    for row in src_rows:
        if current_id(dst, table, row["id"]) in existing_ids:
            skipped += 1
            continue
        if not dry_run:
            dst.execute(insert_sql, tuple(follow_references(dst, table, {c: row[c] for c in use_cols}).values()))
        imported += 1
    return imported, skipped


def _resolve(conn: sqlite3.Connection, table: str, prefix: str | None) -> str | None:
    """Resolve a UUID prefix; returns None if prefix is None."""
    if prefix is None:
        return None
    try:
        return resolve_id_prefix(conn, table, prefix)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


def _parse_camera_modes(values: tuple[str, ...]) -> str | dict[str, str]:
    """Parse --camera-mode values into a homogeneous UUID or per-camera dict."""
    values = list(values)
    if len(values) == 1 and "=" not in values[0]:
        return values[0]

    result: dict[str, str] = {}
    for v in values:
        if "=" not in v:
            raise click.UsageError(
                f"--camera-mode value {v!r} is ambiguous — "
                "mix of plain UUID and cam=UUID is not allowed. "
                "Use either a single UUID or one 'camN=UUID' per camera."
            )
        key, _, uuid = v.partition("=")
        if not key or not uuid:
            raise click.UsageError(f"Malformed --camera-mode value: {v!r}")
        result[key] = uuid
    return result


def _parse_camera_instances(
    values: tuple[str, ...] | None,
) -> str | dict[str, str] | None:
    """Parse --camera-instance values into homogeneous UUID, per-camera dict, or None."""
    if not values:
        return None
    values = list(values)
    if len(values) == 1 and "=" not in values[0]:
        return values[0]
    result: dict[str, str] = {}
    for v in values:
        if "=" not in v:
            raise click.UsageError(f"--camera-instance value {v!r} is ambiguous.")
        key, _, uuid = v.partition("=")
        if not key or not uuid:
            raise click.UsageError(f"Malformed --camera-instance value: {v!r}")
        result[key] = uuid
    return result


# ---------------------------------------------------------------------------
# registry group
# ---------------------------------------------------------------------------


@click.group("registry")
def registry_group() -> None:
    """Manage the registry database."""


@registry_group.command("init")
@click.pass_obj
def registry_init(obj: dict) -> None:
    """Create a new registry database."""
    path = Path(obj["registry"])
    try:
        conn = create_registry(path)
        conn.close()
    except FileExistsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Registry created: {path}")


@registry_group.command("info")
@click.pass_obj
def registry_info(obj: dict) -> None:
    """Print registry schema version and settings."""
    registry = _open_registry(obj["registry"])
    try:
        version = get_schema_version(registry)
        project_root = get_project_root(registry)
        n_models = registry.execute("SELECT COUNT(*) FROM camera_models").fetchone()[0]
        n_modes = registry.execute("SELECT COUNT(*) FROM camera_modes").fetchone()[0]
        n_intrinsics = registry.execute(
            "SELECT COUNT(*) FROM intrinsics_calibrations"
        ).fetchone()[0]
    finally:
        registry.close()

    if obj["json_mode"]:
        print_record(
            {
                "registry": obj["registry"],
                "schema_version": version,
                "expected_schema_version": REGISTRY_SCHEMA_VERSION,
                "project_root": str(project_root) if project_root else None,
                "camera_models": n_models,
                "camera_modes": n_modes,
                "intrinsics": n_intrinsics,
            },
            json_mode=True,
        )
    else:
        click.echo(f"Registry: {obj['registry']}")
        click.echo(f"  schema version : {version} (expected {REGISTRY_SCHEMA_VERSION})")
        click.echo(f"  project_root   : {project_root}")
        click.echo(f"  camera models  : {n_models}")
        click.echo(f"  camera modes   : {n_modes}")
        click.echo(f"  intrinsics     : {n_intrinsics}")


def _items_errors(function):
    """Show a :class:`RegistryItemsError` of a command as its error message."""
    import functools

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        from posetrak.db.registry_items import RegistryItemsError

        try:
            return function(*args, **kwargs)
        except RegistryItemsError as exc:
            raise click.ClickException(str(exc)) from exc

    return wrapped


def _pairs(table: str, values: tuple[str, ...]) -> list[tuple[str, str, str]]:
    """(table, old id, id to keep) of repeated OLD=NEW options."""
    pairs = [(table, *value.partition("=")[::2]) for value in values]
    if any(not old or not new for _, old, new in pairs):
        raise click.UsageError("give OLD_ID=ID_TO_KEEP")
    return pairs


@registry_group.command("merge")
@click.option("--from", "source", type=click.Path(exists=True, dir_okay=False, path_type=Path), metavar="FILE",
              help="capture.json, or a file of 'registry export', from the computer whose ids are kept.")
@click.option("--model", "models", multiple=True, metavar="OLD=KEEP", help="Merge a camera model into another.")
@click.option("--mode", "modes", multiple=True, metavar="OLD=KEEP", help="Merge a camera mode into another.")
@click.option("--camera", "cameras", multiple=True, metavar="OLD=KEEP", help="Merge a camera into another.")
@click.option("--lens", "lenses", multiple=True, metavar="OLD=KEEP",
              help="Merge a copy of a lens calibration into another; both must describe the same lens.")
@click.option("--separate", multiple=True, metavar="ID", help="Do not match this row with any other.")
@click.option("--apply", "apply_", is_flag=True, help="Write the registry; without it nothing is written.")
@click.pass_obj
@_items_errors
def registry_merge(obj: dict, source: Path | None, models: tuple[str, ...], modes: tuple[str, ...],
                   cameras: tuple[str, ...], lenses: tuple[str, ...], separate: tuple[str, ...],
                   apply_: bool) -> None:
    """Give cameras that were registered on two computers one id each.

    With --from, the camera rows of the file are added and their ids kept; the
    registry's own models of the same name are matched to them, with their modes,
    cameras and copied lens calibrations. Without it, --model, --mode, --camera
    or --lens name rows the registry has.

    A dry run by default: prints the matches, every change, and the command that
    applies them. --apply needs every match named in an option, so that nothing is
    merged on a guess, and writes everything or nothing. A replaced id keeps
    finding the kept row; sessions are not changed.

    Example:

        posetrak registry merge --from capture-040/capture.json
    """
    from posetrak.db.registry_items import (
        CAMERAS, LENSES, MODELS, MODES, MergeResult, merge, read_items, scratch_copy,
    )

    pairs = [*_pairs(MODELS, models), *_pairs(MODES, modes), *_pairs(CAMERAS, cameras), *_pairs(LENSES, lenses)]
    if source is None and not pairs:
        raise click.UsageError("give --from FILE, or the rows to merge")
    snapshot = read_items(source) if source is not None else None
    if not Path(obj["registry"]).is_file():
        raise click.ClickException(f"Registry database not found: {obj['registry']}")

    def show(result: MergeResult) -> None:
        click.echo(f"Matches ({len(result.matches)}):")
        for m in result.matches:
            click.echo(f"  {m.text}\n    {m.option}   [{'confirmed' if m.confirmed else 'PROPOSED'}: {m.reason}]")
        for question in result.questions:
            click.echo(f"  UNDECIDED: {question}")
        click.echo(f"Changes ({len(result.changes)}):")
        for line in result.changes:
            click.echo(f"  {line}")

    conn = _open_registry(obj["registry"]) if apply_ else scratch_copy(Path(obj["registry"]))
    try:
        result = merge(conn, snapshot, pairs, separate)
        show(result)
        if not apply_:
            click.echo("Dry run: nothing written.")
            if result.matches and not result.questions:
                words = ["posetrak registry merge", *([f'--from "{source}"'] if source else []),
                         *(m.option for m in result.matches), *(f"--separate {i}" for i in separate), "--apply"]
                click.echo("When every match is right, apply them with (--separate ID instead of a wrong one):\n  "
                           + " ".join(words))
            return
        if result.undecided:
            conn.rollback()
            raise click.ClickException("Nothing written: --apply needs every match above confirmed with its "
                                       "option, or refused with --separate ID.")
        conn.commit()
        click.echo("Applied.")
    finally:
        conn.close()


@registry_group.command("superseded")
@click.pass_obj
def registry_superseded(obj: dict) -> None:
    """List the ids that were merged into other rows, which the camera lists no longer show."""
    registry = _open_registry(obj["registry"])
    try:
        rows = [dict(r) for r in registry.execute(
            "SELECT table_name, old_id, new_id, superseded_at FROM superseded_ids ORDER BY superseded_at, rowid")]
    finally:
        registry.close()
    if rows or obj["json_mode"]:
        print_table(rows, columns=["table_name", "old_id", "new_id", "superseded_at"], json_mode=obj["json_mode"])
    else:
        click.echo("No merged ids.")


@registry_group.command("export")
@click.argument("file", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--model", "models", multiple=True, metavar="ID", help="A model with its modes, lenses and cameras.")
@click.option("--mode", "modes", multiple=True, metavar="ID", help="A mode with its model and default lens.")
@click.option("--camera", "cameras", multiple=True, metavar="ID", help="A camera with its model.")
@click.option("--lens", "lenses", multiple=True, metavar="ID", help="A lens calibration with its mode and model.")
@click.option("--marker-body", "bodies", multiple=True, metavar="ID", help="The marker geometry of a prop.")
@click.pass_obj
@_items_errors
def registry_export(obj: dict, file: Path, models: tuple[str, ...], modes: tuple[str, ...],
                    cameras: tuple[str, ...], lenses: tuple[str, ...], bodies: tuple[str, ...]) -> None:
    """Write cameras, modes, lens calibrations and marker bodies to FILE (JSON) for another computer.

    The rows keep their ids there ('registry import'), so what is recorded on
    either computer refers to the same cameras and props. Without options every
    camera row and marker body is written. Camera passwords and undistortion maps are left out.
    """
    from posetrak.db.registry_items import BODIES, CAMERAS, LENSES, MODELS, MODES, export_items, write_items

    registry = _open_registry(obj["registry"])
    try:
        picks = [(table, _resolve(registry, table, value)) for table, values in
                 ((MODELS, models), (MODES, modes), (CAMERAS, cameras), (LENSES, lenses), (BODIES, bodies))
                 for value in values]
        document = export_items(registry, picks)
    finally:
        registry.close()
    write_items(file, document)
    click.echo(f"{file}: " + ", ".join(f"{len(rows)} {table}" for table, rows in document["cameras"].items())
               + f", {len(document['marker_bodies'])} marker bodies")


@registry_group.command("import")
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Show what would be added without writing.")
@click.pass_obj
@_items_errors
def registry_import(obj: dict, file: Path, dry_run: bool) -> None:
    """Add the rows of a 'registry export' file, or the cameras of a capture.json, with their ids.

    A row the registry has is kept as it is. A row that the registry probably has
    under another id is added with a warning; 'registry merge' brings the two to
    one id.
    """
    from posetrak.db.registry_items import insert_rows, read_items, scratch_copy, snapshot_warnings

    snapshot = read_items(file)
    if not Path(obj["registry"]).is_file():
        raise click.ClickException(f"Registry database not found: {obj['registry']}")
    registry = scratch_copy(Path(obj["registry"])) if dry_run else _open_registry(obj["registry"])
    try:
        for line in snapshot_warnings(registry, snapshot):
            click.echo(f"WARNING: {line}", err=True)
        registry.execute("BEGIN IMMEDIATE")
        registry.execute("PRAGMA defer_foreign_keys = ON")  # a mode and its lens refer to each other
        added, differing = insert_rows(registry, snapshot)
        try:
            registry.commit()
        except sqlite3.IntegrityError as exc:
            raise click.ClickException(f"{file}: a row refers to one that neither it nor the registry has") from exc
    finally:
        registry.close()
    for table, key in added:
        click.echo(f"{'would add' if dry_run else 'added'} {table} {key}")
    for line in differing:
        click.echo(line)
    if not added:
        click.echo("Nothing to add.")


# ---------------------------------------------------------------------------
# camera-model group
# ---------------------------------------------------------------------------


@click.group("camera-model")
def camera_model_group() -> None:
    """Manage camera hardware models."""


@camera_model_group.command("add")
@click.option("--manufacturer", default="", metavar="S")
@click.option("--model-name", default="", metavar="S")
@click.option("--sensor-size", default="", metavar="S")
@click.option("--notes", default="", metavar="S")
@click.pass_obj
def camera_model_add(
    obj: dict,
    manufacturer: str,
    model_name: str,
    sensor_size: str,
    notes: str,
) -> None:
    """Register a camera hardware model in the registry."""
    registry = _open_registry(obj["registry"])
    try:
        model_id = create_camera_model(
            registry,
            manufacturer=manufacturer,
            model_name=model_name,
            sensor_size=sensor_size or None,
            notes=notes or None,
        )
    finally:
        registry.close()
    click.echo(f"camera_model_id: {model_id}")


@camera_model_group.command("list")
@click.pass_obj
def camera_model_list(obj: dict) -> None:
    """List camera models (registry, or session DB if --session is given)."""
    conn, _src = _open_source(obj)
    try:
        rows = list_camera_models(conn)
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No camera models registered.")
        return

    print_table(
        [dict(r) for r in rows],
        columns=["id", "manufacturer", "model_name", "sensor_size"],
        json_mode=obj["json_mode"],
    )


# ---------------------------------------------------------------------------
# camera-mode group
# ---------------------------------------------------------------------------


@click.group("camera-mode")
def camera_mode_group() -> None:
    """Manage camera capture modes."""


@camera_mode_group.command("add")
@click.option("--model-id", required=True, metavar="UUID",
              help="ID of the parent camera_models row")
@click.option("--width", type=int, default=0, metavar="N",
              help="Image width in pixels (default: 0 = unknown)")
@click.option("--height", type=int, default=0, metavar="N",
              help="Image height in pixels (default: 0 = unknown)")
@click.option("--fps", type=float, default=0.0, metavar="F",
              help="Nominal frames per second (default: 0 = unknown)")
@click.option("--codec", default="", metavar="S")
@click.option("--notes", default="", metavar="S")
@click.option("--name", default="", metavar="S", help="Name the mode is picked by (unique within the model)")
@click.option("--settings", default="", metavar="JSON",
              help="Capture settings the camera's driver applies, as a JSON object")
@click.pass_obj
def camera_mode_add(
    obj: dict,
    model_id: str,
    width: int,
    height: int,
    fps: float,
    codec: str,
    notes: str,
    name: str,
    settings: str,
) -> None:
    """Register a capture mode (resolution/fps) for a camera model."""
    capture_settings = _parse_settings(settings)
    registry = _open_registry(obj["registry"])
    try:
        model_id = _resolve(registry, "camera_models", model_id)
        mode_id = create_camera_mode(
            registry,
            model_id,
            width_px=width,
            height_px=height,
            nominal_fps=fps,
            codec=codec or None,
            notes=notes or None,
            name=name or None,
            capture_settings=capture_settings,
        )
    except sqlite3.IntegrityError as exc:
        registry.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        registry.close()
    click.echo(f"camera_mode_id: {mode_id}")


def _parse_settings(text: str) -> dict | None:
    """The JSON object given with --settings; empty text means none."""
    if not text.strip():
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise click.UsageError(f"--settings is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise click.UsageError("--settings must be a JSON object")
    return value


@camera_mode_group.command("set")
@click.argument("mode_id", metavar="MODE")
@click.option("--name", default=None, metavar="S", help="New name of the mode")
@click.option("--settings", default=None, metavar="JSON",
              help="New capture settings as a JSON object ('{}' clears them)")
@click.pass_obj
def camera_mode_set(obj: dict, mode_id: str, name: str | None, settings: str | None) -> None:
    """Change the name or capture settings of a camera mode (id or unique prefix)."""
    if name is None and settings is None:
        raise click.UsageError("give --name and/or --settings")
    new_settings = {} if settings is not None and not settings.strip() else (
        _parse_settings(settings) if settings is not None else None
    )
    registry = _open_registry(obj["registry"])
    try:
        resolved = _resolve(registry, "camera_modes", mode_id)
        try:
            update_camera_mode(registry, resolved, name=name, capture_settings=new_settings)
        except sqlite3.IntegrityError as exc:
            raise click.ClickException(str(exc)) from exc
    finally:
        registry.close()
    click.echo(f"updated {resolved}")


@camera_mode_group.command("list")
@click.option("--model-id", default="", metavar="UUID",
              help="Filter by camera model ID (or unique prefix)")
@click.pass_obj
def camera_mode_list(obj: dict, model_id: str) -> None:
    """List camera modes (registry, or session DB if --session is given)."""
    conn, _src = _open_source(obj)
    try:
        resolved_model_id = _resolve(conn, "camera_models", model_id or None)
        rows = list_camera_modes(conn, camera_model_id=resolved_model_id)
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No camera modes registered.")
        return

    print_table(
        [dict(r) for r in rows],
        columns=["id", "camera_model_id", "name", "width_px", "height_px", "nominal_fps", "codec", "capture_settings"],
        json_mode=obj["json_mode"],
    )


# ---------------------------------------------------------------------------
# camera group (camera-instance)
# ---------------------------------------------------------------------------


@click.group("camera")
def camera_group() -> None:
    """Manage physical camera units."""


@camera_group.command("add")
@click.option("--model-id", required=True, metavar="UUID",
              help="camera_models.id (or unique prefix)")
@click.option("--label", required=True, metavar="S",
              help="Human-readable label (e.g. 'cam1')")
@click.option("--serial", default="", metavar="S",
              help="Camera serial number (optional)")
@click.pass_obj
def camera_add(obj: dict, model_id: str, label: str, serial: str) -> None:
    """Register a physical camera unit in the registry."""
    registry = _open_registry(obj["registry"])
    try:
        resolved_model_id = _resolve(registry, "camera_models", model_id)
        instance_id = create_camera_instance(
            registry,
            resolved_model_id,
            label=label,
            serial_number=serial or None,
        )
    except Exception as exc:  # noqa: BLE001
        registry.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        registry.close()
    click.echo(f"camera_instance_id: {instance_id}  label={label!r}")


@camera_group.command("list")
@click.option("--model-id", default="", metavar="UUID",
              help="Filter by camera model ID (or unique prefix)")
@click.pass_obj
def camera_list(obj: dict, model_id: str) -> None:
    """List camera instances (registry, or session DB if --session is given)."""
    conn, _src = _open_source(obj)
    try:
        rows = list_camera_instances(conn, camera_model_id=model_id or None)
        models = {
            r["id"]: f"{r['manufacturer'] or ''} {r['model_name'] or ''}".strip()
            for r in conn.execute("SELECT * FROM camera_models").fetchall()
        }
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("No camera instances registered.")
        return

    display_rows = []
    for row in rows:
        d = dict(row)
        d["model"] = models.get(row["camera_model_id"], "")
        display_rows.append(d)

    print_table(
        display_rows,
        columns=["id", "label", "serial_number", "camera_model_id", "model"],
        json_mode=obj["json_mode"],
    )


@camera_group.command("import-session")
@click.option("--dry-run", is_flag=True, default=False,
              help="Show what would be imported without writing anything.")
@click.pass_obj
def camera_import_session(obj: dict, dry_run: bool) -> None:
    """Copy camera data from a session DB into the registry.

    Rows merged into others in the registry are skipped.

    Reads camera_models, camera_modes, camera_instances, and
    intrinsics_calibrations from the session DB (--session required) and
    inserts any rows not already present in the registry.  Existing rows
    (matched by UUID) are left unchanged, so the command is safe to re-run
    and handles the case where a model already exists but some of its modes
    or calibrations are missing.
    """
    from posetrak.db.registry_items import snapshot_warnings

    session_path = obj.get("session")
    if not session_path:
        raise click.ClickException("--session is required for 'camera import-session'.")

    # Open source read-only to avoid running migrations on a potentially
    # corrupted session DB.
    try:
        src = sqlite3.connect(f"file:{Path(session_path)}?mode=ro", uri=True)
        src.row_factory = sqlite3.Row
    except sqlite3.DatabaseError as exc:
        raise click.ClickException(f"Cannot open session: {exc}") from exc

    dst = _open_registry(obj["registry"])
    with contextlib.suppress(sqlite3.DatabaseError):  # an unreadable table is reported below
        for line in snapshot_warnings(dst, {t: [dict(r) for r in src.execute(f"SELECT * FROM {t}")] for t in (
                "camera_models", "camera_modes", "camera_instances")}):
            click.echo(f"  WARNING: {line}", err=True)

    if dry_run:
        click.echo("Dry run — nothing will be written.")
    else:
        # Disable FK checks for the import so we can insert camera_modes
        # (which reference intrinsics_calibrations) before the calibrations
        # themselves are inserted.
        dst.execute("PRAGMA foreign_keys = OFF")

    tables = [
        "camera_models",
        "camera_modes",
        "camera_instances",
        "intrinsics_calibrations",
    ]
    total_imported = 0
    try:
        for table in tables:
            try:
                n_imp, n_skip = _import_table(src, dst, table, dry_run=dry_run)
            except click.ClickException as exc:
                click.echo(f"  WARNING: {exc.format_message()}", err=True)
                n_imp, n_skip = 0, 0
            verb = "would import" if dry_run else "imported"
            click.echo(
                f"  {table:<30} {n_imp:>4} {verb},  {n_skip:>4} already present"
            )
            total_imported += n_imp
        if not dry_run:
            dst.commit()
            dst.execute("PRAGMA foreign_keys = ON")
    finally:
        src.close()
        dst.close()

    if not dry_run and total_imported == 0:
        click.echo("Nothing to import — registry is already up to date.")


@camera_group.command("show")
@click.argument("instance_id", metavar="ID_OR_PREFIX")
@click.pass_obj
def camera_show(obj: dict, instance_id: str) -> None:
    """Show full details for one camera instance including calibration history."""
    registry = _open_registry(obj["registry"])
    try:
        resolved_id = _resolve(registry, "camera_instances", instance_id)
        inst = registry.execute(
            "SELECT ci.*, cm.manufacturer, cm.model_name, cm.sensor_size "
            "FROM camera_instances ci "
            "JOIN camera_models cm ON cm.id = ci.camera_model_id "
            "WHERE ci.id = ?",
            (resolved_id,),
        ).fetchone()
        if inst is None:
            raise click.ClickException(
                f"Camera instance {resolved_id!r} not found"
            )

        modes = registry.execute(
            "SELECT * FROM camera_modes WHERE camera_model_id = ? ORDER BY rowid",
            (inst["camera_model_id"],),
        ).fetchall()

        calibrations = registry.execute(
            """
            SELECT ic.*, cm.width_px, cm.height_px, cm.nominal_fps
            FROM intrinsics_calibrations ic
            JOIN camera_modes cm ON cm.id = ic.camera_mode_id
            WHERE cm.camera_model_id = ?
            ORDER BY ic.calibrated_at DESC
            """,
            (inst["camera_model_id"],),
        ).fetchall()
    finally:
        registry.close()

    if obj["json_mode"]:
        import json as _json
        print_record(
            {
                "id": inst["id"],
                "label": inst["label"],
                "serial_number": inst["serial_number"],
                "camera_model_id": inst["camera_model_id"],
                "manufacturer": inst["manufacturer"],
                "model_name": inst["model_name"],
                "sensor_size": inst["sensor_size"],
                "modes": [dict(m) for m in modes],
                "calibrations": [dict(c) for c in calibrations],
            },
            json_mode=True,
        )
        return

    manufacturer = inst["manufacturer"] or ""
    model_name = inst["model_name"] or ""
    sensor = f"  sensor={inst['sensor_size']}" if inst["sensor_size"] else ""

    click.echo(f"Instance:  {inst['id']}")
    click.echo(f"Label:     {inst['label']}")
    click.echo(f"Serial:    {inst['serial_number'] or '(none)'}")
    click.echo(f"Model:     {manufacturer} {model_name}{sensor}  [{inst['camera_model_id']}]")

    click.echo(f"\nCapture modes ({len(modes)}):")
    for mode in modes:
        fps = f"{mode['nominal_fps']:.3g}" if mode["nominal_fps"] else "?"
        res = (
            f"{mode['width_px']}x{mode['height_px']}"
            if mode["width_px"] and mode["height_px"]
            else "?x?"
        )
        codec = f"  {mode['codec']}" if mode["codec"] else ""
        click.echo(f"  {mode['id']}  {res} @ {fps} fps{codec}")

    click.echo(f"\nIntrinsics calibrations ({len(calibrations)}):")
    if not calibrations:
        click.echo("  (none)")
    else:
        click.echo(f"  {'id':<36}  {'date':<12}  {'mode':<16}  {'rms':>6}  maps  tool")
        click.echo("  " + "-" * 95)
        for cal in calibrations:
            rms = f"{cal['rms_error']:.4f}" if cal["rms_error"] is not None else "     ?"
            has_maps = "yes" if cal["undistort_mapx"] else " no"
            res = f"{cal['width_px']}x{cal['height_px']}" if cal["width_px"] else "?x?"
            fps = f"{cal['nominal_fps']:.3g}" if cal["nominal_fps"] else "?"
            mode_desc = f"{res}@{fps}"
            tool = cal["calibration_tool"] or ""
            click.echo(
                f"  {cal['id']}  {cal['calibrated_at']:<12}  {mode_desc:<16}  {rms}  {has_maps}   {tool}"
            )


# ---------------------------------------------------------------------------
# calib group
# ---------------------------------------------------------------------------


@click.group("calib")
def calib_group() -> None:
    """Manage intrinsic calibrations."""


@calib_group.command("import")
@click.option("--calib", required=True, metavar="TOML_PATH",
              help="Path to the Pose2Sim calibration TOML file")
@click.option("--camera-mode", required=True, multiple=True, metavar="SPEC",
              help=(
                  "Camera mode assignment. Two forms: "
                  "(1) a single UUID applies to all cameras in the file; "
                  "(2) one or more 'camN=UUID' pairs for per-camera assignment."
              ))
@click.option("--tool", default="pose2sim", metavar="S",
              help="Calibration tool name (default: pose2sim)")
@click.option("--distortion-model", default="radtan", metavar="S",
              help="Distortion model (default: radtan)")
@click.option("--notes", default="", metavar="S")
@click.pass_obj
def calib_import(
    obj: dict,
    calib: str,
    camera_mode: tuple[str, ...],
    tool: str,
    distortion_model: str,
    notes: str,
) -> None:
    """Import intrinsic calibration from a Pose2Sim TOML file."""
    camera_modes = _parse_camera_modes(camera_mode)
    registry = _open_registry(obj["registry"])
    try:
        result = import_calib_toml(
            registry,
            Path(calib),
            camera_modes,
            calibration_tool=tool,
            distortion_model=distortion_model,
            notes=notes,
        )
    except Exception as exc:  # noqa: BLE001
        registry.close()
        raise click.ClickException(f"Error importing calibration: {exc}") from exc
    finally:
        registry.close()

    n = len(result.camera_instance_ids)
    mode_desc = camera_modes if isinstance(camera_modes, str) else "per-camera"
    click.echo(f"Imported {Path(calib).name}: {n} camera(s)  mode={mode_desc}")
    for label, iid in result.camera_instance_ids.items():
        intr_id = result.intrinsics_ids[label]
        click.echo(f"  {label!r}  instance={iid}  intrinsics={intr_id}")
    if result.skipped:
        click.echo(f"  skipped: {', '.join(sorted(result.skipped))}")


@calib_group.command("default")
@click.argument("calibration_id", metavar="[ID_OR_PREFIX]", required=False)
@click.pass_obj
def calib_default(obj: dict, calibration_id: str | None) -> None:
    """Make a calibration the default lens of its camera mode, or show the defaults.

    Videos copied or imported in a camera mode get the mode's default lens. Without an
    argument every camera mode of the registry is listed with its default. Videos already
    in a session keep the lens they have: `posetrak capture set-intrinsics` changes theirs.
    """
    registry = _open_registry(obj["registry"])
    try:
        mode_id = None
        if calibration_id is not None:
            calibration = _resolve(registry, "intrinsics_calibrations", calibration_id)
            mode_id, before = registry.execute(
                "SELECT m.id, m.default_intrinsics_calibration_id FROM intrinsics_calibrations c "
                "JOIN camera_modes m ON m.id = c.camera_mode_id WHERE c.id = ?", (calibration,)).fetchone()
            with registry:
                registry.execute("UPDATE camera_modes SET default_intrinsics_calibration_id = ? WHERE id = ?",
                                 (calibration, mode_id))
            if before != calibration:
                click.echo(f"Default lens of mode {mode_id} changed from {before or 'none'}", err=True)
        rows = registry.execute(
            "SELECT m.id, cm.manufacturer, cm.model_name, m.name, m.width_px, m.height_px, m.nominal_fps, "
            "m.default_intrinsics_calibration_id, c.calibrated_at FROM camera_modes m "
            "LEFT JOIN camera_models cm ON cm.id = m.camera_model_id "
            "LEFT JOIN intrinsics_calibrations c ON c.id = m.default_intrinsics_calibration_id "
            "WHERE ? IS NULL OR m.id = ? ORDER BY cm.manufacturer, cm.model_name, m.name, m.id",
            (mode_id, mode_id)).fetchall()
    finally:
        registry.close()
    print_table(
        [{"mode_id": r[0], "camera": f"{r[1] or ''} {r[2] or ''}".strip(),
          "mode": r[3] or f"{r[4]}x{r[5]} {r[6]:g} fps", "default_lens": r[7] or "", "calibrated_at": r[8] or ""}
         for r in rows],
        columns=["mode_id", "camera", "mode", "default_lens", "calibrated_at"], json_mode=obj["json_mode"])


@calib_group.command("import-h5")
@click.argument("h5_file", metavar="H5_FILE")
@click.option("--camera-mode", required=True, metavar="UUID",
              help="camera_modes.id (or unique prefix) to associate with this calibration")
@click.option("--camera-instance", default=None, metavar="UUID",
              help="Optional camera_instances.id for the notes field")
@click.option("--no-maps", is_flag=True, default=False,
              help="Skip storing undistortion maps (saves ~3 MB per camera)")
@click.option("--notes", default="", metavar="S")
@click.pass_obj
def calib_import_h5(
    obj: dict,
    h5_file: str,
    camera_mode: str,
    camera_instance: str | None,
    no_maps: bool,
    notes: str,
) -> None:
    """Import intrinsic calibration from an HDF5 file."""
    registry = _open_registry(obj["registry"])
    try:
        camera_mode_id = _resolve(registry, "camera_modes", camera_mode)
        result = import_calib_h5(
            registry,
            Path(h5_file),
            camera_mode_id,
            camera_instance_id=camera_instance or None,
            store_maps=not no_maps,
            notes=notes or "",
        )
    except Exception as exc:  # noqa: BLE001
        registry.close()
        raise click.ClickException(f"Error importing HDF5 calibration: {exc}") from exc
    finally:
        registry.close()

    click.echo(f"intrinsics_id: {result.intrinsics_id}")
    if result.camera_name:
        click.echo(f"camera_name: {result.camera_name}")


@calib_group.command("list")
@click.pass_obj
def calib_list(obj: dict) -> None:
    """List camera instances and their intrinsics calibrations."""
    # Prefer session DB if provided, else registry.
    session_path = obj.get("session")
    if session_path:
        from posetrak.db.db import open_session
        try:
            conn = open_session(Path(session_path))
        except (FileNotFoundError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        conn = _open_registry(obj["registry"])

    try:
        rows = conn.execute(
            "SELECT ci.id, ci.label, ic.id, ic.calibrated_at, ic.fx, ic.fy, ic.cx, ic.cy"
            " FROM camera_instances ci"
            " JOIN intrinsics_calibrations ic ON ic.camera_mode_id IN"
            "   (SELECT id FROM camera_modes WHERE camera_model_id = ci.camera_model_id)"
            " ORDER BY ci.label, ic.calibrated_at"
        ).fetchall()
    except sqlite3.Error as exc:
        conn.close()
        raise click.ClickException(str(exc)) from exc
    finally:
        conn.close()

    if not rows:
        if not obj["json_mode"]:
            click.echo("(no calibrations found)")
        return

    display_rows = [
        {
            "camera_key": r[1],
            "instance_id": r[0],
            "intrinsics_id": r[2],
            "calibrated_at": r[3],
            "fx": f"{r[4]:.1f}" if r[4] is not None else "",
            "fy": f"{r[5]:.1f}" if r[5] is not None else "",
        }
        for r in rows
    ]
    if obj["json_mode"]:
        for row in display_rows:
            import json as _json
            sys.stdout.write(_json.dumps(row) + "\n")
    else:
        print_table(
            display_rows,
            columns=["camera_key", "instance_id", "intrinsics_id", "calibrated_at", "fx", "fy"],
            json_mode=False,
        )



_RADTAN_NAMES = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")
_FISHEYE_NAMES = ("k1", "k2", "k3", "k4")


@calib_group.command("show")
@click.argument("calibration_id", metavar="ID_OR_PREFIX")
@click.pass_obj
def calib_show(obj: dict, calibration_id: str) -> None:
    """Show every parameter of an intrinsics calibration, in OpenCV terms.

    ID is an intrinsics id as `calib list` shows it (a unique prefix is enough), read from the
    session if --session is given, else from the registry. With the global --json the output is
    one JSON object, for use in other programs.

    Two camera matrices are stored, and they are not the same. `camera_matrix` and `dist_coeffs`
    are what OpenCV needs to undistort the raw image (`cv2.undistort(img, camera_matrix,
    dist_coeffs)`). `new_camera_matrix` is the matrix of the undistorted image, which is what
    Posetrak's geometry uses and what `calib list` prints as fx, fy.
    """
    session_path = obj.get("session")
    if session_path:
        from posetrak.db.db import open_session
        try:
            conn = open_session(Path(session_path))
        except (FileNotFoundError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        conn = _open_registry(obj["registry"])
    try:
        found = matching_ids(conn, "intrinsics_calibrations", calibration_id)
        if len(found) == 1:
            calibration_id = found[0]  # also the row that a merged id stands for
        rows = conn.execute(
            "SELECT ic.id, ic.camera_mode_id, ic.calibrated_at, ic.calibration_tool, ic.rms_error, ic.notes,"
            " ic.distortion_model, ic.fx, ic.fy, ic.cx, ic.cy, ic.dist_coeffs, ic.matrix_original,"
            " ic.image_width, ic.image_height, cm.nominal_fps, m.manufacturer, m.model_name"
            " FROM intrinsics_calibrations ic"
            " LEFT JOIN camera_modes cm ON cm.id = ic.camera_mode_id"
            " LEFT JOIN camera_models m ON m.id = cm.camera_model_id"
            " WHERE ic.id LIKE ? || '%' ORDER BY ic.id != ?",
            (calibration_id, calibration_id),
        ).fetchall()
        if rows and rows[0]["id"] == calibration_id:
            rows = rows[:1]
    finally:
        conn.close()
    if not rows:
        raise click.ClickException(f"No intrinsics calibration {calibration_id!r} (`calib list` shows the ids).")
    if len(rows) > 1:
        raise click.ClickException(f"Prefix {calibration_id!r} matches {len(rows)} calibrations; give more of the id.")

    row = rows[0]
    decoded = resolve_intrinsics(row)
    coefficients = [float(v) for v in decoded["dist"].ravel()]
    names = (_FISHEYE_NAMES if decoded["fisheye"] else _RADTAN_NAMES)[: len(coefficients)]
    record = {
        "id": row["id"],
        "camera": " ".join(filter(None, (row["manufacturer"], row["model_name"]))) or None,
        "camera_mode_id": row["camera_mode_id"],
        "frame_rate": row["nominal_fps"],
        "calibrated_at": row["calibrated_at"],
        "calibration_tool": row["calibration_tool"],
        "rms_error_px": row["rms_error"],
        "notes": row["notes"],
        "distortion_model": row["distortion_model"],
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "camera_matrix": decoded["K_orig"].tolist(),
        "dist_coeffs": coefficients,
        "dist_coeff_names": list(names),
        "new_camera_matrix": decoded["K"].tolist(),
        "has_original_matrix": row["matrix_original"] is not None,
    }
    if obj["json_mode"]:
        print_record(record, json_mode=True)
        return

    def matrix(name: str, K: list[list[float]]) -> None:
        click.echo(f"{name}:")
        for line in K:
            click.echo("  [" + ", ".join(f"{v:14.6f}" for v in line) + " ]")
        click.echo(f"  fx {K[0][0]:.6f}  fy {K[1][1]:.6f}  cx {K[0][2]:.6f}  cy {K[1][2]:.6f}")

    click.echo(f"id:               {record['id']}")
    if record["camera"]:
        click.echo(f"camera:           {record['camera']}")
    click.echo(f"calibrated:       {record['calibrated_at']} by {record['calibration_tool'] or '?'}"
               + (f", rms {record['rms_error_px']:.3f} px" if record["rms_error_px"] is not None else ""))
    if record["notes"]:
        click.echo(f"notes:            {record['notes']}")
    click.echo(f"image size:       {record['image_width']} x {record['image_height']}")
    click.echo(f"distortion model: {record['distortion_model']} (OpenCV {'fisheye' if decoded['fisheye'] else 'standard'})")
    click.echo()
    matrix("camera_matrix (of the raw image: use with dist_coeffs)", record["camera_matrix"])
    click.echo("dist_coeffs (" + ", ".join(names) + "):")
    click.echo("  [" + ", ".join(f"{v:.9f}" for v in coefficients) + "]")
    click.echo()
    matrix("new_camera_matrix (of the undistorted image: what Posetrak's geometry and `calib list` use)",
           record["new_camera_matrix"])
    if not record["has_original_matrix"]:
        click.echo("\n(no separate original matrix is stored: camera_matrix is the same as new_camera_matrix)")

# ---------------------------------------------------------------------------
# Wire camera-* sub-groups into the registry group so they appear as
# top-level commands in main.py
# ---------------------------------------------------------------------------
# These are exported and registered separately in main.py as top-level groups.
