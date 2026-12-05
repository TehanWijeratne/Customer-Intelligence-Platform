"""Load saved outputs and check them before the app shows anything.

No Streamlit import here. Every read goes through this module, which:
1. only reads files listed in `paths.REGISTRY`, and refuses denied files (decision D4);
2. reads files in read-only mode and never writes;
3. checks the file type, and the required columns (CSV) or keys (JSON);
4. drops identifier columns from tables (the ID-column guard), and refuses tables that
   carry row-level markers such as `sample_row`.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core import paths

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Column names that identify a customer or a row. They are dropped on load.
# Normalised: lower case, no spaces/underscores/dashes.
_ID_NAMES = {"customerid", "unnamed0", "index", "rowid", "id"}
_ID_PATTERN = re.compile(r"customer_?id", re.IGNORECASE)
# Columns that mean a table holds individual holdout rows. Such a table is refused.
ROW_LEVEL_MARKERS = ("sample_row", "holdout_position", "row_index")


class ArtefactError(Exception):
    """Base class: a saved output can't be used. The message is shown on the page."""

    def __init__(self, message: str, artefact: paths.Artefact | None = None,
                 exp: str | None = None):
        super().__init__(message)
        self.artefact = artefact
        self.exp = exp


class ArtefactMissing(ArtefactError):
    pass


class SchemaError(ArtefactError):
    pass


class RefusedArtefact(ArtefactError):
    """The file is denied or holds row-level records (decision D4)."""


@dataclass
class Loaded:
    """A checked table or JSON object, with where it came from."""

    artefact_id: str
    exp: str | None
    source: str                      # "reports/..." for the source line
    data: object
    dropped_columns: list[str] = field(default_factory=list)


def _norm(name: str) -> str:
    return re.sub(r"[\s_\-:]", "", str(name)).lower()


def identifier_columns(columns) -> list[str]:
    """Columns that identify a customer or a row (CustomerID, unnamed index, ...)."""
    return [c for c in columns if _norm(c) in _ID_NAMES or _ID_PATTERN.search(str(c))]


def row_level_columns(columns) -> list[str]:
    return [c for c in columns if str(c).lower() in ROW_LEVEL_MARKERS]


def _read_bytes(path: Path) -> bytes:
    # Opened read-only ("rb"). The app never opens a reports/models/data file for writing.
    with open(path, "rb") as fh:
        return fh.read()


def _check_allowed(art: paths.Artefact, exp: str | None) -> Path:
    rel = art.relpath(exp)
    if paths.is_denied(rel):
        raise RefusedArtefact(
            f"`reports/{rel}` holds row-level records or identifiers and is not used by the "
            "app (decision D4).", art, exp)
    path = art.resolve(exp)
    if not path.is_file():
        raise ArtefactMissing(
            f"This output isn't available: `{art.display_path(exp)}` was not found. "
            f"It is created by `{art.producer(exp)}`.", art, exp)
    return path


def load_table(artefact_id: str, exp: str | None = None) -> Loaded:
    """Read a registered CSV, check its columns and drop identifier columns."""
    art = paths.get(artefact_id)
    if art.kind != "csv":
        raise SchemaError(f"`{artefact_id}` is a {art.kind} file, not a table", art, exp)
    path = _check_allowed(art, exp)
    try:
        df = pd.read_csv(io.BytesIO(_read_bytes(path)))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as err:
        raise SchemaError(f"`{art.display_path(exp)}` could not be read as CSV: {err}",
                          art, exp) from err

    row_level = row_level_columns(df.columns)
    if row_level:
        raise RefusedArtefact(
            f"`{art.display_path(exp)}` holds row-level records (column "
            f"{', '.join(row_level)}) and is not shown (decision D4).", art, exp)

    missing = [c for c in art.required if c not in df.columns]
    if missing:
        raise SchemaError(
            f"`{art.display_path(exp)}` is missing the column(s) {', '.join(missing)}. "
            f"Re-run `{art.producer(exp)}` or check the file.", art, exp)

    dropped = identifier_columns(df.columns)
    if dropped:
        df = df.drop(columns=dropped)
    return Loaded(artefact_id, exp, art.display_path(exp), df, dropped)


def load_json(artefact_id: str, exp: str | None = None) -> Loaded:
    """Read a registered JSON file and check its top-level keys."""
    art = paths.get(artefact_id)
    if art.kind != "json":
        raise SchemaError(f"`{artefact_id}` is a {art.kind} file, not JSON", art, exp)
    path = _check_allowed(art, exp)
    try:
        data = json.loads(_read_bytes(path).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as err:
        raise SchemaError(f"`{art.display_path(exp)}` is not valid JSON: {err}",
                          art, exp) from err
    if not isinstance(data, dict):
        raise SchemaError(f"`{art.display_path(exp)}` should hold a JSON object", art, exp)
    missing = [k for k in art.required if k not in data]
    if missing:
        raise SchemaError(
            f"`{art.display_path(exp)}` is missing the key(s) {', '.join(missing)}.", art, exp)
    return Loaded(artefact_id, exp, art.display_path(exp), data)


def figure(artefact_id: str, exp: str | None = None) -> Loaded:
    """Check a registered PNG and return its bytes (shown with st.image)."""
    art = paths.get(artefact_id)
    if art.kind != "png":
        raise SchemaError(f"`{artefact_id}` is a {art.kind} file, not a PNG figure", art, exp)
    path = _check_allowed(art, exp)
    data = _read_bytes(path)
    if not data.startswith(PNG_SIGNATURE):
        raise SchemaError(f"`{art.display_path(exp)}` is not a PNG image", art, exp)
    return Loaded(artefact_id, exp, art.display_path(exp), data)


def load(artefact_id: str, exp: str | None = None) -> Loaded:
    kind = paths.get(artefact_id).kind
    return {"csv": load_table, "json": load_json, "png": figure}[kind](artefact_id, exp)


@dataclass(frozen=True)
class CheckResult:
    artefact_id: str
    exp: str | None
    source: str
    ok: bool
    problem: str = ""
    dropped_columns: tuple[str, ...] = ()


def check(artefact_id: str, exp: str | None = None) -> CheckResult:
    art = paths.get(artefact_id)
    try:
        loaded = load(artefact_id, exp)
    except ArtefactError as err:
        return CheckResult(artefact_id, exp, art.display_path(exp), False, str(err))
    return CheckResult(artefact_id, exp, loaded.source, True,
                       dropped_columns=tuple(loaded.dropped_columns))


def check_all(page: str | None = None) -> list[CheckResult]:
    """Check every registered output (or those of one page), for both experiments."""
    arts = paths.for_page(page) if page else list(paths.REGISTRY.values())
    return [check(a.id, exp) for a in arts for exp in a.experiments()]
