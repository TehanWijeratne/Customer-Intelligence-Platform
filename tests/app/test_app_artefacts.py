"""Step 6.1: the artefact registry and the saved-output checks."""

import json
import shutil

import pandas as pd
import pytest

from app.core import artefacts, paths
from app_helpers import REPORTS, needs_outputs

ALL = [(a.id, exp) for a in paths.REGISTRY.values() for exp in a.experiments()]
# The internal entries (the saved Stage 3 cases) are kept out of the public repository,
# so their file checks are marked and skipped, with the reason, where the files are absent.
INTERNAL_MARK = pytest.mark.needs_internal_cases
ALL_PARAMS = [pytest.param(i, e, id=f"{i}[{e}]",
                           marks=[INTERNAL_MARK] if i in paths.INTERNAL else [])
              for i, e in ALL]


# ---------- the registry itself ----------

def test_registry_entries_are_well_formed():
    assert len(paths.REGISTRY) == len({a.id for a in paths.REGISTRY.values()})
    for a in paths.REGISTRY.values():
        assert a.kind in {"csv", "json", "png"}
        assert not a.path.startswith(("/", "..")) and ".." not in a.path
        assert a.path.endswith("." + a.kind)
        templated = "{exp}" in a.path or "{file}" in a.path
        assert templated == a.per_experiment, a.id
        if a.id in paths.INTERNAL:      # step 6.2: the saved cases are never displayed
            assert not a.pages, f"{a.id} is internal but attached to a page"
        else:
            assert a.pages, f"{a.id} is not used by any page"
        if a.kind in {"csv", "json"}:
            assert a.required, f"{a.id} has no schema"


def test_no_registered_path_is_denied():
    for a in paths.REGISTRY.values():
        for exp in a.experiments():
            assert not paths.is_denied(a.relpath(exp)), a.relpath(exp)


@pytest.mark.parametrize("rel", [
    "explainability/experiment_a/tables/shap_values_sample.csv",
    "explainability/experiment_b/tables/threshold_crossing_sample.csv",
    "explainability/experiment_a/tables/interaction_values_sample.csv",
    "explainability/experiment_a/tables/shap_values_onehot_sample.csv",
    "audit/train_rows_with_missing.csv",
    "data/raw/customer_churn_dataset-training-master.csv",
])
def test_row_level_and_raw_files_are_denied(rel):
    assert paths.is_denied(rel)


def test_experiment_paths_never_mix():
    for a in paths.REGISTRY.values():
        if a.per_experiment:
            pa, pb = a.relpath("a"), a.relpath("b")
            assert pa != pb
            assert "experiment_b" not in pa and "test_" not in pa.split("/")[-1]
            assert "experiment_a" not in pb and "train_" not in pb.split("/")[-1]
            with pytest.raises(ValueError):
                a.relpath(None)
        else:
            with pytest.raises(ValueError):
                a.relpath("a")


def test_unknown_artefact_id():
    with pytest.raises(KeyError, match="not a registered artefact"):
        artefacts.load("nope.nothing")


# ---------- every registered output on the real files ----------

@needs_outputs
@pytest.mark.parametrize("artefact_id,exp", ALL_PARAMS)
def test_registered_output_loads_and_passes_schema(artefact_id, exp):
    result = artefacts.check(artefact_id, exp)
    assert result.ok, result.problem
    # No registered table should need the ID guard at all.
    assert result.dropped_columns == ()


@needs_outputs
def test_no_registered_table_has_identifier_or_row_level_columns():
    _no_identifier_columns(a for a in paths.REGISTRY.values() if a.id not in paths.INTERNAL)


@pytest.mark.needs_internal_cases
@needs_outputs
def test_internal_tables_have_no_identifier_or_row_level_columns():
    _no_identifier_columns(paths.REGISTRY[i] for i in paths.INTERNAL)


def _no_identifier_columns(entries):
    for a in entries:
        if a.kind != "csv":
            continue
        for exp in a.experiments():
            cols = pd.read_csv(a.resolve(exp), nrows=0).columns
            assert artefacts.identifier_columns(cols) == [], a.relpath(exp)
            assert artefacts.row_level_columns(cols) == [], a.relpath(exp)


@pytest.mark.needs_internal_cases
@needs_outputs
def test_demonstration_cases_are_the_25_saved_cases():
    n = {exp: len(artefacts.load_table("explain.local_cases", exp).data) for exp in "ab"}
    assert n == {"a": 14, "b": 11}


@needs_outputs
def test_check_all_covers_every_entry_for_both_experiments():
    results = artefacts.check_all()
    assert len(results) == len(ALL)
    assert all(r.ok for r in results if r.artefact_id not in paths.INTERNAL)


@pytest.mark.needs_internal_cases
@needs_outputs
def test_check_all_passes_the_internal_entries_where_they_exist():
    internal = [r for r in artefacts.check_all() if r.artefact_id in paths.INTERNAL]
    assert len(internal) == 2 * len(paths.INTERNAL)
    assert all(r.ok for r in internal)


# ---------- failure handling on a temporary copy ----------

@pytest.fixture
def tmp_root(tmp_path, monkeypatch):
    """An empty project root the app is pointed at; tests copy files into it."""
    monkeypatch.setenv("CIP_ROOT", str(tmp_path))
    (tmp_path / "reports").mkdir()
    return tmp_path


def _register(monkeypatch, art):
    monkeypatch.setitem(paths.REGISTRY, art.id, art)
    return art


def _write_csv(root, rel, df):
    p = root / "reports" / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)


def test_missing_file_names_the_file_and_the_script(tmp_root):
    with pytest.raises(artefacts.ArtefactMissing) as err:
        artefacts.load_json("models.metrics", "b")
    msg = str(err.value)
    assert "reports/models/experiment_b/metrics.json" in msg
    assert "scripts/run_experiment_b.py" in msg


def test_check_reports_a_missing_file_without_raising(tmp_root):
    r = artefacts.check("compare.rank_agreement")
    assert not r.ok and "isn't available" in r.problem


@needs_outputs
def test_schema_mismatch_names_the_missing_column(tmp_root):
    df = pd.read_csv(REPORTS / "explainability/comparison/tables/rank_agreement.csv")
    _write_csv(tmp_root, "explainability/comparison/tables/rank_agreement.csv",
               df.drop(columns=["rho"]))
    with pytest.raises(artefacts.SchemaError, match="rho"):
        artefacts.load_table("compare.rank_agreement")


def test_id_guard_drops_identifier_columns(tmp_root, monkeypatch):
    _register(monkeypatch, paths.Artefact("t.ids", "t/ids.csv", "csv", ("feature",),
                                          pages=("x",)))
    _write_csv(tmp_root, "t/ids.csv", pd.DataFrame({
        "Unnamed: 0": [0, 1], "CustomerID": [10, 11], "feature": ["Age", "Tenure"],
        "min_customer_id": [1, 2], "value": [1.0, 2.0]}))
    loaded = artefacts.load_table("t.ids")
    assert list(loaded.data.columns) == ["feature", "value"]
    assert set(loaded.dropped_columns) == {"Unnamed: 0", "CustomerID", "min_customer_id"}


@pytest.mark.parametrize("name,is_id", [
    ("CustomerID", True), ("customer_id", True), ("Customer ID", True), ("customerId", True),
    ("max_customer_id", True), ("Unnamed: 0", True), ("id", True),
    ("feature", False), ("id_range", False), ("id_band", False), ("Age", False),
])
def test_identifier_column_detection(name, is_id):
    assert (artefacts.identifier_columns([name]) == [name]) is is_id


def test_row_level_table_is_refused(tmp_root, monkeypatch):
    _register(monkeypatch, paths.Artefact("t.rows", "t/rows.csv", "csv", ("Age",),
                                          pages=("x",)))
    _write_csv(tmp_root, "t/rows.csv", pd.DataFrame({"sample_row": [1], "Age": [30]}))
    with pytest.raises(artefacts.RefusedArtefact, match="row-level"):
        artefacts.load_table("t.rows")


def test_denied_file_is_refused_even_if_registered(tmp_root, monkeypatch):
    _register(monkeypatch, paths.Artefact("t.denied", "t/shap_values_sample.csv", "csv",
                                          ("Age",), pages=("x",)))
    _write_csv(tmp_root, "t/shap_values_sample.csv", pd.DataFrame({"Age": [30]}))
    with pytest.raises(artefacts.RefusedArtefact, match="D4"):
        artefacts.load_table("t.denied")


def test_json_checks(tmp_root, monkeypatch):
    _register(monkeypatch, paths.Artefact("t.j", "t/x.json", "json", ("a", "b"), pages=("x",)))
    p = tmp_root / "reports/t/x.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"a": 1}), encoding="utf-8")
    with pytest.raises(artefacts.SchemaError, match="b"):
        artefacts.load_json("t.j")
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(artefacts.SchemaError, match="not valid JSON"):
        artefacts.load_json("t.j")
    p.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(artefacts.SchemaError, match="JSON object"):
        artefacts.load_json("t.j")
    p.write_text(json.dumps({"a": 1, "b": 2}), encoding="utf-8")
    assert artefacts.load_json("t.j").data == {"a": 1, "b": 2}


def test_png_signature_is_checked(tmp_root, monkeypatch):
    _register(monkeypatch, paths.Artefact("t.p", "t/x.png", "png", pages=("x",)))
    p = tmp_root / "reports/t/x.png"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not a png")
    with pytest.raises(artefacts.SchemaError, match="not a PNG"):
        artefacts.figure("t.p")
    p.write_bytes(artefacts.PNG_SIGNATURE + b"rest")
    assert artefacts.figure("t.p").data.startswith(artefacts.PNG_SIGNATURE)


def test_wrong_kind_is_rejected():
    with pytest.raises(artefacts.SchemaError):
        artefacts.load_table("models.metrics", "a")
    with pytest.raises(artefacts.SchemaError):
        artefacts.figure("compare.rank_agreement")


@needs_outputs
def test_copy_of_real_file_loads_from_temporary_root(tmp_root):
    src = REPORTS / "models/experiment_a/metrics.json"
    dst = tmp_root / "reports/models/experiment_a/metrics.json"
    dst.parent.mkdir(parents=True)
    shutil.copy(src, dst)
    loaded = artefacts.load_json("models.metrics", "a")
    assert loaded.data == json.loads(src.read_text(encoding="utf-8"))
    assert loaded.source == "reports/models/experiment_a/metrics.json"
