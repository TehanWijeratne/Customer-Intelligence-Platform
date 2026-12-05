"""Step 6.1: layering, read-only code, dependencies and settings."""

import ast
import tomllib
from importlib.metadata import version

import pytest

from app_helpers import ROOT

APP = ROOT / "app"
APP_FILES = sorted(APP.rglob("*.py"))


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_core_has_no_streamlit_import():
    for path in (APP / "core").glob("*.py"):
        assert not any(m.split(".")[0] in {"streamlit", "plotly"} for m in _imports(path)), path


def test_research_package_does_not_import_the_app():
    for path in (ROOT / "src" / "churn").glob("*.py"):
        assert not any(m.split(".")[0] == "app" for m in _imports(path)), path


WRITE_CALLS = {"to_csv", "to_json", "to_parquet", "to_excel", "savefig", "write_text",
               "write_bytes", "mkdir", "unlink", "rmdir", "rmtree", "rename", "touch",
               "dump", "remove", "makedirs", "copyfile", "copytree", "move", "chmod"}


# The one file allowed to write: the manifest writer, run by hand (step 6.2). It may only
# write the manifest itself (checked below), never anything in reports/, models/ or data/.
MANIFEST_WRITER = APP / "tools" / "write_model_manifest.py"


def _calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            yield node, (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))


def test_app_code_has_no_write_operations():
    """The app is read-only: no file writes, deletes or model dumps anywhere in app/."""
    for path in APP_FILES:
        if path == MANIFEST_WRITER:
            continue
        for node, name in _calls(path):
            assert name not in WRITE_CALLS, f"{path.name}:{node.lineno} calls {name}()"
            if name == "open":
                mode = node.args[1] if len(node.args) > 1 else next(
                    (k.value for k in node.keywords if k.arg == "mode"), None)
                assert isinstance(mode, ast.Constant) and set(mode.value) <= {"r", "b", "t"}, \
                    f"{path.name}:{node.lineno} opens a file with mode {ast.dump(mode) if mode else 'r'}"


def test_manifest_writer_only_writes_the_manifest():
    writes = [(node, name) for node, name in _calls(MANIFEST_WRITER) if name in WRITE_CALLS]
    assert [name for _, name in writes] == ["write_text"]
    target = writes[0][0].func.value
    assert isinstance(target, ast.Name) and target.id == "out"
    src = MANIFEST_WRITER.read_text(encoding="utf-8")
    assert "out = Path(out or models.MANIFEST_PATH)" in src
    assert "open(" not in src.replace('open(path, "rb")', "")


def test_app_never_imports_the_manifest_writer():
    for path in APP_FILES:
        if path.parent.name != "tools":
            assert not any("write_model_manifest" in m for m in _imports(path)), path


def test_requirements_pin_the_installed_app_packages():
    pins = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, ver = line.split("==")
            pins[name.strip().lower()] = ver.strip()
    for pkg in ("streamlit", "plotly", "scikit-learn", "pandas", "numpy", "shap", "joblib"):
        assert pins.get(pkg) == version(pkg), pkg
    assert pins["scikit-learn"] == "1.9.1"   # the saved models were made with it


def test_streamlit_config_is_light_and_has_no_secrets():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["theme"]["base"] == "light"
    assert cfg["browser"]["gatherUsageStats"] is False
    keys = [k.lower() for section in cfg.values() for k in section]
    for word in ("password", "token", "secret", "key"):
        assert not any(word in k for k in keys)
    assert not (ROOT / ".streamlit" / "secrets.toml").exists()


def test_app_title_and_subtitle_follow_decision_d2():
    src = (APP / "streamlit_app.py").read_text(encoding="utf-8")
    assert 'APP_TITLE = "Customer Intelligence Platform"' in src
    assert 'APP_SUBTITLE = "Customer Churn Prediction & Explainability"' in src
    for path in APP_FILES:
        assert "retention analytics" not in path.read_text(encoding="utf-8").lower(), path


@pytest.mark.parametrize("module", ["overview", "data_intelligence", "model_performance",
                                    "explainability", "comparison", "prediction_lab",
                                    "methodology"])
def test_each_view_has_title_and_render(module):
    mod = __import__(f"app.views.{module}", fromlist=["render", "TITLE"])
    assert callable(mod.render) and mod.TITLE
