import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Let app tests import `app` (repository root), `churn` (src/) and app_helpers.
for p in (ROOT, ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


# --------------------------------------------------------------------------- local-only files
# Some tests need files that are deliberately kept out of the public repository:
# - needs_internal_cases: the internal Stage 3 cases (`local_cases.csv`), used to check
#   the optional internal-case check and that no case value is ever displayed;
# - needs_raw_data: the raw Kaggle files in data/raw/ (the manifest writer needs them).
# Where the files are missing, these tests are reported as skipped with the reason.
# With CIP_REQUIRE_INTERNAL=1 a missing file makes them fail instead, so on the
# development machine nothing can be skipped quietly.
import os  # noqa: E402

import pytest  # noqa: E402

LOCAL_ONLY = {
    "needs_internal_cases": (
        [ROOT / f"reports/explainability/experiment_{e}/tables/local_cases.csv" for e in "ab"],
        "the internal Stage 3 cases are kept out of the public repository"),
    "needs_raw_data": (
        [ROOT / "data/raw/customer_churn_dataset-training-master.csv",
         ROOT / "data/raw/customer_churn_dataset-testing-master.csv"],
        "the raw Kaggle files are not in the repository (see data/README.md)"),
}


def pytest_configure(config):
    for name, (_, why) in LOCAL_ONLY.items():
        config.addinivalue_line("markers", f"{name}: needs local-only files ({why})")


def pytest_runtest_setup(item):
    for name, (files, why) in LOCAL_ONLY.items():
        if item.get_closest_marker(name) is None:
            continue
        missing = [p.relative_to(ROOT).as_posix() for p in files if not p.is_file()]
        if not missing:
            continue
        msg = f"{name}: {', '.join(missing)} not in this copy; {why}"
        if os.environ.get("CIP_REQUIRE_INTERNAL") == "1":
            pytest.fail(f"CIP_REQUIRE_INTERNAL=1 but {msg}", pytrace=False)
        pytest.skip(msg)
