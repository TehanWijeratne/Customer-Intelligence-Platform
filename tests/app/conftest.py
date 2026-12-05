import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Let app tests import `app` (repository root), `churn` (src/) and app_helpers.
for p in (ROOT, ROOT / "src", Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
