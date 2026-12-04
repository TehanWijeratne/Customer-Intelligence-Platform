import sys
from pathlib import Path

# Let tests import the package in src/ without installing it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
