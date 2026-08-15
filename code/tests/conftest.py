import sys
from pathlib import Path

# ponytail: make `notif_router` importable without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
