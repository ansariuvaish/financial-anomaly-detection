from functools import lru_cache
from pathlib import Path

import joblib

BASE = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def load_bundle():
    return joblib.load(BASE / "models" / "bundle.joblib")
