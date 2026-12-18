"""Shared constants. Every experiment reads its settings from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("FR_RAW", ROOT / "data" / "raw"))
PROCESSED = Path(os.environ.get("FR_PROCESSED", ROOT / "data" / "processed"))
RESULTS = Path(os.environ.get("FR_RESULTS", ROOT / "results"))
SEED = 0

# 25 degradation levels, identical to the progress report, plus "clean".
DEGRADATIONS = {
    "blur": [1, 2, 3, 5],                  # Gaussian sigma, px
    "lowres": [0.5, 0.25, 0.125],          # shrink, then enlarge
    "jpeg": [90, 70, 50, 30, 20, 10],      # JPEG quality
    "shadow": [0.3, 0.5, 0.7, 0.9],        # one-sided shadow strength
    "dark": [1.5, 2.0, 3.0, 4.0],          # gamma
    "occlusion": [0.1, 0.2, 0.3, 0.4],     # fraction of face box covered
}
CONDITIONS = [("clean", 0)] + [(k, v) for k, vs in DEGRADATIONS.items() for v in vs]


def cond_name(kind, level):
    return "clean" if kind == "clean" else f"{kind}_{level:g}"
