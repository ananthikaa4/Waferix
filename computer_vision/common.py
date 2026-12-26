"""Shared constants and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
MODELS = ROOT / "models"
RESULTS = ROOT / "experiments" / "results"

CLASSES = ["particle", "scratch", "crack", "pattern_irregularity", "missing_structure"]
UNKNOWN = "unknown_anomaly"

TILE = 512
STRIDE = 384

# BGR colours used on overlays; the frontend uses the same hues.
COLORS = {
    "particle": (180, 163, 79),
    "scratch": (58, 154, 224),
    "crack": (61, 87, 212),
    "pattern_irregularity": (74, 187, 168),
    "missing_structure": (180, 119, 154),
    UNKNOWN: (156, 125, 224),
}
