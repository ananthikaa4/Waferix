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
    "particle": (237, 140, 51),
    "scratch": (36, 102, 231),
    "crack": (136, 168, 0),
    "pattern_irregularity": (5, 142, 210),
    "missing_structure": (139, 77, 226),
    UNKNOWN: (239, 135, 152),
}
