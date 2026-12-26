"""Prototype risk estimate, 0-100. Not validated against engineering criteria.

Weights live in experiments/configs/severity.json.
"""
import json
import math

from computer_vision.common import ROOT

CONFIG = json.loads((ROOT / "experiments" / "configs" / "severity.json").read_text())


def score(defect_type: str, m: dict, image_shape, config=CONFIG):
    h, w = image_shape[:2]
    area = min(math.sqrt(m["area_px"] / (h * w) / config["area_saturation_fraction"]), 1.0)
    category = config["category"].get(defect_type, 0.7)
    geometry = max(1 - m["circularity"], 0.0)
    cx, cy = m["centroid"]
    # Placeholder location term: nearer the image centre scores higher.
    location = 1 - min(math.hypot(cx - w / 2, cy - h / 2) / math.hypot(w / 2, h / 2), 1.0)
    parts = dict(area=area, category=category, geometry=geometry, location=location)
    value = round(100 * sum(config["weights"][k] * v for k, v in parts.items()), 1)
    band = "high" if value >= config["bands"]["high"] else "medium" if value >= config["bands"]["medium"] else "low"
    return value, band, {k: round(v, 3) for k, v in parts.items()}
