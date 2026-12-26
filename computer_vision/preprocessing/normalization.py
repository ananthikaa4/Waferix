"""One normalisation config, used by both training and inference."""
import numpy as np

MEAN, STD = 0.45, 0.22


def normalize(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0 - MEAN) / STD


def stretch(img):
    """Percentile intensity normalisation that stays uint8."""
    lo, hi = np.percentile(img, (0.5, 99.5))
    return np.clip((img - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
