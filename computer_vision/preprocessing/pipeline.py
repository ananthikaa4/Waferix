"""Named preprocessing configurations, independent of any model."""
from .denoising import gaussian, median
from .enhancement import clahe, to_gray
from .normalization import stretch

CONFIGS = {
    "original": [],
    "gaussian": [gaussian],
    "median": [median],
    "clahe": [clahe],
    "normalized": [stretch],
}


def preprocess(img, config="original"):
    img = to_gray(img)
    for step in CONFIGS[config]:
        img = step(img)
    return img
