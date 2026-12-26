"""Side-by-side image of every preprocessing configuration.

    python -m computer_vision.preprocessing.compare datasets/samples/crack.png
"""
import sys

import cv2
import numpy as np

from ..common import RESULTS
from .pipeline import CONFIGS, preprocess


def comparison(img):
    panels = []
    for name in CONFIGS:
        p = preprocess(img, name).copy()
        cv2.rectangle(p, (0, 0), (170, 30), 0, -1)
        cv2.putText(p, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 1, cv2.LINE_AA)
        panels.append(p)
    return np.hstack(panels)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "preprocessing_comparison.png"
    cv2.imwrite(str(out), comparison(cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)))
    print(out)
