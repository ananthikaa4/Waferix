"""Build the PatchCore memory bank and calibrate its threshold on normal images.

    python -m computer_vision.anomaly.train
"""
import numpy as np
import torch

from ..common import MODELS
from .evaluate import image_score, load
from .patchcore import PatchCore


def main():
    model = PatchCore()
    model.fit([img for img, _ in load("train_good")])
    # The threshold uses held-out normal images only, never test data.
    scores = [image_score(model.heatmap(img)) for img, _ in load("val_good")]
    threshold = float(np.max(scores) * 1.05)
    torch.save({"bank": model.bank, "threshold": threshold, "size": model.ex.size}, MODELS / "patchcore.pt")
    print(f"bank={tuple(model.bank.shape)} threshold={threshold:.3f}")


if __name__ == "__main__":
    main()
