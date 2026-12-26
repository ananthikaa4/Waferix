"""Train the defect-crop classifier.

    python -m computer_vision.classification.train
"""
import argparse
import json

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..common import DATA, MODELS, RESULTS
from ..preprocessing.normalization import normalize
from .model import DefectCNN, crop


def crops(split, rng=None, jitter=0):
    d = DATA / "processed" / split
    xs, ys = [], []
    for label in sorted((d / "labels").glob("*.txt")):
        img = cv2.imread(str(d / "images" / f"{label.stem}.png"), 0)
        h, w = img.shape
        for line in label.read_text().splitlines():
            c, cx, cy, bw, bh = line.split()
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            for _ in range(3 if jitter else 1):  # jitter mimics imperfect detector boxes
                dx, dy, s = (rng.uniform(-jitter, jitter, 3) if jitter else (0, 0, 0))
                box = (int(cx + dx * bw - bw * (1 + s) / 2), int(cy + dy * bh - bh * (1 + s) / 2),
                       int(cx + dx * bw + bw * (1 + s) / 2), int(cy + dy * bh + bh * (1 + s) / 2))
                xs.append(crop(img, box))
                ys.append(int(c))
    return np.stack(xs), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x, y = crops("train", rng, 0.12)
    tx, ty = crops("test")
    model = DefectCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    history = []
    for epoch in range(a.epochs):
        model.train()
        order = rng.permutation(len(x))
        total = 0
        for idx in np.array_split(order, max(len(x) // 48, 1)):
            b = x[idx]
            b = np.rot90(b, int(rng.integers(4)), (1, 2)).copy()
            opt.zero_grad()
            loss = F.cross_entropy(model(torch.from_numpy(normalize(b))[:, None]), torch.from_numpy(y[idx]))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            pred = model(torch.from_numpy(normalize(tx))[:, None]).argmax(1).numpy()
        history.append(dict(epoch=epoch + 1, loss=total / len(x), test_accuracy=float((pred == ty).mean())))
        print(history[-1], flush=True)
    torch.save(model.state_dict(), MODELS / "classifier.pt")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "history_classifier.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
