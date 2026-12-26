"""Anomaly metrics: image AUROC / AP, pixel AUROC / AP and AUPRO."""
import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..common import DATA


def load(group):
    d = DATA / "processed" / "anomaly" / group
    paths = sorted(p for p in d.glob("*.png") if not p.stem.endswith("_mask"))
    out = []
    for p in paths:
        mp = d / f"{p.stem}_mask.png"
        m = cv2.imread(str(mp), 0) if mp.exists() else None
        img = cv2.imread(str(p), 0)
        out.append((img, np.zeros_like(img) if m is None else m))
    return out


def aupro(maps, masks, max_fpr=0.3, steps=100):
    """Area under the per-region-overlap curve up to max_fpr, normalised to 0..1."""
    regions = []
    for i, m in enumerate(masks):
        n, lab = cv2.connectedComponents((m > 0).astype(np.uint8))
        regions += [(i, lab == k) for k in range(1, n)]
    neg = np.concatenate([s[m == 0] for s, m in zip(maps, masks)])
    fprs = np.linspace(max_fpr, 0, steps)
    thrs = np.quantile(neg, 1 - fprs)
    pro = [np.mean([(maps[i][r] > t).mean() for i, r in regions]) for t in thrs]
    return float(np.trapezoid(pro[::-1], fprs[::-1]) / max_fpr)


def image_score(hmap):
    return float(np.quantile(hmap, 0.999))


def evaluate(model, good, bad):
    data = good + bad
    maps = [model.heatmap(img) for img, _ in data]
    masks = [m for _, m in data]
    y = [0] * len(good) + [1] * len(bad)
    s = [image_score(m) for m in maps]
    small = lambda a: cv2.resize(a, (128, 128), interpolation=cv2.INTER_NEAREST)
    px_s = np.stack([small(m) for m in maps]).ravel()
    px_y = np.stack([small(m) for m in masks]).ravel() > 0
    return dict(image_auroc=float(roc_auc_score(y, s)), image_ap=float(average_precision_score(y, s)),
                pixel_auroc=float(roc_auc_score(px_y, px_s)),
                pixel_ap=float(average_precision_score(px_y, px_s)),
                aupro=aupro([small(m) for m in maps], [small(m) for m in masks]))
