"""Train the U-Net on random crops with BCE, Dice, BCE+Dice or Focal loss.

    python -m computer_vision.segmentation.train --model basic --loss bce_dice
"""
import argparse
import json
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..common import DATA, MODELS, RESULTS
from ..preprocessing.normalization import normalize
from .evaluate import evaluate
from .unet import build


def load(split):
    d = DATA / "processed" / split
    names = sorted(p.name for p in (d / "images").glob("*.png"))
    imgs = [cv2.imread(str(d / "images" / n), 0) for n in names]
    masks = [(cv2.imread(str(d / "masks" / n), 0) > 0).astype(np.uint8) for n in names]
    return imgs, masks


def batch(imgs, masks, idx, crop, rng):
    xs, ys = [], []
    for i in idx:
        im, m = imgs[i], masks[i]
        h, w = im.shape
        yy, xx = np.nonzero(m)
        if len(yy) and rng.random() < 0.8:  # mostly centre crops on defects (class imbalance)
            k = rng.integers(len(yy))
            y = int(np.clip(yy[k] - rng.integers(crop), 0, h - crop))
            x = int(np.clip(xx[k] - rng.integers(crop), 0, w - crop))
        else:
            y, x = int(rng.integers(h - crop + 1)), int(rng.integers(w - crop + 1))
        im, m = im[y:y + crop, x:x + crop], m[y:y + crop, x:x + crop]
        k = int(rng.integers(4))
        im, m = np.rot90(im, k), np.rot90(m, k)
        if rng.random() < 0.5:
            im, m = im[:, ::-1], m[:, ::-1]
        xs.append(normalize(im.copy()))
        ys.append(m.astype(np.float32))
    return torch.from_numpy(np.stack(xs))[:, None], torch.from_numpy(np.stack(ys))[:, None]


def loss_fn(kind, logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    if kind == "bce":
        return bce.mean()
    if kind == "dice":
        return dice
    if kind == "focal":
        pt = torch.exp(-bce)
        return ((1 - pt) ** 2 * bce).mean() * 10
    return bce.mean() + dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["basic", "pretrained"], default="basic")
    ap.add_argument("--loss", choices=["bce", "dice", "bce_dice", "focal"], default="bce_dice")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    imgs, masks = load("train")
    val = load("validation")
    model = build(a.model, MODELS / "pretrained" / "yolov8n.pt")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = len(imgs) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs)
    best, history = 0.0, []
    out = MODELS / f"unet_{a.model}.pt"
    for epoch in range(a.epochs):
        model.train()
        order, total, t0 = rng.permutation(len(imgs)), 0.0, time.time()
        for s in range(steps):
            x, y = batch(imgs, masks, order[s * a.batch:(s + 1) * a.batch], a.crop, rng)
            opt.zero_grad()
            loss = loss_fn(a.loss, model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        m = evaluate(model, val[0][:60], val[1][:60])
        history.append(dict(epoch=epoch + 1, loss=total / steps, val_dice=m["dice"], seconds=time.time() - t0))
        print(history[-1], flush=True)
        if m["dice"] >= best:
            best = m["dice"]
            torch.save({"kind": a.model, "loss": a.loss, "state": model.state_dict()}, out)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"history_unet_{a.model}.json").write_text(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
