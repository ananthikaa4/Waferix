"""Pixel metrics: Dice, IoU, precision and recall (pooled over all pixels)."""
import numpy as np
import torch

from ..preprocessing.normalization import normalize


@torch.inference_mode()
def predict(model, img):
    model.eval()
    h, w = img.shape
    x = normalize(img)
    x = np.pad(x, ((0, -h % 16), (0, -w % 16)), mode="reflect")
    return torch.sigmoid(model(torch.from_numpy(x)[None, None]))[0, 0, :h, :w].numpy()


def evaluate(model, imgs, masks, thr=0.5):
    tp = fp = fn = 0
    for im, gt in zip(imgs, masks):
        pred, gt = predict(model, im) > thr, gt > 0
        tp += int((pred & gt).sum())
        fp += int((pred & ~gt).sum())
        fn += int((~pred & gt).sum())
    return dict(dice=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def load_model(path):
    from ..common import MODELS
    from .unet import build
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build(ck["kind"], MODELS / "pretrained" / "yolov8n.pt")
    model.load_state_dict(ck["state"])
    return model.eval()
