"""PatchCore and PaDiM on pretrained local features.

PatchCore (Roth et al., 2022): keep a coreset of normal patch features and score
new patches by their distance to the nearest one.
PaDiM (Defard et al., 2021): fit a Gaussian per patch position and score by
Mahalanobis distance.
"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..common import MODELS
from .backbone import YoloFeatures


class Extractor:
    def __init__(self, size=384):
        self.size = size
        self.net = YoloFeatures(MODELS / "pretrained" / "yolov8n.pt")

    @torch.inference_mode()
    def __call__(self, img):
        x = torch.from_numpy(cv2.resize(img, (self.size, self.size)).astype(np.float32) / 255)
        f2, f4 = self.net(x[None, None].repeat(1, 3, 1, 1))
        f4 = F.interpolate(f4, size=f2.shape[2:], mode="bilinear")
        f = torch.cat([f2, f4], 1)
        f = F.avg_pool2d(f, 3, 1, 1)  # locally aware patch features
        return f[0].permute(1, 2, 0).reshape(-1, f.shape[1]), f.shape[2:]


def coreset(feats, n, seed=0):
    """Greedy k-center subsampling in a random projection."""
    g = torch.Generator().manual_seed(seed)
    if len(feats) > 30000:
        feats = feats[torch.randperm(len(feats), generator=g)[:30000]]
    proj = feats @ torch.randn(feats.shape[1], 32, generator=g)
    chosen = [0]
    dist = ((proj - proj[0]) ** 2).sum(1)
    for _ in range(min(n, len(feats)) - 1):
        i = int(dist.argmax())
        chosen.append(i)
        dist = torch.minimum(dist, ((proj - proj[i]) ** 2).sum(1))
    return feats[chosen]


def _to_map(scores, grid, shape):
    m = scores.reshape(grid).numpy().astype(np.float32)
    m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(m, (0, 0), 4)


class PatchCore:
    def __init__(self, bank=None, size=384):
        self.ex = Extractor(size)
        self.bank = bank

    def fit(self, images, n=4000):
        self.bank = coreset(torch.cat([self.ex(im)[0] for im in images]), n)

    @torch.inference_mode()
    def heatmap(self, img):
        f, grid = self.ex(img)
        d = torch.cat([torch.cdist(chunk, self.bank).min(1).values for chunk in f.split(2048)])
        return _to_map(d, grid, img.shape)


class PaDiM:
    def __init__(self, size=384, dims=64):
        self.ex = Extractor(size)
        self.dims = dims

    def fit(self, images):
        feats = [self.ex(im)[0] for im in images]
        g = torch.Generator().manual_seed(0)
        self.idx = torch.randperm(feats[0].shape[1], generator=g)[:self.dims]  # random channel subset
        x = torch.stack([f[:, self.idx] for f in feats])  # N, P, D
        self.mean = x.mean(0)
        c = (x - self.mean).permute(1, 2, 0)
        cov = c @ c.transpose(1, 2) / (len(images) - 1) + 0.01 * torch.eye(x.shape[2])
        self.inv = torch.linalg.inv(cov)

    @torch.inference_mode()
    def heatmap(self, img):
        f, grid = self.ex(img)
        d = f[:, self.idx] - self.mean
        s = torch.einsum("pd,pde,pe->p", d, self.inv, d).clamp(min=0).sqrt()
        return _to_map(s, grid, img.shape)
