"""Small CNN that classifies a defect crop, with Grad-CAM explanations."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common import CLASSES
from ..preprocessing.normalization import normalize

SIZE = 96


def crop(img, box, pad=0.4):
    x1, y1, x2, y2 = box
    side = int(max(x2 - x1, y2 - y1) * (1 + pad)) + 8
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    big = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_REFLECT)
    y0, x0 = int(cy + side - side // 2), int(cx + side - side // 2)
    return cv2.resize(big[y0:y0 + side, x0:x0 + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class DefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers, c = [], 1
        for o in (24, 48, 96, 128):
            layers.append(nn.Sequential(nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                        nn.ReLU(), nn.MaxPool2d(2)))
            c = o
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(c, len(CLASSES))

    def forward(self, x):
        return self.head(self.features(x).mean((2, 3)))


def explain(model, patch):
    """Return (class probabilities, Grad-CAM map in 0..1) for one crop."""
    model.eval()
    x = torch.from_numpy(normalize(patch))[None, None]
    # One conv stage before the end keeps a 12x12 map, which is readable.
    a = model.features[:3](x).requires_grad_(True)
    logits = model.head(model.features[3:](a).mean((2, 3)))
    grad = torch.autograd.grad(logits[0, logits.argmax()], a)[0]
    cam = F.relu((grad.mean((2, 3), keepdim=True) * a).sum(1))[0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    return logits.softmax(1)[0].detach().numpy(), cv2.resize(cam, (SIZE, SIZE))


def overlay_cam(patch, cam):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.addWeighted(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), 0.6, heat, 0.4, 0)
