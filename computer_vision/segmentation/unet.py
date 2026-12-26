"""U-Net: a basic version and one with a pretrained (COCO YOLOv8n) encoder."""
import torch
from torch import nn
from torch.nn import functional as F

from ..anomaly.backbone import YoloFeatures


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class UNet(nn.Module):
    """Encoder, decoder and skip connections. Output is one defect logit per pixel."""

    def __init__(self, base=16):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 8]
        self.down = nn.ModuleList([block(i, o) for i, o in zip([1] + ch[:-1], ch)])
        self.up = nn.ModuleList([block(ch[k] + ch[k + 1] if k == 3 else ch[k] + ch[k], ch[max(k - 1, 0)])
                                 for k in range(3, -1, -1)])
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        skips = []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        for layer, skip in zip(self.up, skips[-2::-1]):
            x = layer(torch.cat([F.interpolate(x, size=skip.shape[2:], mode="bilinear"), skip], 1))
        return self.head(x)


class PretrainedUNet(nn.Module):
    """U-Net decoder on top of the pretrained YOLOv8n backbone."""

    def __init__(self, weights):
        super().__init__()
        self.encoder = YoloFeatures(weights, layers=(0, 2, 4, 6, 9), frozen=False)
        self.up3 = block(256 + 128, 96)
        self.up2 = block(96 + 64, 64)
        self.up1 = block(64 + 32, 32)
        self.up0 = block(32 + 16, 16)
        self.full = block(16 + 1, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        raw = (x * 0.22 + 0.45).clamp(0, 1)  # the backbone expects values in 0..1
        f0, f1, f2, f3, f4 = self.encoder(raw.repeat(1, 3, 1, 1))
        y = f4
        for layer, skip in ((self.up3, f3), (self.up2, f2), (self.up1, f1), (self.up0, f0), (self.full, x)):
            y = layer(torch.cat([F.interpolate(y, size=skip.shape[2:], mode="bilinear"), skip], 1))
        return self.head(y)


def build(kind, pretrained_weights=None):
    return UNet() if kind == "basic" else PretrainedUNet(pretrained_weights)
