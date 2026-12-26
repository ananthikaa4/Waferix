"""Feature maps from the COCO-pretrained YOLOv8n backbone."""
from torch import nn
from ultralytics import YOLO


class YoloFeatures(nn.Module):
    def __init__(self, weights, layers=(2, 4), frozen=True):
        super().__init__()
        full = YOLO(str(weights)).model.model
        self.blocks = nn.ModuleList(list(full[:max(layers) + 1]))
        self.layers = set(layers)
        self.requires_grad_(not frozen)
        if frozen:
            self.eval()

    def forward(self, x):
        out = []
        for i, b in enumerate(self.blocks):
            x = b(x)
            if i in self.layers:
                out.append(x)
        return out
