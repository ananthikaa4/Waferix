"""End-to-end inference: preprocess, tile, detect, segment, find anomalies, measure.

    python -m computer_vision.pipeline IMAGE
"""
import json
import sys
import time

import cv2
import numpy as np
import torch

from inspection.measurements import measure
from inspection.severity import score

from .anomaly.evaluate import image_score
from .anomaly.patchcore import PatchCore
from .classification.model import DefectCNN, crop, explain, overlay_cam
from .common import CLASSES, COLORS, MODELS, UNKNOWN
from .detection.predict import Detector
from .preprocessing.pipeline import preprocess
from .preprocessing.tiling import stitch, tile_image
from .segmentation.evaluate import load_model, predict

VERSION = "1.0.0"


class Engine:
    def __init__(self, models=MODELS):
        conf = models / "detector_conf.txt"  # chosen on the validation split
        self.detector = Detector(models / "detector.pt", conf=float(conf.read_text()) if conf.exists() else 0.25)
        choice = models / "segmenter.txt"
        self.unet = load_model(models / (choice.read_text().strip() if choice.exists() else "unet_basic.pt"))
        self.classifier = DefectCNN()
        self.classifier.load_state_dict(torch.load(models / "classifier.pt", map_location="cpu", weights_only=True))
        ck = torch.load(models / "patchcore.pt", map_location="cpu", weights_only=True)
        self.anomaly = PatchCore(ck["bank"], ck["size"])
        self.threshold = ck["threshold"]

    def inspect(self, image, pixels_per_um=None, preprocessing="original"):
        t0 = time.time()
        img = preprocess(image, preprocessing)
        tiles = tile_image(img)
        detections = self.detector(img)
        seg = stitch([(x, y, predict(self.unet, p)) for x, y, p in tiles], img.shape)
        hmaps = [(x, y, self.anomaly.heatmap(p)) for x, y, p in tiles]
        heat = stitch(hmaps, img.shape)
        anomaly_score = max(image_score(m) for _, _, m in hmaps)

        defects, union = [], np.zeros(img.shape, np.uint8)
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            mask = np.zeros(img.shape, np.uint8)
            mask[y1:y2, x1:x2] = seg[y1:y2, x1:x2] > 0.5
            source = "unet"
            if mask.sum() < 10:  # segmentation found nothing: measure the box and say so
                mask[y1:y2, x1:x2], source = 1, "bounding_box"
            patch = crop(img, det["box"])
            probs, cam = explain(self.classifier, patch)
            defects.append(dict(det, mask=mask, mask_source=source, cam=overlay_cam(patch, cam),
                                classifier_type=CLASSES[int(probs.argmax())],
                                classifier_confidence=round(float(probs.max()), 4), anomaly_score=None))
        defects += self._unknown(img, heat, defects)

        for d in defects:
            d["measurements"] = measure(d["mask"], pixels_per_um)
            d["severity"], d["risk_level"], d["severity_factors"] = score(d["defect_type"], d["measurements"], img.shape)
            union[d["mask"] > 0] = 1
        defects.sort(key=lambda d: -d["severity"])
        return dict(image=img, defects=defects, seg=seg, heat=heat, union=union,
                    anomaly_score=round(anomaly_score, 4), anomaly_threshold=round(self.threshold, 4),
                    is_anomalous=bool(anomaly_score > self.threshold or defects),
                    latency_ms=int((time.time() - t0) * 1000))

    def _unknown(self, img, heat, known):
        """Anomalous regions that no supervised detection explains."""
        covered = np.zeros(img.shape, np.uint8)
        for d in known:
            x1, y1, x2, y2 = d["box"]
            covered[max(y1 - 12, 0):y2 + 12, max(x1 - 12, 0):x2 + 12] = 1
        # Close gaps so one irregular region (often scored mainly on its rim) is reported once.
        hot = cv2.morphologyEx((heat > self.threshold).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
        hot = cv2.drawContours(np.zeros_like(hot), cv2.findContours(hot, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(hot)
        out = []
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[k])
            mask = (labels == k).astype(np.uint8)
            if area < 150 or (mask & covered).sum() / area > 0.3:
                continue
            out.append(dict(defect_type=UNKNOWN, confidence=None, box=[x, y, x + w, y + h], mask=mask,
                            mask_source="patchcore", cam=None, classifier_type=None,
                            classifier_confidence=None, anomaly_score=round(float(heat[mask > 0].max()), 4)))
        return out


def mask_layer(result):
    """Transparent BGRA layer of the defect masks."""
    out = np.zeros((*result["image"].shape, 4), np.uint8)
    for d in result["defects"]:
        out[d["mask"] > 0] = (*COLORS[d["defect_type"]], 170)
    return out


def heat_layer(result):
    """Transparent BGRA anomaly heatmap; opacity grows with the score."""
    norm = np.clip(result["heat"] / (result["anomaly_threshold"] * 1.5), 0, 1)
    colour = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = (np.clip((norm - 0.3) / 0.5, 0, 1) * 180).astype(np.uint8)
    return np.dstack([colour, alpha])


def overlay(result):
    """Flattened annotated image for reports."""
    base = cv2.cvtColor(result["image"], cv2.COLOR_GRAY2BGR)
    layer = mask_layer(result)
    a = layer[..., 3:] / 255.0 * 0.7
    base = (base * (1 - a) + layer[..., :3] * a).astype(np.uint8)
    for i, d in enumerate(result["defects"], 1):
        x1, y1, x2, y2 = d["box"]
        c = COLORS[d["defect_type"]]
        cv2.rectangle(base, (x1, y1), (x2, y2), c, 2)
        cv2.putText(base, f"{i} {d['defect_type']}", (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, c, 1, cv2.LINE_AA)
    return base


if __name__ == "__main__":
    res = Engine().inspect(cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE))
    cv2.imwrite("overlay.png", overlay(res))
    print(json.dumps([{k: v for k, v in d.items() if k not in ("mask", "cam")} for d in res["defects"]], indent=1))
    print("anomaly", res["anomaly_score"], "threshold", res["anomaly_threshold"], "ms", res["latency_ms"])
