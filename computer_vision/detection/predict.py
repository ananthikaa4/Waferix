"""Tiled detection with boxes mapped back to the original image."""
import cv2

from ..common import CLASSES
from ..preprocessing.tiling import tile_image


class Detector:
    def __init__(self, weights, imgsz=384, conf=0.25, iou=0.5):
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        if str(weights).endswith(".onnx"):
            from ultralytics import YOLO
            self.model = YOLO(str(weights), task="detect")
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(weights))

    def __call__(self, img):
        h, w = img.shape
        found = []
        for x, y, patch in tile_image(img):
            r = self.model.predict(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), imgsz=self.imgsz,
                                   conf=self.conf, iou=self.iou, verbose=False, device="cpu")[0]
            for box, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                x1, y1 = max(int(box[0]) + x, 0), max(int(box[1]) + y, 0)
                x2, y2 = min(int(round(box[2])) + x, w), min(int(round(box[3])) + y, h)
                if x2 > x1 and y2 > y1:
                    found.append(dict(defect_type=CLASSES[int(cls)], confidence=round(conf, 4),
                                      box=[x1, y1, x2, y2]))
        return merge(found)


def merge(dets):
    """Join same-class boxes that overlap, including pieces cut by tile borders."""
    out = []
    for d in sorted(dets, key=lambda d: -d["confidence"]):
        for k in out:
            if k["defect_type"] != d["defect_type"]:
                continue
            a, b = k["box"], d["box"]
            inter = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
            area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
            if inter / min(area(a), area(b)) > 0.45:
                k["box"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                break
        else:
            out.append(dict(d, box=list(d["box"])))
    return out
