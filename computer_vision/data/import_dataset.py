"""Convert a folder of real images + binary defect masks into the training layout.

    python -m computer_vision.data.import_dataset --images DIR --masks DIR \
        --class scratch --split train --source kolektorsdd2 --mask-suffix _GT

Works for KolektorSDD2 (masks named <image>_GT.png) and MVTec AD ground truth
(masks named <image>_mask.png). Check each dataset's licence before using it.
Images with a missing or empty mask are imported as defect-free.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from ..common import CLASSES, DATA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--class", dest="cls", choices=CLASSES, required=True)
    ap.add_argument("--split", choices=["train", "validation", "test"], required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--mask-suffix", default="_mask")
    a = ap.parse_args()
    out = DATA / "processed" / a.split
    for sub in ("images", "labels", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(a.images.glob("*.png")) + sorted(a.images.glob("*.jpg")):
        if path.stem.endswith(a.mask_suffix):
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("skipping unreadable", path.name)
            continue
        h, w = img.shape
        m = cv2.imread(str(a.masks / f"{path.stem}{a.mask_suffix}.png"), cv2.IMREAD_GRAYSCALE)
        m = np.zeros_like(img) if m is None else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        n, _, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8))
        labels = [f"{CLASSES.index(a.cls)} {(x + bw / 2) / w} {(y + bh / 2) / h} {bw / w} {bh / h}"
                  for x, y, bw, bh, area in stats[1:] if area > 10]
        name = f"{a.source}_{path.stem}"
        cv2.imwrite(str(out / "images" / f"{name}.png"), img)
        cv2.imwrite(str(out / "masks" / f"{name}.png"), ((m > 0) * (CLASSES.index(a.cls) + 1)).astype(np.uint8))
        (out / "labels" / f"{name}.txt").write_text("\n".join(labels))
        rows.append(dict(image_id=name, image_path=f"processed/{a.split}/images/{name}.png", wafer_id="",
                         batch_id="", equipment_id="", defect_type=a.cls if labels else "",
                         is_anomalous=int(bool(labels)),
                         annotation_path=f"processed/{a.split}/labels/{name}.txt", image_source=a.source))
    manifest = DATA / "dataset_manifest.csv"
    new = not manifest.exists()
    if rows:
        with open(manifest, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                wr.writeheader()
            wr.writerows(rows)
    print(f"imported {len(rows)} images into {out}")


if __name__ == "__main__":
    main()
