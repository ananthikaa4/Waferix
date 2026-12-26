"""Synthetic SEM-style wafer image generator with pixel-exact ground truth.

    python -m computer_vision.data.synthetic

Images are simulated, not captured on a microscope. They exist so the whole
pipeline can be trained and tested; replace them with real data for real use.
"""
import argparse
import csv
import json

import cv2
import numpy as np

from ..common import CLASSES, DATA, TILE

PATTERNS = ["lines", "vias", "blocks"]
UNSEEN = ["residue_stain", "pit_cluster"]  # never used for supervised training
FG, BG = 150, 70


def _layout(kind, size, dx, dy):
    """Binary design pattern (255 = raised structure)."""
    m = np.zeros((size, size), np.uint8)
    if kind == "lines":
        for x in range(dx % 48 - 48, size, 48):
            cv2.rectangle(m, (x, 0), (x + 22, size), 255, -1)
    elif kind == "vias":
        for y in range(dy % 56 - 56, size + 56, 56):
            for x in range(dx % 56 - 56, size + 56, 56):
                cv2.circle(m, (x, y), 15, 255, -1, cv2.LINE_AA)
    else:
        for y in range(dy % 72 - 72, size, 72):
            for x in range(dx % 96 - 96, size, 96):
                cv2.rectangle(m, (x, y), (x + 66, y + 22), 255, -1)
                cv2.rectangle(m, (x + 20, y + 34), (x + 86, y + 54), 255, -1)
    return m


def _shade(layout):
    """Turn a layout into a SEM-like grey image with bright feature edges."""
    base = np.where(layout > 127, FG, BG).astype(np.float32)
    edge = cv2.morphologyEx(layout, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return base + cv2.GaussianBlur(edge.astype(np.float32), (5, 5), 1) * 0.22


def _blob(size, cx, cy, r, rng, rough=0.35):
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    rad = r * (1 + rng.uniform(-rough, rough, 16))
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    m = np.zeros((size, size), np.uint8)
    cv2.fillPoly(m, [pts], 255)
    return m


def _walk(rng, start, heading, steps, step, jitter):
    pts = [start]
    for _ in range(steps):
        heading += rng.normal(0, jitter)
        x, y = pts[-1]
        pts.append((x + step * np.cos(heading), y + step * np.sin(heading)))
    return np.array(pts, np.int32)


def add_defect(img, layout, kind, rng):
    """Draw one defect into img (float32) and return its mask."""
    s = img.shape[0]
    cx, cy = (int(v) for v in rng.integers(60, s - 60, 2))
    mask = np.zeros((s, s), np.uint8)
    if kind == "particle":
        mask = _blob(s, cx, cy, rng.uniform(7, 22), rng)
        soft = cv2.GaussianBlur(mask, (5, 5), 1.2).astype(np.float32) / 255
        tex = cv2.GaussianBlur(rng.normal(0, 40, (s, s)).astype(np.float32), (5, 5), 1)
        img[:] = img * (1 - soft) + (rng.uniform(205, 240) + tex) * soft
    elif kind == "scratch":
        pts = _walk(rng, (cx, cy), rng.uniform(0, 2 * np.pi), int(rng.integers(8, 18)), 14, 0.06)
        cv2.polylines(mask, [pts], False, 255, int(rng.integers(3, 6)), cv2.LINE_8)
        img[mask > 0] = rng.choice([222.0, 232.0]) + rng.normal(0, 8, int((mask > 0).sum()))
    elif kind == "crack":
        heading = rng.uniform(0, 2 * np.pi)
        pts = _walk(rng, (cx, cy), heading, int(rng.integers(10, 18)), 8, 0.55)
        cv2.polylines(mask, [pts], False, 255, 3, cv2.LINE_8)
        fork = tuple(pts[len(pts) // 2])
        branch = _walk(rng, fork, heading + rng.choice([-1.2, 1.2]), 6, 7, 0.4)
        cv2.polylines(mask, [branch], False, 255, 2, cv2.LINE_8)
        img[mask > 0] = 15 + rng.normal(0, 5, int((mask > 0).sum()))
    elif kind == "pattern_irregularity":
        # Local lithography distortion: warp and bridge neighbouring structures.
        r = int(rng.integers(30, 48))
        region = _blob(s, cx, cy, r, rng, 0.2)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        fall = np.clip(1 - np.hypot(xx - cx, yy - cy) / r, 0, 1).astype(np.float32)
        amp, ph = rng.uniform(16, 24), rng.uniform(0, 6)
        warped = cv2.remap(layout, xx + amp * fall * np.sin(yy / 6 + ph),
                           yy + amp * fall * np.cos(xx / 7 + ph), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
        ys, xs = np.nonzero(layout[max(cy - r, 0):cy + r, max(cx - r, 0):cx + r])
        if len(ys):
            a, b = rng.integers(0, len(ys), 2)
            off = np.array([max(cx - r, 0), max(cy - r, 0)])
            cv2.line(warped, tuple((off + (xs[a], ys[a])).tolist()),
                     tuple((off + (xs[b], ys[b])).tolist()), 255, 9)
        warped[region == 0] = layout[region == 0]
        mask = ((cv2.absdiff(warped, layout) > 100) * 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        img[mask > 0] = _shade(warped)[mask > 0]
    elif kind == "missing_structure":
        n, labels = cv2.connectedComponents((layout > 127).astype(np.uint8))
        ys, xs = np.nonzero(layout[60:s - 60, 60:s - 60] > 127)
        i = rng.integers(0, len(ys))
        y, x = ys[i] + 60, xs[i] + 60
        comp = (labels == labels[y, x]).astype(np.uint8) * 255
        window = _blob(s, int(x), int(y), rng.uniform(24, 36), rng, 0.15)
        mask = cv2.bitwise_and(comp, window)
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
        img[mask > 0] = BG
    elif kind == "residue_stain":
        mask = _blob(s, cx, cy, rng.uniform(40, 75), rng, 0.3)
        soft = cv2.GaussianBlur(mask, (31, 31), 9).astype(np.float32) / 255
        img[:] = img * (1 - 0.55 * soft)
    elif kind == "pit_cluster":
        for _ in range(int(rng.integers(30, 55))):
            px, py = rng.normal((cx, cy), 24)
            cv2.circle(mask, (int(px), int(py)), int(rng.integers(2, 4)), 255, -1)
        img[mask > 0] = 25
    return mask


def make_image(rng, pattern, defects, brightness=0.0, noise=7.0, size=TILE):
    """Return (uint8 grey image, [(kind, mask), ...])."""
    dx, dy = (int(v) for v in rng.integers(0, 2000, 2))
    layout = _layout(pattern, size, dx, dy)
    img = _shade(layout)
    found = []
    for kind in defects:
        for _ in range(5):  # retry if the defect is too small or overlaps another
            trial = img.copy()
            mask = add_defect(trial, layout, kind, rng)
            if (mask > 0).sum() > 60 and not any((mask & m).any() for _, m in found):
                img = trial
                found.append((kind, mask))
                break
    low = cv2.resize(rng.normal(0, 4, (9, 9)).astype(np.float32), (size, size))
    img = cv2.GaussianBlur(img, (3, 3), 0.8) + brightness + low
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), found


def yolo_lines(found):
    lines = []
    for kind, mask in found:
        x, y, w, h = cv2.boundingRect(mask)
        s = mask.shape[0]
        lines.append(f"{CLASSES.index(kind)} {(x + w / 2) / s:.6f} {(y + h / 2) / s:.6f} {w / s:.6f} {h / s:.6f}")
    return "\n".join(lines)


def build(wafers=100, per_wafer=10, seed=7):
    rng = np.random.default_rng(seed)
    proc = DATA / "processed"
    ids = rng.permutation(wafers)
    n_train, n_val = int(wafers * 0.7), int(wafers * 0.15)
    split_of = {int(w): ("train" if i < n_train else "validation" if i < n_train + n_val else "test")
                for i, w in enumerate(ids)}
    for split in ("train", "validation", "test"):
        for sub in ("images", "labels", "masks"):
            (proc / split / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    # Split is by wafer, so images sharing process conditions never cross splits.
    for w in range(wafers):
        split = split_of[w]
        brightness, noise = rng.uniform(-12, 12), rng.uniform(5, 10)
        for i in range(per_wafer):
            pattern = PATTERNS[int(rng.integers(3))]
            n = int(rng.choice([0, 1, 2, 3], p=[0.12, 0.45, 0.28, 0.15]))
            kinds = [CLASSES[int(k)] for k in rng.integers(0, len(CLASSES), n)]
            img, found = make_image(rng, pattern, kinds, brightness, noise)
            name = f"WAF-{w:03d}_{i:02d}"
            cv2.imwrite(str(proc / split / "images" / f"{name}.png"), img)
            (proc / split / "labels" / f"{name}.txt").write_text(yolo_lines(found))
            # Mask pixel value = class index + 1.
            sem = np.zeros(img.shape, np.uint8)
            for kind, m in found:
                sem[m > 0] = CLASSES.index(kind) + 1
            cv2.imwrite(str(proc / split / "masks" / f"{name}.png"), sem)
            rows.append(dict(image_id=name, image_path=f"processed/{split}/images/{name}.png",
                             wafer_id=f"WAF-{w:03d}", batch_id=f"BATCH-{w // 10:02d}", equipment_id="",
                             defect_type="|".join(sorted({k for k, _ in found})),
                             is_anomalous=int(bool(found)),
                             annotation_path=f"processed/{split}/labels/{name}.txt",
                             image_source="synthetic"))

    # Anomaly set: normal-only training, then normal / known / unseen for testing.
    for group, count in (("train_good", 150), ("val_good", 40), ("test_good", 60),
                         ("test_known", 60), ("test_unseen", 60)):
        d = proc / "anomaly" / group
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            kinds = []
            if group == "test_known":
                kinds = [CLASSES[i % len(CLASSES)]]
            elif group == "test_unseen":
                kinds = [UNSEEN[i % len(UNSEEN)]]
            img, found = make_image(rng, PATTERNS[i % 3], kinds, rng.uniform(-12, 12), rng.uniform(5, 10))
            cv2.imwrite(str(d / f"{i:03d}.png"), img)
            if found:
                cv2.imwrite(str(d / f"{i:03d}_mask.png"), np.max([m for _, m in found], axis=0))

    with open(DATA / "dataset_manifest.csv", "w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    (proc / "detect.yaml").write_text(json.dumps(  # JSON is valid YAML
        {"path": str(proc), "train": "train/images", "val": "validation/images",
         "test": "test/images", "names": dict(enumerate(CLASSES))}))
    samples(rng)
    print(f"wrote {len(rows)} supervised images to {proc}")


def samples(rng):
    """Demo images for the dashboard, including one large image that exercises tiling."""
    d = DATA / "samples"
    d.mkdir(parents=True, exist_ok=True)
    for i, kind in enumerate(CLASSES + UNSEEN):
        img, _ = make_image(rng, PATTERNS[i % 3], [kind])
        cv2.imwrite(str(d / f"{kind}.png"), img)
    img, _ = make_image(rng, "vias", [])
    cv2.imwrite(str(d / "clean.png"), img)
    img, _ = make_image(rng, "blocks", ["particle", "scratch", "crack"])
    cv2.imwrite(str(d / "multi_defect.png"), img)
    img, _ = make_image(rng, "lines", CLASSES * 2 + ["residue_stain"], size=1536)
    cv2.imwrite(str(d / "large_1536px.png"), img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wafers", type=int, default=100)
    ap.add_argument("--per-wafer", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    build(a.wafers, a.per_wafer, a.seed)
