"""Render docs/pipeline.gif: one sample taken through each inference stage.

    python -m docs.make_pipeline_gif

Every frame is drawn from the engine's real outputs for that image.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from computer_vision.common import COLORS, DATA, ROOT, TILE
from computer_vision.pipeline import Engine, heat_layer, mask_layer
from computer_vision.preprocessing.tiling import _starts

SIZE = 560
FRAMES = 12  # per stage
STAGES = [
    ("INPUT", "Validated, decoded to grayscale"),
    ("TILING", "512 px tiles, stride 384"),
    ("DETECTION", "YOLOv8n, boxes merged across tiles"),
    ("SEGMENTATION", "U-Net mask inside each box"),
    ("ANOMALY", "PatchCore distance to normal patches"),
    ("MEASUREMENT", "Geometry and severity per defect"),
]
OLIVE, BEIGE, INK = (200, 214, 144), (241, 235, 221), (20, 22, 14)
FONT = ImageFont.load_default(15)
SMALL = ImageFont.load_default(13)


def over(base, layer, alpha):
    """Alpha-blend a BGRA layer onto an RGB float image."""
    rgb = cv2.cvtColor(cv2.resize(layer[..., :3], (SIZE, SIZE)), cv2.COLOR_BGR2RGB).astype(np.float32)
    a = cv2.resize(layer[..., 3], (SIZE, SIZE)).astype(np.float32)[..., None] / 255 * alpha
    return base * (1 - a) + rgb * a


def rgb(bgr):
    return bgr[2], bgr[1], bgr[0]


def label(d, xy, text, color):
    w = d.textlength(text, font=SMALL) + 12
    x, y = min(xy[0], SIZE - w - 2), xy[1]
    d.rectangle([x, y - 18, x + w, y + 1], fill=INK)
    d.rectangle([x, y - 18, x + 2, y + 1], fill=color)
    d.text((x + 7, y - 16), text, font=SMALL, fill=BEIGE)


def frame(res, s, t, base, mask, heat, k):
    img = base.copy()
    if s == 0:
        img[int(SIZE * t):] = INK
    if s >= 3:
        img = over(img, mask, t * 0.85 if s == 3 else 0.55)
    if s == 4:
        yy, xx = np.ogrid[:SIZE, :SIZE]
        reveal = np.hypot(xx - SIZE / 2, yy - SIZE / 2) < SIZE * 0.72 * t
        img = np.where(reveal[..., None], over(img, heat, 0.9), img)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(out)
    if s == 0:
        d.line([(0, SIZE * t), (SIZE, SIZE * t)], fill=OLIVE, width=2)
    if s == 1:
        h, w = res["image"].shape
        tiles = [(x, y) for y in _starts(h, TILE, 384) for x in _starts(w, TILE, 384)]
        active = min(int(t * len(tiles)), len(tiles) - 1)
        for i, (x, y) in enumerate(tiles):
            box = [x * k + 1, y * k + 1, (x + TILE) * k - 1, (y + TILE) * k - 1]
            d.rectangle(box, outline=OLIVE if i == active else (120, 130, 90), width=2 if i == active else 1)
        label(d, (10, 28), f"tile {active + 1} / {len(tiles)}", OLIVE)
    if s >= 2:
        n = len(res["defects"])
        for i, det in enumerate(res["defects"]):
            if s == 2 and t * n < i + 0.3:
                continue
            x1, y1, x2, y2 = (v * k for v in det["box"])
            c = rgb(COLORS[det["defect_type"]])
            d.rectangle([x1, y1, x2, y2], outline=c, width=2)
            name = det["defect_type"].replace("_", " ")
            if s == 5:
                m = det["measurements"]
                text = f"{i + 1} area {m['area_px']} px · sev {det['severity']:.0f}"
            else:
                conf = "anomaly" if det["confidence"] is None else f"{det['confidence']:.0%}"
                text = f"{i + 1} {name} · {conf}"
            label(d, (x1, max(y1 - 3, 20)), text, c)
    d.rectangle([0, SIZE - 30, SIZE, SIZE], fill=INK)
    d.text((12, SIZE - 23), f"{s + 1:02d}  {STAGES[s][0]}", font=FONT, fill=OLIVE)
    d.text((175, SIZE - 22), STAGES[s][1], font=SMALL, fill=(217, 211, 191))
    d.rectangle([0, SIZE - 2, SIZE * (s + t) / len(STAGES), SIZE], fill=OLIVE)
    return out


def main(sample="large_1536px"):
    image = cv2.imread(str(DATA / "samples" / f"{sample}.png"), cv2.IMREAD_GRAYSCALE)
    res = Engine().inspect(image)
    k = SIZE / image.shape[1]
    base = cv2.cvtColor(cv2.resize(res["image"], (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_GRAY2RGB).astype(np.float32)
    mask, heat = mask_layer(res), heat_layer(res)
    frames, durations = [], []
    for s in range(len(STAGES)):
        for f in range(FRAMES):
            frames.append(frame(res, s, (f + 1) / FRAMES, base, mask, heat, k))
            durations.append(1200 if f == FRAMES - 1 else 90)  # hold each finished stage
    path = ROOT / "docs" / "pipeline.gif"
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{path} {len(frames)} frames, {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
