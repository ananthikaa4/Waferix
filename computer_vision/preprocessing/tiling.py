"""Split large images into overlapping tiles and keep their coordinates."""
import numpy as np

from ..common import STRIDE, TILE


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    return s + [length - tile]


def tile_image(img, tile=TILE, stride=STRIDE):
    """Return [(x, y, patch)] where every patch is tile x tile (padded if needed)."""
    out = []
    for y in _starts(img.shape[0], tile, stride):
        for x in _starts(img.shape[1], tile, stride):
            patch = img[y:y + tile, x:x + tile]
            ph, pw = tile - patch.shape[0], tile - patch.shape[1]
            if ph or pw:
                patch = np.pad(patch, ((0, ph), (0, pw)), mode="reflect")
            out.append((x, y, patch))
    return out


def stitch(maps, shape, tile=TILE):
    """Merge per-tile float maps [(x, y, map)] back to image size using the maximum."""
    full = np.zeros(shape, np.float32)
    for x, y, m in maps:
        h, w = min(tile, shape[0] - y), min(tile, shape[1] - x)
        np.maximum(full[y:y + h, x:x + w], m[:h, :w], out=full[y:y + h, x:x + w])
    return full
