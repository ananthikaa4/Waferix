"""Geometric measurement of one defect mask."""
import math

import cv2
import numpy as np


def measure(mask: np.ndarray, pixels_per_um: float | None = None, calibration_uncertainty: float = 0.02) -> dict:
    """mask: uint8/bool image, non-zero inside the defect. Lengths are in pixels.

    Perimeter is taken along boundary pixel centres, so very small or one-pixel
    wide shapes read low on area. Circularity is capped at 1.
    """
    m = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("empty mask")
    area = int(m.sum())
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    pts = np.concatenate(contours)
    x, y, w, h = cv2.boundingRect(pts)
    (_, (rw, rh), _) = cv2.minAreaRect(pts)
    long, short = max(rw, rh) + 1, min(rw, rh) + 1
    mom = cv2.moments(m, binaryImage=True)
    orientation = 0.5 * math.degrees(math.atan2(2 * mom["mu11"], mom["mu20"] - mom["mu02"]))
    out = dict(area_px=area, perimeter_px=round(perimeter, 2), width_px=w, height_px=h,
               length_px=round(long, 2), aspect_ratio=round(long / short, 3),
               circularity=round(min(4 * math.pi * area / perimeter ** 2, 1.0), 3) if perimeter else 1.0,
               centroid=[round(mom["m10"] / mom["m00"], 1), round(mom["m01"] / mom["m00"], 1)],
               orientation_deg=round(orientation, 1))
    if pixels_per_um:
        # Uncertainty: half a pixel on the boundary, plus twice the relative calibration error.
        area_um2 = area / pixels_per_um ** 2
        boundary = 0.5 * perimeter / pixels_per_um ** 2
        out["physical"] = dict(area_um2=area_um2,
                               area_uncertainty_um2=math.hypot(boundary, 2 * calibration_uncertainty * area_um2),
                               length_um=long / pixels_per_um,
                               pixels_per_um=pixels_per_um,
                               calibration_relative_uncertainty=calibration_uncertainty)
    return out
