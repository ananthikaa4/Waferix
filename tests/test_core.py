import math

import cv2
import numpy as np
import pytest

from computer_vision.detection.predict import merge
from computer_vision.preprocessing.pipeline import CONFIGS, preprocess
from computer_vision.preprocessing.tiling import stitch, tile_image
from computer_vision.preprocessing.validation import InvalidImage, decode_image
from inspection import report
from inspection.measurements import measure
from inspection.severity import score


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


@pytest.mark.parametrize("data", [b"", b"hello", b"\x89PNG\r\n\x1a\nbroken", png(np.zeros((20, 20), np.uint8))])
def test_bad_uploads_are_rejected(data):
    with pytest.raises(InvalidImage):
        decode_image(data)


def test_oversized_png_is_refused_from_its_header():
    header = b"\x89PNG\r\n\x1a\n" + b"\0\0\0\rIHDR" + (60000).to_bytes(4, "big") * 2
    with pytest.raises(InvalidImage, match="largest side"):
        decode_image(header)


def test_preprocessing_keeps_shape_and_type():
    img = np.random.default_rng(0).integers(0, 255, (200, 300, 3), np.uint8)
    for name in CONFIGS:
        out = preprocess(img, name)
        assert out.shape == (200, 300) and out.dtype == np.uint8


@pytest.mark.parametrize("shape", [(4096, 4096), (700, 1300), (200, 300), (512, 512)])
def test_tiles_cover_image_and_stitch_back(shape):
    img = np.random.default_rng(1).random(shape).astype(np.float32)
    tiles = tile_image(img)
    assert all(p.shape == (512, 512) for _, _, p in tiles)
    np.testing.assert_allclose(stitch(tiles, shape), img)


def test_overlapping_tile_boxes_merge_only_within_a_class():
    a = dict(defect_type="scratch", confidence=0.9, box=[0, 0, 100, 20])
    b = dict(defect_type="scratch", confidence=0.8, box=[50, 0, 160, 20])
    c = dict(defect_type="particle", confidence=0.7, box=[0, 0, 100, 20])
    out = merge([a, b, c])
    assert len(out) == 2 and out[0]["box"] == [0, 0, 160, 20]


def test_measurements_of_known_shapes():
    disk = np.zeros((300, 300), np.uint8)
    cv2.circle(disk, (150, 150), 50, 1, -1)
    m = measure(disk, pixels_per_um=10)
    assert m["area_px"] == pytest.approx(math.pi * 50 ** 2, rel=0.02)
    assert m["circularity"] > 0.85
    assert m["centroid"] == [150, 150]
    assert m["physical"]["area_um2"] == pytest.approx(m["area_px"] / 100)
    assert m["physical"]["area_uncertainty_um2"] > 0
    bar = np.zeros((300, 300), np.uint8)
    bar[140:150, 50:250] = 1
    b = measure(bar)
    assert (b["width_px"], b["height_px"], b["area_px"]) == (200, 10, 2000)
    assert b["aspect_ratio"] == pytest.approx(20, rel=0.01) and "physical" not in b
    with pytest.raises(ValueError):
        measure(np.zeros((10, 10)))


def test_severity_range_and_ordering():
    m = dict(area_px=500, circularity=0.5, centroid=[256, 256])
    crack, particle = score("crack", m, (512, 512))[0], score("particle", m, (512, 512))[0]
    assert 0 <= particle < crack <= 100


def test_reports_escape_user_text():
    insp = dict(inspection_id="1", wafer_id="=<script>", batch_id=None, equipment_id=None, created_at="now",
                status="completed", model_version="1", width=1, height=1, anomaly_score=1.0,
                anomaly_threshold=2.0, is_anomalous=False, risk_level="none", latency_ms=1)
    d = dict(defect_id="d", defect_type="crack", confidence=0.5, severity=50, risk_level="medium",
             measurements=measure(np.ones((5, 5))))
    rep = report.build(insp, [d])
    assert "<script>" not in report.to_html(rep, "/x")
    assert "'=<script>" in report.to_csv(rep)
