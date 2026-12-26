"""Create inspections, run inference on them and serialise the results."""
import logging
import re
import threading
import uuid
from datetime import timezone

import cv2

from computer_vision.preprocessing.pipeline import CONFIGS
from computer_vision.preprocessing.validation import InvalidImage, decode_image

from ..database.db import Session
from ..database.models import Defect, Inspection, Wafer
from .storage import storage

log = logging.getLogger("wafervision")
_engine, _lock = None, threading.Lock()
RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


def engine():
    global _engine
    if _engine is None:
        from computer_vision.pipeline import Engine
        _engine = Engine()
    return _engine


def _clean(value, name):
    value = (value or "").strip()
    if value and not re.fullmatch(r"[A-Za-z0-9._ -]{1,64}", value):
        raise InvalidImage(f"{name} may use letters, digits, spaces and . _ - (max 64).")
    return value or None


def _png(img):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("could not encode image")
    return buf.tobytes()


def create(data: bytes, filename: str, wafer_id=None, batch_id=None, equipment_id=None,
           pixels_per_um=None, preprocessing="original") -> str:
    img = decode_image(data)
    if preprocessing not in CONFIGS:
        raise InvalidImage(f"Unknown preprocessing '{preprocessing}'.")
    if pixels_per_um is not None and not 0 < pixels_per_um < 1e6:
        raise InvalidImage("Pixels per micrometre must be a positive number.")
    wafer_id = _clean(wafer_id, "Wafer ID")
    batch_id, equipment_id = _clean(batch_id, "Batch ID"), _clean(equipment_id, "Equipment ID")
    iid = uuid.uuid4().hex
    wafer_id = wafer_id or "UNASSIGNED"
    ext = "jpg" if data[:3] == b"\xff\xd8\xff" else "png" if data[:4] == b"\x89PNG" else "img"
    key = f"{iid}/original.{ext}"
    storage().put(key, data)  # the original is preserved byte for byte
    storage().put(f"{iid}/display.png", _png(img))
    with Session.begin() as s:
        wafer = s.get(Wafer, wafer_id)
        if wafer is None:
            s.add(Wafer(wafer_id=wafer_id, batch_id=batch_id, equipment_id=equipment_id))
        else:  # only fill in metadata that was missing
            wafer.batch_id = wafer.batch_id or batch_id
            wafer.equipment_id = wafer.equipment_id or equipment_id
        s.flush()
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", filename or "image")[-200:]
        s.add(Inspection(inspection_id=iid, wafer_id=wafer_id, filename=name, image_path=key,
                         width=img.shape[1], height=img.shape[0], pixels_per_um=pixels_per_um,
                         preprocessing=preprocessing))
    return iid


def process(iid: str):
    with _lock:  # one inference at a time per process
        with Session.begin() as s:
            row = s.get(Inspection, iid)
            if row is None or row.status == "completed":
                return
            row.status = "processing"
            key, ppu, prep = row.image_path, row.pixels_per_um, row.preprocessing
        try:
            _run(iid, key, ppu, prep)
        except Exception as exc:
            log.exception("inspection %s failed", iid)
            with Session.begin() as s:
                row = s.get(Inspection, iid)
                if row:
                    row.status, row.error = "failed", f"{type(exc).__name__}: {exc}"[:500]


def _run(iid, key, ppu, prep):
    from computer_vision.pipeline import VERSION, heat_layer, mask_layer, overlay
    res = engine().inspect(decode_image(storage().get(key)), ppu, prep)
    put = storage().put
    put(f"{iid}/overlay.png", _png(overlay(res)))
    put(f"{iid}/mask.png", _png(mask_layer(res)))
    put(f"{iid}/heatmap.png", _png(heat_layer(res)))
    rows = []
    for i, d in enumerate(res["defects"]):
        did = f"{iid}-{i:03d}"
        put(f"{iid}/defect_{i:03d}_mask.png", _png(d["mask"] * 255))
        cam = None
        if d["cam"] is not None:
            cam = f"{iid}/defect_{i:03d}_cam.png"
            put(cam, _png(cv2.resize(d["cam"], (288, 288))))
        rows.append(Defect(
            defect_id=did, inspection_id=iid, defect_type=d["defect_type"], confidence=d["confidence"],
            area=d["measurements"]["area_px"], severity=d["severity"], risk_level=d["risk_level"],
            bounding_box=d["box"], measurements=d["measurements"],
            extra={k: d[k] for k in ("mask_source", "classifier_type", "classifier_confidence",
                                     "anomaly_score", "severity_factors")},
            segmentation_mask_path=f"{iid}/defect_{i:03d}_mask.png", explanation_path=cam))
    with Session.begin() as s:
        row = s.get(Inspection, iid)
        row.defects = rows
        row.model_version = VERSION
        for k in ("anomaly_score", "anomaly_threshold", "is_anomalous", "latency_ms"):
            setattr(row, k, res[k])
        row.risk_level = max((d["risk_level"] for d in res["defects"]), key=RANK.get, default="none")
        row.status = "completed"


def iso(dt):
    return dt.replace(tzinfo=dt.tzinfo or timezone.utc).isoformat()


def defect_dict(d: Defect):
    return dict(defect_id=d.defect_id, inspection_id=d.inspection_id, defect_type=d.defect_type,
                confidence=d.confidence, severity=d.severity, risk_level=d.risk_level,
                bounding_box=d.bounding_box, measurements=d.measurements,
                has_explanation=bool(d.explanation_path), **d.extra)


def inspection_dict(r: Inspection, detail=False):
    out = {k: getattr(r, k) for k in (
        "inspection_id", "wafer_id", "filename", "status", "error", "model_version", "preprocessing",
        "pixels_per_um", "width", "height", "anomaly_score", "anomaly_threshold", "is_anomalous",
        "risk_level", "latency_ms")}
    out.update(batch_id=r.wafer.batch_id, equipment_id=r.wafer.equipment_id, created_at=iso(r.created_at),
               defect_count=len(r.defects),
               defect_types=sorted({d.defect_type for d in r.defects}))
    if detail:
        out["defects"] = [defect_dict(d) for d in r.defects]
    return out
