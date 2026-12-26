import json

from fastapi import APIRouter
from sqlalchemy import select

from computer_vision.common import RESULTS
from computer_vision.pipeline import VERSION

from ..database.db import Session
from ..database.models import ModelVersion

router = APIRouter(prefix="/api")


def _read(name, default):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else default


def register_models():
    """Record the shipped model versions and their held-out metrics."""
    bench = _read("benchmarks.json", {})
    entries = {
        "YOLOv8n detector": bench.get("detection", {}).get("test", {}),
        "U-Net segmenter": bench.get("segmentation", {}).get("selected", {}),
        "Defect classifier": bench.get("classification", {}),
        "PatchCore anomaly": bench.get("anomaly", {}).get("patchcore", {}),
    }
    with Session.begin() as s:
        for name, metrics in entries.items():
            s.merge(ModelVersion(model_id=f"{name}@{VERSION}", model_name=name, version=VERSION,
                                 training_dataset=bench.get("dataset", "synthetic"), evaluation_metrics=metrics))


@router.get("/models")
def models():
    with Session() as s:
        versions = [dict(model_id=m.model_id, model_name=m.model_name, version=m.version,
                         training_dataset=m.training_dataset, evaluation_metrics=m.evaluation_metrics)
                    for m in s.scalars(select(ModelVersion).order_by(ModelVersion.model_name))]
    return dict(versions=versions, benchmarks=_read("benchmarks.json", {}),
                history={k: _read(f"history_{k}.json", []) for k in
                         ("detector", "unet_basic", "unet_pretrained", "classifier")})
