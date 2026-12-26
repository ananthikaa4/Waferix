from datetime import datetime, timezone

from sqlalchemy import JSON, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def now():
    return datetime.now(timezone.utc)


class Wafer(Base):
    __tablename__ = "wafers"
    wafer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str | None] = mapped_column(String(64))
    equipment_id: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(default=now)


class Inspection(Base):
    __tablename__ = "inspections"
    inspection_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    wafer_id: Mapped[str] = mapped_column(ForeignKey("wafers.wafer_id"), index=True)
    filename: Mapped[str] = mapped_column(String(200))
    image_path: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    error: Mapped[str | None] = mapped_column(String(500))
    model_version: Mapped[str | None] = mapped_column(String(32))
    preprocessing: Mapped[str] = mapped_column(String(32), default="original")
    pixels_per_um: Mapped[float | None]
    width: Mapped[int]
    height: Mapped[int]
    anomaly_score: Mapped[float | None]
    anomaly_threshold: Mapped[float | None]
    is_anomalous: Mapped[bool | None]
    risk_level: Mapped[str | None] = mapped_column(String(8))
    latency_ms: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(default=now, index=True)
    wafer: Mapped[Wafer] = relationship(lazy="joined")
    defects: Mapped[list["Defect"]] = relationship(cascade="all, delete-orphan", lazy="selectin",
                                                   order_by="Defect.severity.desc()")


class Defect(Base):
    __tablename__ = "defects"
    defect_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    inspection_id: Mapped[str] = mapped_column(ForeignKey("inspections.inspection_id", ondelete="CASCADE"), index=True)
    defect_type: Mapped[str] = mapped_column(String(40), index=True)
    confidence: Mapped[float | None]
    area: Mapped[int]
    severity: Mapped[float]
    risk_level: Mapped[str] = mapped_column(String(8))
    bounding_box: Mapped[list] = mapped_column(JSON)
    measurements: Mapped[dict] = mapped_column(JSON)
    extra: Mapped[dict] = mapped_column(JSON)
    segmentation_mask_path: Mapped[str] = mapped_column(String(200))
    explanation_path: Mapped[str | None] = mapped_column(String(200))


class ModelVersion(Base):
    __tablename__ = "model_versions"
    model_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(40))
    version: Mapped[str] = mapped_column(String(32))
    training_dataset: Mapped[str] = mapped_column(String(80))
    evaluation_metrics: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(default=now)
