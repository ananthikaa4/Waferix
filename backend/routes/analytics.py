from collections import Counter, defaultdict

from fastapi import APIRouter
from sqlalchemy import select

from ..database.db import Session
from ..database.models import Inspection
from ..services.inspection_service import inspection_dict

router = APIRouter(prefix="/api")


@router.get("/statistics")
def statistics():
    with Session() as s:
        rows = s.scalars(select(Inspection).where(Inspection.status == "completed")
                         .order_by(Inspection.created_at.desc())).unique().all()
        types, severity, days = Counter(), Counter(low=0, medium=0, high=0), defaultdict(Counter)
        wafers, positions = defaultdict(Counter), []
        for r in rows:
            day = r.created_at.date().isoformat()
            days[day]["inspections"] += 1
            days[day]["defects"] += len(r.defects)
            for d in r.defects:
                types[d.defect_type] += 1
                severity[d.risk_level] += 1
                wafers[r.wafer_id][d.defect_type] += 1
                cx, cy = d.measurements["centroid"]
                positions.append(dict(x=cx / r.width, y=cy / r.height, type=d.defect_type))
        recurring = sorted((dict(wafer_id=w, defect_type=t, count=n) for w, c in wafers.items()
                            for t, n in c.items() if n > 1), key=lambda x: -x["count"])[:10]
        total = len(rows)
        latency = [r.latency_ms for r in rows]
        return dict(
            total_inspections=total, total_defects=sum(types.values()),
            anomaly_rate=sum(bool(r.is_anomalous) for r in rows) / total if total else 0,
            high_risk=sum(r.risk_level == "high" for r in rows),
            mean_latency_ms=int(sum(latency) / total) if total else 0,
            defect_distribution=dict(types), severity_distribution=dict(severity),
            timeline=[dict(date=d, **c) for d, c in sorted(days.items())][-30:],
            recurring=recurring, positions=positions[:2000],
            recent=[inspection_dict(r) for r in rows[:8]])
