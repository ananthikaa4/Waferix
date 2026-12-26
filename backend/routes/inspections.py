from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import HTMLResponse
from sqlalchemy import func, select

from computer_vision.common import DATA
from computer_vision.preprocessing.validation import MAX_BYTES, InvalidImage
from inspection import report as reports

from ..database.db import Session
from ..database.models import Defect, Inspection
from ..services import inspection_service as svc
from ..services.storage import storage
from ..workers.tasks import submit

router = APIRouter(prefix="/api")


def _get(s, iid) -> Inspection:
    row = s.get(Inspection, iid)
    if row is None:
        raise HTTPException(404, "Inspection not found")
    return row


def _create(data, filename, **meta):
    try:
        iid = svc.create(data, filename, **meta)
    except InvalidImage as e:
        raise HTTPException(422, str(e))
    submit(iid)
    return {"inspection_id": iid, "status": "queued"}


@router.post("/inspect", status_code=202)
def inspect(file: UploadFile = File(...), wafer_id: str | None = Form(None), batch_id: str | None = Form(None),
            equipment_id: str | None = Form(None), pixels_per_um: float | None = Form(None),
            preprocessing: str = Form("original")):
    data = file.file.read(MAX_BYTES + 1)
    return _create(data, file.filename, wafer_id=wafer_id, batch_id=batch_id, equipment_id=equipment_id,
                   pixels_per_um=pixels_per_um, preprocessing=preprocessing)


@router.get("/samples")
def samples():
    return sorted(p.stem for p in (DATA / "samples").glob("*.png"))


@router.get("/samples/{name}")
def sample_image(name: str):
    if name not in samples():
        raise HTTPException(404, "Unknown sample")
    return Response((DATA / "samples" / f"{name}.png").read_bytes(), media_type="image/png")


@router.post("/samples/{name}/inspect", status_code=202)
def inspect_sample(name: str, wafer_id: str | None = None):
    if name not in samples():
        raise HTTPException(404, "Unknown sample")
    return _create((DATA / "samples" / f"{name}.png").read_bytes(), f"{name}.png",
                   wafer_id=wafer_id or "DEMO-001", batch_id="DEMO")


@router.get("/inspect")
def history(q: str = "", risk: str = "", limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
    where = []
    if q:
        where.append(Inspection.wafer_id.icontains(q, autoescape=True) | Inspection.filename.icontains(q, autoescape=True))
    if risk:
        where.append(Inspection.risk_level == risk)
    with Session() as s:
        total = s.scalar(select(func.count()).select_from(Inspection).where(*where))
        rows = s.scalars(select(Inspection).where(*where).order_by(Inspection.created_at.desc())
                         .limit(limit).offset(offset)).all()
        return {"total": total, "items": [svc.inspection_dict(r) for r in rows]}


@router.get("/inspect/{iid}")
def get_inspection(iid: str):
    with Session() as s:
        return svc.inspection_dict(_get(s, iid), detail=True)


@router.delete("/inspect/{iid}", status_code=204)
def delete_inspection(iid: str):
    with Session.begin() as s:
        row = _get(s, iid)
        if row.status == "processing":
            raise HTTPException(409, "This inspection is still being processed.")
        s.delete(row)
    storage().delete_prefix(iid)


def _artifact(iid, name, need_complete=True):
    with Session() as s:
        row = _get(s, iid)
        if need_complete and row.status != "completed":
            raise HTTPException(409, f"Inspection is {row.status}")
    return Response(storage().get(f"{iid}/{name}"), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/inspect/{iid}/image")
def image(iid: str):
    return _artifact(iid, "display.png", need_complete=False)


@router.get("/inspect/{iid}/overlay")
def overlay(iid: str):
    return _artifact(iid, "overlay.png")


@router.get("/inspect/{iid}/layer/{kind}")
def layer(iid: str, kind: str):
    if kind not in ("mask", "heatmap"):
        raise HTTPException(404, "Unknown layer")
    return _artifact(iid, f"{kind}.png")


@router.get("/inspect/{iid}/report.{fmt}")
def report(iid: str, fmt: str):
    with Session() as s:
        row = _get(s, iid)
        if row.status != "completed":
            raise HTTPException(409, f"Inspection is {row.status}")
        data = svc.inspection_dict(row, detail=True)
    rep = reports.build(data, data.pop("defects"))
    if fmt == "json":
        return rep
    if fmt == "csv":
        return Response(reports.to_csv(rep), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="inspection_{iid[:8]}.csv"'})
    if fmt == "html":
        return HTMLResponse(reports.to_html(rep, f"/api/inspect/{iid}/overlay"))
    raise HTTPException(404, "Use report.json, report.csv or report.html")


@router.get("/defects")
def defects(defect_type: str = "", limit: int = Query(100, ge=1, le=1000)):
    stmt = select(Defect).order_by(Defect.severity.desc()).limit(limit)
    if defect_type:
        stmt = stmt.where(Defect.defect_type == defect_type)
    with Session() as s:
        return [svc.defect_dict(d) for d in s.scalars(stmt)]


@router.get("/defects/{defect_id}/explanation")
def explanation(defect_id: str):
    with Session() as s:
        d = s.get(Defect, defect_id)
        if d is None or not d.explanation_path:
            raise HTTPException(404, "No explanation for this defect")
        return Response(storage().get(d.explanation_path), media_type="image/png")
