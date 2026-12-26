"""FastAPI app. Also serves the built dashboard from frontend/dist.

    uvicorn backend.main:app --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from computer_vision.common import ROOT

from . import config
from .database.db import Session, init_db
from .database.models import Inspection
from .routes import analytics, assistant, inspections, models
from .workers.tasks import submit


@asynccontextmanager
async def lifespan(_):
    init_db()
    models.register_models()
    if config.QUEUE == "thread":  # resume work interrupted by a restart
        with Session() as s:
            pending = s.scalars(select(Inspection.inspection_id)
                                .where(Inspection.status.in_(["queued", "processing"]))).all()
        for iid in pending:
            submit(iid)
    yield


app = FastAPI(title="WaferVision AI", version="1.0.0", lifespan=lifespan)
for r in (inspections, analytics, models, assistant):
    app.include_router(r.router)


@app.get("/api/health")
def health():
    return {"status": "ok"}


dist = ROOT / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
