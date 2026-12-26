from concurrent.futures import ThreadPoolExecutor

from .. import config
from ..services import inspection_service
from .celery_app import app

_pool = ThreadPoolExecutor(max_workers=1)


@app.task(name="inspect")
def inspect_task(inspection_id: str):
    inspection_service.process(inspection_id)


def submit(inspection_id: str):
    if config.QUEUE == "celery":
        inspect_task.delay(inspection_id)
    else:
        _pool.submit(inspection_service.process, inspection_id)
