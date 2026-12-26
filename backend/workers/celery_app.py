"""Celery worker:  celery -A backend.workers.celery_app worker -c 1"""
import sys

from celery import Celery

from computer_vision.common import ROOT

# The `celery` command adds the working directory to sys.path only while loading this
# module, then removes one copy. Append our own so imports inside tasks keep working.
sys.path.append(str(ROOT))

from .. import config
from ..database.db import init_db

app = Celery("wafervision", broker=config.REDIS_URL, include=["backend.workers.tasks"])
app.conf.update(task_acks_late=True, worker_prefetch_multiplier=1, task_ignore_result=True,
                broker_connection_retry_on_startup=True)
init_db()
