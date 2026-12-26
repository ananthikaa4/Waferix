from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from llm_assistant.assistant import answer

from .inspections import get_inspection

router = APIRouter(prefix="/api")


class Question(BaseModel):
    inspection_id: str
    question: str = Field(min_length=1, max_length=500)


@router.post("/assistant")
def ask(q: Question):
    record = get_inspection(q.inspection_id)
    if record["status"] != "completed":
        raise HTTPException(409, "That inspection has no results yet.")
    return answer(q.question, record)
