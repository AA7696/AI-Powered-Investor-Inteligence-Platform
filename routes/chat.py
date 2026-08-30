"""The /chat endpoint."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from config import settings
from rag.qa import ask

router = APIRouter()


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    answer, ids = ask(
        collection=request.app.state.collection,
        llm_client=request.app.state.llm_client,
        model=settings.MODEL,
        question=body.question,
    )
    return ChatResponse(answer=answer, sources=list(ids))
