from fastapi import APIRouter
from schemas.ask import AskRequest, AskResponse
from services.llm_service import ask_llm

router = APIRouter()

@router.post("/ask", response_model=AskResponse)
def ask_question(data: AskRequest):
    answer = ask_llm(data.question)
    return AskResponse(answer=answer, question=data.question)