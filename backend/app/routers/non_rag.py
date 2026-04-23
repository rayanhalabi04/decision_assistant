from fastapi import APIRouter, HTTPException

from app.models import TicketRequest, NonRAGAnswerResponse
from app.llm import generate_non_rag_answer

router = APIRouter(prefix="/answers", tags=["Answers"])


@router.post("/non-rag", response_model=NonRAGAnswerResponse)
def get_non_rag_answer(request: TicketRequest):
    try:
        result = generate_non_rag_answer(request.text)
        return NonRAGAnswerResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Non-RAG answer generation failed: {str(e)}")