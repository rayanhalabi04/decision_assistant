from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.llm import generate_rag_answer
from app.models import TicketRequest, RagAnswerResponse
from app.rag.retriever import retrieve_similar_tickets

router = APIRouter(prefix="/rag", tags=["RAG"])


class RagTestRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = 3


@router.get("/health")
def rag_health():
    return {"message": "RAG router is working"}


@router.post("/test")
def test_rag_retrieval(request: RagTestRequest):
    try:
        results = retrieve_similar_tickets(
            query=request.query,
            top_k=request.top_k,
        )

        return {
            "query": request.query,
            "top_k": request.top_k,
            "retrieved_count": len(results),
            "results": results,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG retrieval failed: {str(e)}")


@router.post("", response_model=RagAnswerResponse)
def rag_answer(request: TicketRequest):
    try:
        result = generate_rag_answer(request.text, top_k=3)
        return RagAnswerResponse(**result)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG answer failed: {str(e)}")