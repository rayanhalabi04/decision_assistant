from fastapi import APIRouter, HTTPException

from app.llm import (
    generate_rag_answer,
    generate_non_rag_answer,
    zero_shot_priority_prediction,
)
from app.logger import log_comparison_event
from app.models import TicketRequest
from app.ml.predictor import predict_ticket_priority

router = APIRouter(prefix="/compare", tags=["Comparison"])


@router.post("")
def compare_all_outputs(request: TicketRequest):
    ticket_text = request.text

    try:
        rag_result = generate_rag_answer(ticket_text, top_k=3)
        non_rag_result = generate_non_rag_answer(ticket_text)
        ml_result = predict_ticket_priority(ticket_text)
        llm_priority_result = zero_shot_priority_prediction(ticket_text)

        response = {
            "ticket_text": ticket_text,
            "rag_answer": rag_result,
            "non_rag_answer": non_rag_result,
            "ml_priority_prediction": ml_result,
            "llm_zero_shot_priority_prediction": llm_priority_result,
        }

        log_comparison_event({
            "status": "success",
            **response,
        })

        return response

    except ValueError as exc:
        log_comparison_event({
            "status": "error",
            "ticket_text": ticket_text,
            "error_type": "ValueError",
            "error_message": str(exc),
        })

        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        log_comparison_event({
            "status": "error",
            "ticket_text": ticket_text,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        })

        raise HTTPException(
            status_code=500,
            detail=f"Comparison failed: {exc}"
        ) from exc