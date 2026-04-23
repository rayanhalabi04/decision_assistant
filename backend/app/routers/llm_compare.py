from fastapi import APIRouter, HTTPException

from app.llm import zero_shot_priority_prediction
from app.models import TicketRequest, ZeroShotPredictionResponse

router = APIRouter(prefix="/llm", tags=["LLM"])


@router.post("/zero-shot", response_model=ZeroShotPredictionResponse)
def predict_priority_zero_shot(request: TicketRequest) -> ZeroShotPredictionResponse:
    try:
        result = zero_shot_priority_prediction(request.text)
        return ZeroShotPredictionResponse(**result)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"LLM prediction failed: {exc}"
        ) from exc