from fastapi import APIRouter, HTTPException

from app.models import MLPredictionResponse, TicketRequest
from app.ml.predictor import predict_ticket_priority

router = APIRouter(prefix="/predict", tags=["ML Prediction"])


@router.post("", response_model=MLPredictionResponse)
def predict_ml(request: TicketRequest) -> MLPredictionResponse:
    try:
        result = predict_ticket_priority(request.text)
        return MLPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ML prediction failed: {exc}") from exc
