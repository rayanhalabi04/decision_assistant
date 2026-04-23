from pathlib import Path
import pickle
import time
from typing import TypedDict

from app.ml.features import build_features, clean_text

MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "best_priority_binary_pipeline.pkl"
MODEL_NAME = "ml_pipeline"

with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

LABEL_MAP = {
    0: "normal",
    1: "urgent",
}


def _predict_label(text: str) -> str:
    X = build_features(text)
    pred = pipeline.predict(X)[0]
    return LABEL_MAP.get(pred, str(pred))


class MLPredictionPayload(TypedDict):
    label: str
    model_name: str
    cleaned_text: str
    latency_ms: float
    cost_usd: float


def predict_ticket_priority(text: str) -> MLPredictionPayload:
    if not text or not text.strip():
        raise ValueError("Ticket text must not be empty.")

    start = time.perf_counter()
    label = _predict_label(text)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "label": label,
        "model_name": MODEL_NAME,
        "cleaned_text": clean_text(text),
        "latency_ms": latency_ms,
        "cost_usd": 0.0,
    }
