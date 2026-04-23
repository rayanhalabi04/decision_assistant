from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TicketRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Customer support ticket text")


class MLPredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["urgent", "normal"]
    model_name: str
    cleaned_text: str
    latency_ms: float = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0)


class ZeroShotPredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: Literal["urgent", "normal"]
    confidence: float = Field(..., ge=0, le=1)
    reason: str
    model_name: str
    latency_ms: float = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0)


class CompareResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_text: str
    ml_prediction: MLPredictionResponse
    llm_prediction: ZeroShotPredictionResponse


class LLMCompareResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    answer_without_rag: str
    answer_with_rag: str
    retrieved_contexts: list[str]
    latency_without_rag_ms: float = Field(..., ge=0)
    latency_with_rag_ms: float = Field(..., ge=0)


class NonRAGAnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    model_name: str
    latency_ms: float = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0)


class RagContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    metadata: dict[str, Any]
    distance: float = Field(..., ge=0)
    similarity_score: float = Field(..., ge=0)


class RagAnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    retrieved_contexts: list[RagContextItem]
    model_name: str
    latency_ms: float = Field(..., ge=0)
    cost_usd: float = Field(..., ge=0)