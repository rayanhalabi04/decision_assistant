import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from openai import OpenAI

from app.config import get_settings
from app.costs import estimate_openai_cost_usd
from app.rag.retriever import retrieve_similar_tickets


PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache(maxsize=None)
def load_prompt(filename: str) -> str:
    path = PROMPTS_DIR / filename
    return path.read_text(encoding="utf-8")


def zero_shot_priority_prediction(ticket_text: str) -> dict:
    settings = get_settings()
    client = get_openai_client()

    prompt_template = load_prompt("priority_zero_shot.txt")
    prompt = prompt_template.replace("{ticket_text}", ticket_text)

    start = time.perf_counter()

    response = client.responses.create(
        model=settings.openai_model_name,
        input=prompt,
    )

    end = time.perf_counter()
    latency_ms = round((end - start) * 1000, 2)

    raw_text = (getattr(response, "output_text", "") or "").strip()

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        parsed = {
            "label": "normal",
            "confidence": 0.5,
            "reason": f"Model returned non-JSON output: {raw_text}",
        }

    label = parsed.get("label", "normal")
    if label not in {"urgent", "normal"}:
        label = "normal"

    confidence = parsed.get("confidence", 0.5)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.5

    confidence = max(0.0, min(1.0, confidence))
    reason = str(parsed.get("reason", "No explanation provided."))

    input_tokens, output_tokens = _extract_token_usage(response)
    cost_usd = estimate_openai_cost_usd(
        model_name=settings.openai_model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return {
        "label": label,
        "confidence": confidence,
        "reason": reason,
        "model_name": settings.openai_model_name,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def generate_non_rag_answer(ticket_text: str) -> dict:
    settings = get_settings()
    client = get_openai_client()

    prompt_template = load_prompt("no_rag_system.txt")
    prompt = prompt_template.replace("{ticket_text}", ticket_text)

    start = time.perf_counter()

    response = client.responses.create(
        model=settings.openai_model_name,
        input=prompt,
    )

    end = time.perf_counter()
    latency_ms = round((end - start) * 1000, 2)

    answer = (getattr(response, "output_text", "") or "").strip()

    input_tokens, output_tokens = _extract_token_usage(response)
    cost_usd = estimate_openai_cost_usd(
        model_name=settings.openai_model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return {
        "answer": answer,
        "model_name": settings.openai_model_name,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def generate_rag_answer(ticket_text: str, top_k: int = 3) -> dict:
    """
    Generate an answer using retrieved past tickets as context.
    """
    settings = get_settings()
    client = get_openai_client()

    retrieved_items = retrieve_similar_tickets(ticket_text, top_k=top_k)
    retrieved_context = _format_retrieved_context(retrieved_items)

    prompt_template = load_prompt("rag_system.txt")
    prompt = (
        prompt_template
        .replace("{retrieved_context}", retrieved_context)
        .replace("{ticket_text}", ticket_text)
    )

    start = time.perf_counter()

    response = client.responses.create(
        model=settings.openai_model_name,
        input=prompt,
    )

    end = time.perf_counter()
    latency_ms = round((end - start) * 1000, 2)

    answer = (getattr(response, "output_text", "") or "").strip()

    input_tokens, output_tokens = _extract_token_usage(response)
    cost_usd = estimate_openai_cost_usd(
        model_name=settings.openai_model_name,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

    return {
        "answer": answer,
        "retrieved_contexts": retrieved_items,
        "model_name": settings.openai_model_name,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def _format_retrieved_context(retrieved_items: list[dict]) -> str:
    """
    Turn retrieved tickets into plain text context for the prompt.
    """
    if not retrieved_items:
        return "No relevant past tickets were retrieved."

    blocks = []
    for i, item in enumerate(retrieved_items, start=1):
        blocks.append(
            "\n".join(
                [
                    f"Retrieved Ticket {i}:",
                    f"Text: {item.get('text', '')}",
                    f"Metadata: {item.get('metadata', {})}",
                    f"Distance: {item.get('distance', 0)}",
                    f"Similarity Score: {item.get('similarity_score', 0)}",
                ]
            )
        )

    return "\n\n".join(blocks)


def _extract_token_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0

    if isinstance(usage, dict):
        input_tokens = _coerce_non_negative_int(usage.get("input_tokens", 0))
        output_tokens = _coerce_non_negative_int(usage.get("output_tokens", 0))
        return input_tokens, output_tokens

    input_tokens = _coerce_non_negative_int(getattr(usage, "input_tokens", 0))
    output_tokens = _coerce_non_negative_int(getattr(usage, "output_tokens", 0))
    return input_tokens, output_tokens


def _coerce_non_negative_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0