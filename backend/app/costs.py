from app.config import get_settings


MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-5.4": {"input": 2.50, "output": 15.00},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-4o": {"input": 5.00, "output": 15.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}


def estimate_openai_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    pricing = MODEL_PRICING_PER_1M.get(model_name)
    if pricing is None:
        return 0.0

    input_cost = (max(input_tokens, 0) / 1_000_000) * pricing["input"]
    output_cost = (max(output_tokens, 0) / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 8)


def get_current_model_pricing() -> dict[str, float]:
    settings = get_settings()
    return MODEL_PRICING_PER_1M.get(settings.openai_model_name, {})

