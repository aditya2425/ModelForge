"""Training and inference cost calculations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingCost:
    """Breakdown of fine-tuning costs."""

    gpu_type: str
    gpu_hours: float
    cost_per_hour: float
    total_cost: float


@dataclass
class InferenceCost:
    """Cost per query for inference."""

    model_name: str
    avg_input_tokens: int
    avg_output_tokens: int
    cost_per_1k_input: float
    cost_per_1k_output: float
    cost_per_query: float


GPU_PRICING = {
    "T4": 0.35,       # Colab/cloud $/hr
    "A100-40GB": 3.00,
    "A100-80GB": 4.50,
    "V100": 2.50,
    "L4": 0.80,
}

MODEL_PRICING = {
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "claude-sonnet": {"input": 0.003, "output": 0.015},
    "claude-haiku": {"input": 0.00025, "output": 0.00125},
    "mistral-7b-finetuned": {"input": 0.0, "output": 0.0},  # Self-hosted
    "mistral-7b-base": {"input": 0.0, "output": 0.0},
}


def compute_training_cost(
    gpu_type: str = "T4",
    gpu_hours: float = 2.0,
) -> TrainingCost:
    """Compute the cost of a fine-tuning run."""
    cost_per_hour = GPU_PRICING.get(gpu_type, 1.0)
    return TrainingCost(
        gpu_type=gpu_type,
        gpu_hours=gpu_hours,
        cost_per_hour=cost_per_hour,
        total_cost=gpu_hours * cost_per_hour,
    )


def compute_inference_cost(
    model_name: str,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 300,
) -> InferenceCost:
    """Compute per-query inference cost for a model."""
    pricing = MODEL_PRICING.get(model_name, {"input": 0.01, "output": 0.03})
    cost = (
        (avg_input_tokens / 1000) * pricing["input"]
        + (avg_output_tokens / 1000) * pricing["output"]
    )
    return InferenceCost(
        model_name=model_name,
        avg_input_tokens=avg_input_tokens,
        avg_output_tokens=avg_output_tokens,
        cost_per_1k_input=pricing["input"],
        cost_per_1k_output=pricing["output"],
        cost_per_query=cost,
    )


def compute_tco(
    model_name: str,
    num_queries: int,
    training_cost: float = 0.0,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 300,
) -> float:
    """Compute total cost of ownership: training + inference at scale."""
    inference = compute_inference_cost(model_name, avg_input_tokens, avg_output_tokens)
    return training_cost + (inference.cost_per_query * num_queries)


def compute_breakeven(
    finetuned_model: str,
    api_model: str,
    training_cost: float,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 300,
) -> int | None:
    """Compute the number of queries where fine-tuning breaks even vs API.

    Returns None if fine-tuned model is more expensive per query.
    """
    ft_cost = compute_inference_cost(finetuned_model, avg_input_tokens, avg_output_tokens)
    api_cost = compute_inference_cost(api_model, avg_input_tokens, avg_output_tokens)

    savings_per_query = api_cost.cost_per_query - ft_cost.cost_per_query

    if savings_per_query <= 0:
        return None

    return int(training_cost / savings_per_query) + 1
