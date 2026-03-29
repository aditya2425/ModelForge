"""Fine-tune vs RAG vs Prompt Engineering recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class Recommendation:
    """A recommendation for which approach to use."""

    approach: Literal["fine_tuning", "rag", "prompt_engineering"]
    confidence: float  # 0.0 to 1.0
    reasoning: str


APPROACH_DESCRIPTIONS = {
    "fine_tuning": (
        "Fine-tuning is best when you need consistent domain-specific behavior, "
        "have enough training data (500+), and the task pattern is well-defined."
    ),
    "rag": (
        "RAG is best when the knowledge base changes frequently, you need "
        "source attribution, or the domain knowledge is too broad to fine-tune."
    ),
    "prompt_engineering": (
        "Prompt engineering is sufficient when the task is general, you have "
        "few examples, or a frontier model already performs well enough."
    ),
}


def recommend(
    domain_specificity: float = 0.5,
    data_availability: float = 0.5,
    knowledge_freshness: float = 0.5,
    task_complexity: float = 0.5,
    budget_constraint: float = 0.5,
) -> Recommendation:
    """Recommend an approach based on project characteristics.

    All inputs are 0.0 (low) to 1.0 (high).
    - domain_specificity: How domain-specific is the task?
    - data_availability: How much training data is available?
    - knowledge_freshness: How often does the knowledge change?
    - task_complexity: How complex is the task?
    - budget_constraint: How tight is the budget? (1.0 = very tight)
    """
    # Score each approach
    ft_score = (
        domain_specificity * 0.3
        + data_availability * 0.3
        + (1 - knowledge_freshness) * 0.2
        + task_complexity * 0.1
        + (1 - budget_constraint) * 0.1
    )

    rag_score = (
        (1 - domain_specificity) * 0.1
        + knowledge_freshness * 0.35
        + task_complexity * 0.2
        + (1 - budget_constraint) * 0.15
        + data_availability * 0.2
    )

    pe_score = (
        (1 - domain_specificity) * 0.25
        + (1 - data_availability) * 0.25
        + budget_constraint * 0.25
        + (1 - task_complexity) * 0.25
    )

    scores = {
        "fine_tuning": ft_score,
        "rag": rag_score,
        "prompt_engineering": pe_score,
    }

    best = max(scores, key=scores.get)
    confidence = scores[best] / sum(scores.values()) if sum(scores.values()) > 0 else 0.33

    return Recommendation(
        approach=best,
        confidence=confidence,
        reasoning=APPROACH_DESCRIPTIONS[best],
    )


def compare_approaches(
    domain_specificity: float = 0.5,
    data_availability: float = 0.5,
    knowledge_freshness: float = 0.5,
    task_complexity: float = 0.5,
    budget_constraint: float = 0.5,
) -> list[dict]:
    """Compare all approaches and return ranked list."""
    rec = recommend(
        domain_specificity, data_availability, knowledge_freshness,
        task_complexity, budget_constraint,
    )

    # Compute all scores
    ft_score = (domain_specificity * 0.3 + data_availability * 0.3
                + (1 - knowledge_freshness) * 0.2 + task_complexity * 0.1
                + (1 - budget_constraint) * 0.1)
    rag_score = ((1 - domain_specificity) * 0.1 + knowledge_freshness * 0.35
                 + task_complexity * 0.2 + (1 - budget_constraint) * 0.15
                 + data_availability * 0.2)
    pe_score = ((1 - domain_specificity) * 0.25 + (1 - data_availability) * 0.25
                + budget_constraint * 0.25 + (1 - task_complexity) * 0.25)

    results = [
        {"approach": "fine_tuning", "score": ft_score, "description": APPROACH_DESCRIPTIONS["fine_tuning"]},
        {"approach": "rag", "score": rag_score, "description": APPROACH_DESCRIPTIONS["rag"]},
        {"approach": "prompt_engineering", "score": pe_score, "description": APPROACH_DESCRIPTIONS["prompt_engineering"]},
    ]

    return sorted(results, key=lambda x: x["score"], reverse=True)
