"""Semantic similarity metric: BERTScore."""

from __future__ import annotations


def compute_bertscore(
    references: list[str],
    hypotheses: list[str],
    model_type: str = "roberta-base",
) -> list[float]:
    """Compute BERTScore F1 for a batch of reference-hypothesis pairs.

    Uses roberta-base by default for CPU-friendly performance.
    Returns a list of F1 scores, one per pair.
    """
    from bert_score import score as bert_score

    _precision, _recall, f1 = bert_score(
        hypotheses,
        references,
        model_type=model_type,
        verbose=False,
    )

    return f1.tolist()


def compute_bertscore_single(
    reference: str,
    hypothesis: str,
    model_type: str = "roberta-base",
) -> float:
    """Compute BERTScore F1 for a single reference-hypothesis pair."""
    scores = compute_bertscore([reference], [hypothesis], model_type=model_type)
    return scores[0]
