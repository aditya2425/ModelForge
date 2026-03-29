"""Surface-level metrics: BLEU and ROUGE scores."""

from __future__ import annotations


def compute_bleu(reference: str, hypothesis: str) -> float:
    """Compute sentence-level BLEU score between reference and hypothesis."""
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    if not ref_tokens or not hyp_tokens:
        return 0.0

    smoothie = SmoothingFunction().method1
    return sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)


def compute_rouge(reference: str, hypothesis: str) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F-measures."""
    from rouge_score.rouge_scorer import RougeScorer

    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)

    return {
        "rouge_1": scores["rouge1"].fmeasure,
        "rouge_2": scores["rouge2"].fmeasure,
        "rouge_l": scores["rougeL"].fmeasure,
    }


def compute_all_surface(reference: str, hypothesis: str) -> dict[str, float]:
    """Compute all surface metrics."""
    rouge = compute_rouge(reference, hypothesis)
    return {
        "bleu": compute_bleu(reference, hypothesis),
        **rouge,
    }
