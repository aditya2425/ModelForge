"""Markdown report generation from evaluation results."""

from __future__ import annotations

import json
import os
from datetime import datetime


def generate_full_report(
    scores_dir: str,
    output_path: str | None = None,
) -> str:
    """Generate a comprehensive markdown report from score files."""
    model_scores = _load_all_scores(scores_dir)

    if not model_scores:
        return "# Evaluation Report\n\nNo scores found."

    lines = [
        "# Code Review Model Evaluation Report",
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}*\n",
        "## Summary\n",
    ]

    # Build summary table
    headers = ["Model", "BLEU", "ROUGE-1", "ROUGE-L", "Examples"]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for model_name, scores in model_scores.items():
        n = len(scores)
        avg = lambda key: sum(s.get(key, 0) for s in scores) / n if n else 0
        lines.append(
            f"| {model_name} | {avg('bleu'):.3f} | {avg('rouge_1'):.3f} | "
            f"{avg('rouge_l'):.3f} | {n} |"
        )

    # Winner analysis
    lines.append("\n## Best Model per Metric\n")
    metrics = ["bleu", "rouge_1", "rouge_2", "rouge_l"]
    for metric in metrics:
        best_model = ""
        best_score = -1
        for model_name, scores in model_scores.items():
            if not scores:
                continue
            avg = sum(s.get(metric, 0) for s in scores) / len(scores)
            if avg > best_score:
                best_score = avg
                best_model = model_name
        if best_model:
            lines.append(f"- **{metric.upper()}**: {best_model} ({best_score:.3f})")

    report = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

    return report


def _load_all_scores(scores_dir: str) -> dict[str, list[dict]]:
    """Load all score files from a directory."""
    model_scores = {}

    if not os.path.exists(scores_dir):
        return model_scores

    for filename in os.listdir(scores_dir):
        if filename.endswith("_scores.json"):
            model_name = filename.replace("_scores.json", "")
            filepath = os.path.join(scores_dir, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                model_scores[model_name] = json.load(f)

    return model_scores
