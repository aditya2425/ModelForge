"""Evaluation runner: orchestrates evaluation across all models."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from src.evaluation.models.base_model import BaseEvalModel
from src.data.schemas import CodeReviewExample


SYSTEM_PROMPT = (
    "You are an expert code reviewer. Analyze the provided code and give "
    "a detailed review identifying issues, explaining why they matter, "
    "and suggesting specific fixes."
)


@dataclass
class ModelOutput:
    """Raw output from one model on one test example."""

    example_id: str
    model_name: str
    input_text: str
    reference_output: str
    generated_output: str
    latency_ms: float = 0.0


@dataclass
class EvaluationRunner:
    """Orchestrates evaluation across multiple models."""

    models: dict[str, BaseEvalModel] = field(default_factory=dict)
    results_dir: str = "./results"

    def register_model(self, name: str, model: BaseEvalModel) -> None:
        """Register a model for evaluation."""
        self.models[name] = model

    def run_inference(
        self,
        test_examples: list[CodeReviewExample],
        force: bool = False,
    ) -> dict[str, list[ModelOutput]]:
        """Generate outputs for all registered models on test examples.

        Saves outputs to results/outputs/{model_name}.jsonl.
        Skips if output file exists unless force=True.
        """
        outputs_dir = os.path.join(self.results_dir, "outputs")
        os.makedirs(outputs_dir, exist_ok=True)

        all_outputs: dict[str, list[ModelOutput]] = {}

        for model_name, model in self.models.items():
            output_path = os.path.join(outputs_dir, f"{model_name}.jsonl")

            if os.path.exists(output_path) and not force:
                all_outputs[model_name] = self._load_outputs(output_path)
                continue

            outputs = []
            for ex in test_examples:
                user_input = f"{ex.instruction}\n\n```{ex.language.value}\n{ex.input}\n```"

                start = time.time()
                generated = model.generate(SYSTEM_PROMPT, user_input)
                latency = (time.time() - start) * 1000

                output = ModelOutput(
                    example_id=ex.id,
                    model_name=model_name,
                    input_text=user_input,
                    reference_output=ex.output,
                    generated_output=generated,
                    latency_ms=latency,
                )
                outputs.append(output)

            self._save_outputs(outputs, output_path)
            all_outputs[model_name] = outputs

        return all_outputs

    def run_surface_metrics(
        self, outputs: dict[str, list[ModelOutput]]
    ) -> dict[str, list[dict]]:
        """Compute surface metrics (BLEU, ROUGE) for all model outputs."""
        from src.evaluation.metrics.surface import compute_all_surface

        all_scores: dict[str, list[dict]] = {}

        for model_name, model_outputs in outputs.items():
            scores = []
            for out in model_outputs:
                s = compute_all_surface(out.reference_output, out.generated_output)
                s["example_id"] = out.example_id
                s["model_name"] = model_name
                scores.append(s)
            all_scores[model_name] = scores

        return all_scores

    def generate_report(self, scores: dict[str, list[dict]]) -> str:
        """Generate a markdown comparison report from scores."""
        lines = ["# Model Evaluation Report\n"]

        # Summary table
        lines.append("| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L |")
        lines.append("|-------|------|---------|---------|---------|")

        for model_name, model_scores in scores.items():
            if not model_scores:
                continue
            avg_bleu = sum(s["bleu"] for s in model_scores) / len(model_scores)
            avg_r1 = sum(s["rouge_1"] for s in model_scores) / len(model_scores)
            avg_r2 = sum(s["rouge_2"] for s in model_scores) / len(model_scores)
            avg_rl = sum(s["rouge_l"] for s in model_scores) / len(model_scores)
            lines.append(
                f"| {model_name} | {avg_bleu:.3f} | {avg_r1:.3f} | "
                f"{avg_r2:.3f} | {avg_rl:.3f} |"
            )

        return "\n".join(lines)

    def _save_outputs(self, outputs: list[ModelOutput], path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for out in outputs:
                entry = {
                    "example_id": out.example_id,
                    "model_name": out.model_name,
                    "input": out.input_text,
                    "reference": out.reference_output,
                    "output": out.generated_output,
                    "latency_ms": out.latency_ms,
                }
                f.write(json.dumps(entry) + "\n")

    def _load_outputs(self, path: str) -> list[ModelOutput]:
        outputs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line.strip())
                outputs.append(ModelOutput(
                    example_id=entry["example_id"],
                    model_name=entry["model_name"],
                    input_text=entry["input"],
                    reference_output=entry["reference"],
                    generated_output=entry["output"],
                    latency_ms=entry.get("latency_ms", 0),
                ))
        return outputs
