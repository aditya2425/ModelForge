"""Tests for report generation."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.report import generate_full_report


class TestGenerateFullReport:
    def _create_scores_dir(self, tmpdir, model_scores):
        scores_dir = os.path.join(tmpdir, "scores")
        os.makedirs(scores_dir, exist_ok=True)
        for model_name, scores in model_scores.items():
            path = os.path.join(scores_dir, f"{model_name}_scores.json")
            with open(path, "w") as f:
                json.dump(scores, f)
        return scores_dir

    def test_empty_scores_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = generate_full_report(os.path.join(tmpdir, "nonexistent"))
            assert "No scores found" in report

    def test_single_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "model_a": [
                    {"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.55},
                    {"bleu": 0.7, "rouge_1": 0.8, "rouge_2": 0.6, "rouge_l": 0.75},
                ],
            })
            report = generate_full_report(scores_dir)
            assert "model_a" in report
            assert "0.600" in report  # Average BLEU

    def test_multiple_models(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "model_a": [{"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.55}],
                "model_b": [{"bleu": 0.8, "rouge_1": 0.9, "rouge_2": 0.7, "rouge_l": 0.85}],
            })
            report = generate_full_report(scores_dir)
            assert "model_a" in report
            assert "model_b" in report

    def test_report_has_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "test": [{"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.5}],
            })
            report = generate_full_report(scores_dir)
            assert "Summary" in report

    def test_report_has_best_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "weak": [{"bleu": 0.2, "rouge_1": 0.3, "rouge_2": 0.1, "rouge_l": 0.25}],
                "strong": [{"bleu": 0.9, "rouge_1": 0.95, "rouge_2": 0.8, "rouge_l": 0.9}],
            })
            report = generate_full_report(scores_dir)
            assert "Best Model" in report
            assert "strong" in report

    def test_saves_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "test": [{"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.5}],
            })
            output_path = os.path.join(tmpdir, "reports", "report.md")
            generate_full_report(scores_dir, output_path=output_path)
            assert os.path.exists(output_path)

    def test_contains_markdown_table(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            scores_dir = self._create_scores_dir(tmpdir, {
                "test": [{"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.5}],
            })
            report = generate_full_report(scores_dir)
            assert "|" in report  # Markdown table
            assert "BLEU" in report
