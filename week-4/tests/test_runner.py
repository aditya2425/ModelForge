"""Tests for the evaluation runner."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.runner import EvaluationRunner, ModelOutput
from src.evaluation.models.hf_model import MockEvalModel
from src.data.schemas import CodeReviewExample


def _make_example(id="t1"):
    return CodeReviewExample(
        id=id,
        instruction="Review this code for bugs.",
        input="def foo():\n    return 42 / 0",
        output="Division by zero error. The function will always raise a ZeroDivisionError.",
        category="bug",
        language="python",
        severity="critical",
    )


class TestEvaluationRunner:
    def test_register_model(self):
        runner = EvaluationRunner()
        mock = MockEvalModel("test-model")
        runner.register_model("test", mock)
        assert "test" in runner.models

    def test_run_inference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = EvaluationRunner(results_dir=tmpdir)
            runner.register_model("mock", MockEvalModel("mock", "This has a bug."))

            examples = [_make_example("a"), _make_example("b")]
            outputs = runner.run_inference(examples, force=True)

            assert "mock" in outputs
            assert len(outputs["mock"]) == 2
            assert outputs["mock"][0].generated_output == "This has a bug."

    def test_saves_output_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = EvaluationRunner(results_dir=tmpdir)
            runner.register_model("mock", MockEvalModel("mock", "Review."))

            runner.run_inference([_make_example()], force=True)

            output_path = os.path.join(tmpdir, "outputs", "mock.jsonl")
            assert os.path.exists(output_path)

    def test_loads_cached_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = EvaluationRunner(results_dir=tmpdir)
            runner.register_model("mock", MockEvalModel("mock", "First run."))

            # First run
            runner.run_inference([_make_example()], force=True)

            # Second run should load from cache
            runner2 = EvaluationRunner(results_dir=tmpdir)
            runner2.register_model("mock", MockEvalModel("mock", "Second run."))
            outputs = runner2.run_inference([_make_example()], force=False)

            # Should get cached "First run." not "Second run."
            assert outputs["mock"][0].generated_output == "First run."

    def test_run_surface_metrics(self):
        runner = EvaluationRunner()
        outputs = {
            "mock": [
                ModelOutput(
                    example_id="t1",
                    model_name="mock",
                    input_text="test",
                    reference_output="Division by zero error in the function.",
                    generated_output="This function has a division by zero bug.",
                ),
            ]
        }
        scores = runner.run_surface_metrics(outputs)
        assert "mock" in scores
        assert len(scores["mock"]) == 1
        assert "bleu" in scores["mock"][0]
        assert "rouge_1" in scores["mock"][0]

    def test_generate_report(self):
        runner = EvaluationRunner()
        scores = {
            "model_a": [{"bleu": 0.5, "rouge_1": 0.6, "rouge_2": 0.4, "rouge_l": 0.55}],
            "model_b": [{"bleu": 0.7, "rouge_1": 0.8, "rouge_2": 0.6, "rouge_l": 0.75}],
        }
        report = runner.generate_report(scores)
        assert "model_a" in report
        assert "model_b" in report
        assert "BLEU" in report


class TestModelOutput:
    def test_creation(self):
        out = ModelOutput(
            example_id="t1",
            model_name="test",
            input_text="input",
            reference_output="ref",
            generated_output="gen",
            latency_ms=100.0,
        )
        assert out.example_id == "t1"
        assert out.latency_ms == 100.0

    def test_default_latency(self):
        out = ModelOutput(
            example_id="t1",
            model_name="test",
            input_text="input",
            reference_output="ref",
            generated_output="gen",
        )
        assert out.latency_ms == 0.0
