"""Tests for dashboard data transformation logic (no Streamlit dependency)."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _load_scores(scores_dir: str) -> dict[str, list[dict]]:
    """Mirror of app._load_scores for testing without Streamlit."""
    model_scores = {}
    if not os.path.exists(scores_dir):
        return model_scores
    for f in os.listdir(scores_dir):
        if f.endswith("_scores.json"):
            model = f.replace("_scores.json", "")
            with open(os.path.join(scores_dir, f)) as fh:
                model_scores[model] = json.load(fh)
    return model_scores


def _load_outputs(outputs_dir: str) -> dict[str, list[dict]]:
    """Mirror of app._load_outputs for testing without Streamlit."""
    model_outputs = {}
    if not os.path.exists(outputs_dir):
        return model_outputs
    for f in os.listdir(outputs_dir):
        if f.endswith(".jsonl"):
            model = f.replace(".jsonl", "")
            entries = []
            with open(os.path.join(outputs_dir, f)) as fh:
                for line in fh:
                    if line.strip():
                        entries.append(json.loads(line))
            model_outputs[model] = entries
    return model_outputs


class TestLoadScores:
    def test_empty_dir(self, tmp_path):
        scores = _load_scores(str(tmp_path))
        assert scores == {}

    def test_nonexistent_dir(self, tmp_path):
        scores = _load_scores(str(tmp_path / "nonexistent"))
        assert scores == {}

    def test_loads_single_model(self, tmp_path):
        data = [{"bleu": 0.5, "rouge_1": 0.6}]
        (tmp_path / "mock_base_scores.json").write_text(json.dumps(data))
        scores = _load_scores(str(tmp_path))
        assert "mock_base" in scores
        assert len(scores["mock_base"]) == 1
        assert scores["mock_base"][0]["bleu"] == 0.5

    def test_loads_multiple_models(self, tmp_path):
        for name in ["model_a", "model_b"]:
            data = [{"bleu": 0.5}]
            (tmp_path / f"{name}_scores.json").write_text(json.dumps(data))
        scores = _load_scores(str(tmp_path))
        assert len(scores) == 2
        assert "model_a" in scores
        assert "model_b" in scores

    def test_ignores_non_score_files(self, tmp_path):
        (tmp_path / "readme.txt").write_text("not a score file")
        (tmp_path / "model_a_scores.json").write_text(json.dumps([{"bleu": 0.5}]))
        scores = _load_scores(str(tmp_path))
        assert len(scores) == 1

    def test_model_name_extraction(self, tmp_path):
        (tmp_path / "finetuned_mistral_scores.json").write_text(json.dumps([{"bleu": 0.3}]))
        scores = _load_scores(str(tmp_path))
        assert "finetuned_mistral" in scores


class TestLoadOutputs:
    def test_empty_dir(self, tmp_path):
        outputs = _load_outputs(str(tmp_path))
        assert outputs == {}

    def test_nonexistent_dir(self, tmp_path):
        outputs = _load_outputs(str(tmp_path / "nonexistent"))
        assert outputs == {}

    def test_loads_jsonl(self, tmp_path):
        lines = [
            json.dumps({"input": "code1", "output": "review1"}),
            json.dumps({"input": "code2", "output": "review2"}),
        ]
        (tmp_path / "mock_base.jsonl").write_text("\n".join(lines))
        outputs = _load_outputs(str(tmp_path))
        assert "mock_base" in outputs
        assert len(outputs["mock_base"]) == 2
        assert outputs["mock_base"][0]["input"] == "code1"

    def test_skips_empty_lines(self, tmp_path):
        content = json.dumps({"input": "a"}) + "\n\n" + json.dumps({"input": "b"}) + "\n"
        (tmp_path / "model.jsonl").write_text(content)
        outputs = _load_outputs(str(tmp_path))
        assert len(outputs["model"]) == 2

    def test_ignores_non_jsonl(self, tmp_path):
        (tmp_path / "notes.txt").write_text("not jsonl")
        (tmp_path / "model.jsonl").write_text(json.dumps({"input": "a"}) + "\n")
        outputs = _load_outputs(str(tmp_path))
        assert len(outputs) == 1

    def test_multiple_models(self, tmp_path):
        for name in ["base", "finetuned"]:
            (tmp_path / f"{name}.jsonl").write_text(json.dumps({"input": "x"}) + "\n")
        outputs = _load_outputs(str(tmp_path))
        assert len(outputs) == 2


class TestModuleImports:
    def test_cost_calculator_importable(self):
        from src.analysis import cost_calculator
        assert hasattr(cost_calculator, "compute_training_cost")
        assert hasattr(cost_calculator, "compute_inference_cost")
        assert hasattr(cost_calculator, "compute_breakeven")

    def test_recommendations_importable(self):
        from src.analysis import recommendations
        assert hasattr(recommendations, "recommend")
        assert hasattr(recommendations, "compare_approaches")

    def test_settings_has_dashboard_port(self):
        from src.config.settings import DASHBOARD_PORT
        assert isinstance(DASHBOARD_PORT, int)
        assert DASHBOARD_PORT > 0
