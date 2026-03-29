"""Tests for semantic metrics: BERTScore.

Note: BERTScore tests require downloading roberta-base (~500MB) on first run.
These tests are marked as slow and skipped by default.
Run with: pytest tests/test_semantic_metrics.py --run-slow
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest



class TestBERTScoreUnit:
    """Unit tests that don't require downloading models."""

    def test_import(self):
        from src.evaluation.metrics.semantic import compute_bertscore, compute_bertscore_single
        assert callable(compute_bertscore)
        assert callable(compute_bertscore_single)

    def test_function_signatures(self):
        import inspect
        from src.evaluation.metrics.semantic import compute_bertscore
        sig = inspect.signature(compute_bertscore)
        params = list(sig.parameters.keys())
        assert "references" in params
        assert "hypotheses" in params
        assert "model_type" in params


@pytest.mark.slow
class TestBERTScoreIntegration:
    """Integration tests that download and run roberta-base."""

    def test_identical_strings_high_score(self):
        from src.evaluation.metrics.semantic import compute_bertscore_single
        score = compute_bertscore_single(
            "This code has a serious security vulnerability.",
            "This code has a serious security vulnerability.",
        )
        assert score > 0.95

    def test_similar_strings(self):
        from src.evaluation.metrics.semantic import compute_bertscore_single
        score = compute_bertscore_single(
            "This code has a security vulnerability in input handling.",
            "There is a security flaw in the way this code processes input.",
        )
        assert score > 0.7

    def test_batch_processing(self):
        from src.evaluation.metrics.semantic import compute_bertscore
        refs = ["Hello world", "Python is great"]
        hyps = ["Hello world", "Python is wonderful"]
        scores = compute_bertscore(refs, hyps)
        assert len(scores) == 2
        assert all(isinstance(s, float) for s in scores)
