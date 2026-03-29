"""Tests for surface metrics: BLEU and ROUGE."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.metrics.surface import compute_bleu, compute_rouge, compute_all_surface


class TestBLEU:
    def test_identical_strings(self):
        text = "This code has a bug in the error handling logic."
        score = compute_bleu(text, text)
        assert score > 0.9

    def test_completely_different(self):
        score = compute_bleu("The cat sat on the mat.", "Purple elephants dance freely.")
        assert score < 0.1

    def test_partial_overlap(self):
        ref = "This code has a security vulnerability in the input validation."
        hyp = "This code has a bug in the validation of user input."
        score = compute_bleu(ref, hyp)
        assert 0.0 < score < 1.0

    def test_empty_reference(self):
        assert compute_bleu("", "some text") == 0.0

    def test_empty_hypothesis(self):
        assert compute_bleu("some text", "") == 0.0

    def test_returns_float(self):
        score = compute_bleu("hello world", "hello world")
        assert isinstance(score, float)


class TestROUGE:
    def test_identical_strings(self):
        text = "This code has a bug in the error handling logic."
        scores = compute_rouge(text, text)
        assert scores["rouge_1"] > 0.99
        assert scores["rouge_2"] > 0.99
        assert scores["rouge_l"] > 0.99

    def test_completely_different(self):
        scores = compute_rouge("The cat sat on mat.", "Purple elephants dance freely.")
        assert scores["rouge_1"] < 0.1

    def test_partial_overlap(self):
        ref = "This code has a security vulnerability."
        hyp = "This code has a bug in the logic."
        scores = compute_rouge(ref, hyp)
        assert 0.0 < scores["rouge_1"] < 1.0

    def test_returns_all_keys(self):
        scores = compute_rouge("hello world", "hello there")
        assert "rouge_1" in scores
        assert "rouge_2" in scores
        assert "rouge_l" in scores


class TestComputeAllSurface:
    def test_returns_all_metrics(self):
        scores = compute_all_surface("hello world foo", "hello world bar")
        assert "bleu" in scores
        assert "rouge_1" in scores
        assert "rouge_2" in scores
        assert "rouge_l" in scores

    def test_all_values_are_floats(self):
        scores = compute_all_surface("testing metrics", "testing metrics")
        for key, val in scores.items():
            assert isinstance(val, float), f"{key} is not float"
