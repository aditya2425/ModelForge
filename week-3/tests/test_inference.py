"""Tests for inference module (unit tests, no model loading)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.inference.generate import generate_review


class TestGenerateReview:
    def test_function_exists(self):
        assert callable(generate_review)

    def test_function_signature(self):
        import inspect
        sig = inspect.signature(generate_review)
        params = list(sig.parameters.keys())
        assert "model" in params
        assert "tokenizer" in params
        assert "code" in params
        assert "instruction" in params
        assert "max_new_tokens" in params
        assert "temperature" in params
