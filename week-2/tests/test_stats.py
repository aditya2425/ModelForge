"""Tests for dataset statistics."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.schemas import CodeReviewExample
from src.data.stats import compute_stats, format_stats


def _make(id, category="bug", language="python", severity="medium",
          code="def foo():\n    return 42", review="This function returns 42 and is well structured."):
    return CodeReviewExample(
        id=id,
        instruction="Review this code.",
        input=code,
        output=review,
        category=category,
        language=language,
        severity=severity,
    )


class TestComputeStats:
    def test_empty_dataset(self):
        stats = compute_stats([])
        assert stats.total_examples == 0
        assert stats.category_distribution == {}

    def test_total_count(self):
        examples = [_make(f"ex-{i}") for i in range(5)]
        stats = compute_stats(examples)
        assert stats.total_examples == 5

    def test_category_distribution(self):
        examples = [
            _make("a", category="bug"),
            _make("b", category="bug"),
            _make("c", category="security"),
        ]
        stats = compute_stats(examples)
        assert stats.category_distribution["bug"] == 2
        assert stats.category_distribution["security"] == 1

    def test_language_distribution(self):
        examples = [
            _make("a", language="python"),
            _make("b", language="javascript"),
            _make("c", language="python"),
        ]
        stats = compute_stats(examples)
        assert stats.language_distribution["python"] == 2
        assert stats.language_distribution["javascript"] == 1

    def test_severity_distribution(self):
        examples = [
            _make("a", severity="high"),
            _make("b", severity="low"),
            _make("c", severity="high"),
        ]
        stats = compute_stats(examples)
        assert stats.severity_distribution["high"] == 2
        assert stats.severity_distribution["low"] == 1

    def test_code_length_stats(self):
        short = "x = 1\ny = 2\nz = 3"
        long = "x = 1\n" * 100
        examples = [
            _make("a", code=short),
            _make("b", code=long),
        ]
        stats = compute_stats(examples)
        assert stats.min_code_length == len(short)
        assert stats.max_code_length == len(long)
        assert stats.avg_code_length == (len(short) + len(long)) / 2

    def test_review_length_stats(self):
        examples = [
            _make("a", review="Short review but enough chars here."),
            _make("b", review="A longer review with more detail about the code quality and suggestions."),
        ]
        stats = compute_stats(examples)
        assert stats.min_review_length < stats.max_review_length


class TestFormatStats:
    def test_format_nonempty(self):
        examples = [
            _make("a", category="bug", language="python", severity="high"),
            _make("b", category="security", language="javascript", severity="low"),
        ]
        stats = compute_stats(examples)
        output = format_stats(stats)
        assert "Total Examples: 2" in output
        assert "bug" in output
        assert "security" in output
        assert "python" in output
        assert "javascript" in output
        assert "Code Length:" in output

    def test_format_empty(self):
        stats = compute_stats([])
        output = format_stats(stats)
        assert "Total Examples: 0" in output
