"""Tests for data processors: cleaner, deduplicator, validator."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.schemas import CodeReviewExample
from src.data.processors.cleaner import clean_example, clean_batch, _normalize_whitespace
from src.data.processors.deduplicator import (
    remove_exact_duplicates,
    remove_duplicate_inputs,
    jaccard_similarity,
    remove_fuzzy_duplicates,
    deduplicate,
)
from src.data.processors.validator import validate_example, validate_batch, ValidationResult


def _make(id="t1", code="def foo():\n    return 42", review="Good function that returns 42 consistently.", **kw):
    defaults = {
        "id": id,
        "instruction": "Review this code.",
        "input": code,
        "output": review,
        "category": "bug",
        "language": "python",
        "severity": "medium",
    }
    defaults.update(kw)
    return CodeReviewExample(**defaults)


class TestNormalizeWhitespace:
    def test_strips_trailing_whitespace(self):
        assert _normalize_whitespace("hello   \nworld  ") == "hello\nworld"

    def test_removes_leading_blank_lines(self):
        assert _normalize_whitespace("\n\nhello\nworld") == "hello\nworld"

    def test_removes_trailing_blank_lines(self):
        assert _normalize_whitespace("hello\nworld\n\n") == "hello\nworld"

    def test_preserves_indentation(self):
        text = "def foo():\n    return 42"
        assert _normalize_whitespace(text) == text


class TestCleaner:
    def test_clean_valid_example(self):
        ex = _make()
        result = clean_example(ex)
        assert result is not None
        assert result.id == ex.id

    def test_clean_discards_short_code(self):
        # Pydantic requires min_length=10, so test with borderline input
        # that the cleaner's _normalize_whitespace strips below threshold
        ex = _make(code="\n\n\n  x = 1     \n\n\n")  # Normalizes to "  x = 1" (7 chars)
        result = clean_example(ex)
        assert result is None

    def test_clean_discards_short_review(self):
        ex = _make(review="\n\n  OK fine  \n\n")  # Normalizes to "  OK fine" (9 chars)
        result = clean_example(ex)
        assert result is None

    def test_clean_batch(self):
        examples = [_make(id="a"), _make(id="b", code="\n\n  x = 1   \n\n")]
        cleaned = clean_batch(examples)
        assert len(cleaned) == 1
        assert cleaned[0].id == "a"


class TestDeduplicator:
    def test_remove_exact_duplicates(self):
        ex1 = _make(id="a")
        ex2 = _make(id="b")  # Same content, different ID
        result = remove_exact_duplicates([ex1, ex2])
        assert len(result) == 1

    def test_keeps_different_content(self):
        ex1 = _make(id="a", code="def foo():\n    return 1")
        ex2 = _make(id="b", code="def bar():\n    return 2")
        result = remove_exact_duplicates([ex1, ex2])
        assert len(result) == 2

    def test_remove_duplicate_inputs(self):
        ex1 = _make(id="a", review="Review A is quite detailed.")
        ex2 = _make(id="b", review="Review B is different but same code input.")
        result = remove_duplicate_inputs([ex1, ex2])
        assert len(result) == 1

    def test_jaccard_identical(self):
        assert jaccard_similarity("hello world", "hello world") == 1.0

    def test_jaccard_different(self):
        sim = jaccard_similarity("hello world", "foo bar baz")
        assert sim == 0.0

    def test_jaccard_partial(self):
        sim = jaccard_similarity("hello world foo", "hello world bar")
        assert 0.0 < sim < 1.0

    def test_jaccard_empty(self):
        assert jaccard_similarity("", "hello") == 0.0

    def test_remove_fuzzy_duplicates(self):
        ex1 = _make(id="a", code="def foo():\n    return 42\n    # original")
        ex2 = _make(id="b", code="def foo():\n    return 42\n    # copy")
        result = remove_fuzzy_duplicates([ex1, ex2], threshold=0.7)
        assert len(result) == 1

    def test_deduplicate_full_pipeline(self):
        examples = [
            _make(id="a"),
            _make(id="b"),  # Exact dup
            _make(id="c", code="def bar():\n    return 99\n    # unique code here"),
        ]
        result = deduplicate(examples)
        assert len(result) == 2


class TestValidator:
    def test_valid_example(self):
        ex = _make()
        result = validate_example(ex)
        assert result.is_valid is True
        assert result.errors == []

    def test_code_too_short(self):
        ex = _make(code="x = 1\ny = 2")  # Short but valid Pydantic (>10 chars)
        result = validate_example(ex)
        assert result.is_valid is False
        assert any("Code too short" in e for e in result.errors)

    def test_review_too_short(self):
        ex = _make(review="Looks good to me")  # <30 chars
        result = validate_example(ex)
        assert result.is_valid is False
        assert any("Review too short" in e for e in result.errors)

    def test_too_few_lines(self):
        ex = _make(code="x = 1; y = 2; z = 3; a = 4")  # Single line but long enough
        result = validate_example(ex)
        assert result.is_valid is False
        assert any("too few lines" in e for e in result.errors)

    def test_validate_batch(self):
        examples = [
            _make(id="good"),
            _make(id="bad", code="x = 1\ny = 2"),  # Too short
        ]
        valid, rejected = validate_batch(examples)
        assert len(valid) == 1
        assert len(rejected) == 1
        assert rejected[0][0] == "bad"
