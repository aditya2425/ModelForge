"""Tests for domain-specific metrics."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.metrics.domain_specific import (
    code_reference_score,
    severity_alignment_score,
    compute_domain_metrics,
)


class TestCodeReferenceScore:
    def test_no_references(self):
        score = code_reference_score("This is bad code.", "def foo(): pass")
        assert score == 0.0

    def test_backtick_reference(self):
        score = code_reference_score("The `foo` function is wrong.", "def foo(): pass")
        assert score > 0.0

    def test_code_block_reference(self):
        review = "Fix it like this:\n```\ndef foo(): return 1\n```"
        score = code_reference_score(review, "def foo(): pass")
        assert score > 0.0

    def test_identifier_overlap(self):
        review = "The function foo has an issue with the variable result."
        code = "def foo():\n    result = compute()\n    return result"
        score = code_reference_score(review, code)
        assert score > 0.0

    def test_high_quality_review(self):
        review = "The `calculate` function on line 3 has a bug. Fix with:\n```\nreturn calculate(x)\n```"
        code = "def calculate(x):\n    y = x * 2\n    return y"
        score = code_reference_score(review, code)
        assert score >= 0.5


class TestSeverityAlignmentScore:
    def test_critical_with_critical_words(self):
        score = severity_alignment_score("This is a critical vulnerability!", "critical")
        assert score == 1.0

    def test_critical_with_high_words(self):
        score = severity_alignment_score("This is an important bug.", "critical")
        assert score == 0.5

    def test_critical_with_no_urgency(self):
        score = severity_alignment_score("Consider changing this.", "critical")
        assert score == 0.0

    def test_low_with_critical_words(self):
        score = severity_alignment_score("Critical vulnerability found!", "low")
        assert score < 1.0

    def test_low_with_low_words(self):
        score = severity_alignment_score("Minor style suggestion.", "low")
        assert score == 1.0

    def test_high_with_high_words(self):
        score = severity_alignment_score("This is an important error.", "high")
        assert score == 1.0


class TestComputeDomainMetrics:
    def test_returns_all_keys(self):
        metrics = compute_domain_metrics(
            review="Review text here.",
            code="def foo(): pass",
            severity="medium",
        )
        assert "code_reference_score" in metrics
        assert "severity_alignment" in metrics
        assert "issue_detected" in metrics
        assert "actionable" in metrics

    def test_issue_detected_flag(self):
        metrics = compute_domain_metrics("review", "code", "low", issue_detected=True)
        assert metrics["issue_detected"] == 1.0

    def test_actionable_flag(self):
        metrics = compute_domain_metrics("review", "code", "low", actionable=True)
        assert metrics["actionable"] == 1.0
