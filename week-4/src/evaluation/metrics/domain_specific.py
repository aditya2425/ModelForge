"""Domain-specific metrics for code review quality."""

from __future__ import annotations

import re


def code_reference_score(review: str, code: str) -> float:
    """Score how well the review references specific code elements.

    Checks for: variable names, function names, line references, quoted code.
    Returns 0.0 to 1.0.
    """
    signals = 0
    max_signals = 4

    # Check for backtick-quoted code references
    if re.search(r'`[^`]+`', review):
        signals += 1

    # Check for line number references
    if re.search(r'line\s*\d+', review, re.IGNORECASE):
        signals += 1

    # Check for quoted identifiers from the code
    identifiers = set(re.findall(r'\b([a-zA-Z_]\w+)\b', code))
    review_words = set(re.findall(r'\b([a-zA-Z_]\w+)\b', review))
    overlap = identifiers & review_words
    # Exclude common words
    common = {"the", "is", "in", "to", "for", "of", "and", "or", "not", "if", "def",
              "return", "class", "this", "that", "with", "from", "import", "true", "false",
              "None", "True", "False", "self", "function", "var", "let", "const"}
    meaningful_overlap = overlap - common
    if len(meaningful_overlap) >= 2:
        signals += 1

    # Check for code block in review
    if "```" in review:
        signals += 1

    return signals / max_signals


def severity_alignment_score(review: str, expected_severity: str) -> float:
    """Score how well the review's urgency matches the expected severity.

    Returns 1.0 for good alignment, 0.0 for misalignment.
    """
    review_lower = review.lower()

    critical_words = {"critical", "severe", "urgent", "dangerous", "vulnerability",
                      "exploit", "attack", "injection", "immediately"}
    high_words = {"important", "significant", "serious", "should fix", "must fix",
                  "error", "bug", "wrong", "broken", "incorrect"}
    low_words = {"minor", "consider", "suggestion", "nitpick", "optional",
                 "could", "might want", "style", "cosmetic"}

    has_critical = any(w in review_lower for w in critical_words)
    has_high = any(w in review_lower for w in high_words)
    has_low = any(w in review_lower for w in low_words)

    if expected_severity == "critical":
        if has_critical:
            return 1.0
        if has_high:
            return 0.5
        return 0.0

    if expected_severity == "high":
        if has_high or has_critical:
            return 1.0
        if has_low:
            return 0.25
        return 0.5  # Neutral

    if expected_severity in ("medium", "low"):
        if has_critical:
            return 0.25  # Overreacting
        return 1.0  # Any tone is fine for low/medium

    return 0.5


def compute_domain_metrics(
    review: str,
    code: str,
    severity: str,
    issue_detected: bool = False,
    actionable: bool = False,
) -> dict[str, float]:
    """Compute all domain-specific metrics."""
    return {
        "code_reference_score": code_reference_score(review, code),
        "severity_alignment": severity_alignment_score(review, severity),
        "issue_detected": 1.0 if issue_detected else 0.0,
        "actionable": 1.0 if actionable else 0.0,
    }
