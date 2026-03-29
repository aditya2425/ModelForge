"""Tests for LLM-as-judge evaluation (no live API calls)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.metrics.llm_judge import (
    build_judge_prompt,
    parse_judge_response,
    JudgeResult,
    JUDGE_SYSTEM_PROMPT,
)


class TestBuildJudgePrompt:
    def test_includes_code(self):
        prompt = build_judge_prompt("def foo(): pass", "Good code.", "Nice code.")
        assert "def foo(): pass" in prompt

    def test_includes_reference(self):
        prompt = build_judge_prompt("code", "This is the reference.", "candidate")
        assert "This is the reference." in prompt

    def test_includes_candidate(self):
        prompt = build_judge_prompt("code", "reference", "This is the candidate.")
        assert "This is the candidate." in prompt

    def test_has_sections(self):
        prompt = build_judge_prompt("code", "ref", "cand")
        assert "Original Code" in prompt
        assert "Reference Review" in prompt
        assert "Candidate Review" in prompt


class TestParseJudgeResponse:
    def test_valid_json(self):
        response = '{"score": 8, "reasoning": "Good review.", "issue_detected": true, "actionable": true}'
        result = parse_judge_response(response)
        assert result.score == 8.0
        assert result.reasoning == "Good review."
        assert result.issue_detected is True
        assert result.actionable is True

    def test_json_with_markdown_fences(self):
        response = '```json\n{"score": 7, "reasoning": "OK", "issue_detected": true, "actionable": false}\n```'
        result = parse_judge_response(response)
        assert result.score == 7.0

    def test_invalid_json(self):
        result = parse_judge_response("not json at all")
        assert result.score == 0.0
        assert "Failed" in result.reasoning

    def test_missing_fields(self):
        response = '{"score": 5}'
        result = parse_judge_response(response)
        assert result.score == 5.0
        assert result.reasoning == ""
        assert result.issue_detected is False

    def test_score_as_string(self):
        response = '{"score": "9", "reasoning": "Excellent", "issue_detected": true, "actionable": true}'
        result = parse_judge_response(response)
        assert result.score == 9.0

    def test_returns_judge_result(self):
        response = '{"score": 6, "reasoning": "Decent", "issue_detected": false, "actionable": false}'
        result = parse_judge_response(response)
        assert isinstance(result, JudgeResult)


class TestJudgeSystemPrompt:
    def test_prompt_not_empty(self):
        assert len(JUDGE_SYSTEM_PROMPT) > 100

    def test_mentions_scoring(self):
        assert "1-10" in JUDGE_SYSTEM_PROMPT or "score" in JUDGE_SYSTEM_PROMPT.lower()

    def test_mentions_json(self):
        assert "JSON" in JUDGE_SYSTEM_PROMPT
