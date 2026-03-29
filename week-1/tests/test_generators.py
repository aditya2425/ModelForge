"""Tests for code review generators."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.generators.templates import get_instruction, REVIEW_INSTRUCTIONS
from src.data.generators.code_snippets import (
    SNIPPETS,
    get_snippets_by_category,
    get_snippets_by_language,
)
from src.data.generators.synthetic import (
    generate_from_snippet,
    generate_all_from_snippets,
    _parse_synthetic_response,
)
from src.data.schemas import ReviewCategory, CodeLanguage


class TestTemplates:
    def test_all_categories_have_templates(self):
        for cat in ReviewCategory:
            assert cat.value in REVIEW_INSTRUCTIONS, f"Missing templates for {cat.value}"

    def test_get_instruction_returns_string(self):
        instruction = get_instruction("bug")
        assert isinstance(instruction, str)
        assert len(instruction) > 10

    def test_get_instruction_cycles(self):
        templates = REVIEW_INSTRUCTIONS["bug"]
        # Index wraps around
        for i in range(len(templates) + 2):
            result = get_instruction("bug", i)
            assert result == templates[i % len(templates)]

    def test_unknown_category_falls_back(self):
        result = get_instruction("unknown_category")
        assert isinstance(result, str)
        assert len(result) > 0


class TestCodeSnippets:
    def test_snippets_not_empty(self):
        assert len(SNIPPETS) >= 20

    def test_snippet_fields(self):
        for s in SNIPPETS:
            assert len(s.code) > 0
            assert len(s.expected_issue) > 0
            assert len(s.suggested_fix) > 0
            assert s.severity in ("low", "medium", "high", "critical")

    def test_all_categories_covered(self):
        categories = {s.category for s in SNIPPETS}
        for cat in ReviewCategory:
            assert cat.value in categories, f"No snippets for category: {cat.value}"

    def test_multiple_languages_covered(self):
        languages = {s.language for s in SNIPPETS}
        assert len(languages) >= 4

    def test_get_snippets_by_category(self):
        bug_snippets = get_snippets_by_category("bug")
        assert len(bug_snippets) >= 2
        assert all(s.category == "bug" for s in bug_snippets)

    def test_get_snippets_by_language(self):
        py_snippets = get_snippets_by_language("python")
        assert len(py_snippets) >= 5
        assert all(s.language == "python" for s in py_snippets)


class TestSyntheticGeneration:
    def test_generate_from_snippet(self):
        snippet = SNIPPETS[0]
        example = generate_from_snippet(snippet)
        assert example.id.startswith("snippet-")
        assert example.category == ReviewCategory(snippet.category)
        assert example.language == CodeLanguage(snippet.language)
        assert len(example.input) > 0
        assert len(example.output) > 0

    def test_generate_all_from_snippets(self):
        examples = generate_all_from_snippets()
        assert len(examples) == len(SNIPPETS)
        ids = {ex.id for ex in examples}
        assert len(ids) == len(examples)  # All unique IDs

    def test_parse_valid_json_response(self):
        response = """[
            {"code": "def foo():\\n    return None\\n    print('unreachable')",
             "review": "Dead code after return statement. The print will never execute.",
             "severity": "medium"}
        ]"""
        examples = _parse_synthetic_response(response, "bug", "python")
        assert len(examples) == 1
        assert examples[0].category == ReviewCategory.BUG
        assert examples[0].language == CodeLanguage.PYTHON

    def test_parse_json_with_markdown_fences(self):
        response = """```json
[{"code": "x = eval(input())", "review": "Using eval on user input is dangerous.", "severity": "critical"}]
```"""
        examples = _parse_synthetic_response(response, "security", "python")
        assert len(examples) == 1

    def test_parse_invalid_json(self):
        examples = _parse_synthetic_response("not json at all", "bug", "python")
        assert examples == []

    def test_parse_skips_short_entries(self):
        response = '[{"code": "x", "review": "y", "severity": "low"}]'
        examples = _parse_synthetic_response(response, "bug", "python")
        assert len(examples) == 0  # Both too short

    def test_parse_fixes_invalid_severity(self):
        response = """[{"code": "def foo():\\n    x = 1\\n    return x",
                        "review": "This function could use a docstring for clarity.",
                        "severity": "extreme"}]"""
        examples = _parse_synthetic_response(response, "documentation", "python")
        assert len(examples) == 1
        assert examples[0].severity == "medium"  # Fallback
