"""Tests for Pydantic data schemas."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from pydantic import ValidationError

from src.data.schemas import (
    CodeReviewExample,
    ChatMessage,
    ChatExample,
    ReviewCategory,
    CodeLanguage,
)


class TestReviewCategory:
    def test_all_categories_exist(self):
        expected = {"bug", "security", "performance", "style", "best_practice",
                    "error_handling", "naming", "documentation"}
        assert {c.value for c in ReviewCategory} == expected

    def test_string_enum(self):
        assert ReviewCategory.BUG == "bug"
        assert isinstance(ReviewCategory.BUG, str)


class TestCodeLanguage:
    def test_all_languages_exist(self):
        expected = {"python", "javascript", "typescript", "java", "go"}
        assert {l.value for l in CodeLanguage} == expected


class TestCodeReviewExample:
    def _make_example(self, **overrides):
        defaults = {
            "id": "test-001",
            "instruction": "Review this code.",
            "input": "def foo():\n    return 42",
            "output": "This function is well written and returns a constant value.",
            "category": "bug",
            "language": "python",
            "severity": "medium",
        }
        defaults.update(overrides)
        return CodeReviewExample(**defaults)

    def test_valid_example(self):
        ex = self._make_example()
        assert ex.id == "test-001"
        assert ex.category == ReviewCategory.BUG
        assert ex.language == CodeLanguage.PYTHON

    def test_invalid_category(self):
        with pytest.raises(ValidationError):
            self._make_example(category="invalid_cat")

    def test_invalid_language(self):
        with pytest.raises(ValidationError):
            self._make_example(language="rust")

    def test_invalid_severity(self):
        with pytest.raises(ValidationError):
            self._make_example(severity="extreme")

    def test_input_too_short(self):
        with pytest.raises(ValidationError):
            self._make_example(input="short")

    def test_output_too_short(self):
        with pytest.raises(ValidationError):
            self._make_example(output="bad")

    def test_default_metadata(self):
        ex = self._make_example()
        assert ex.metadata == {}

    def test_custom_metadata(self):
        ex = self._make_example(metadata={"source": "synthetic"})
        assert ex.metadata["source"] == "synthetic"


class TestChatMessage:
    def test_valid_message(self):
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"

    def test_invalid_role(self):
        with pytest.raises(ValidationError):
            ChatMessage(role="moderator", content="Hello")

    def test_empty_content(self):
        with pytest.raises(ValidationError):
            ChatMessage(role="user", content="")


class TestChatExample:
    def test_from_review_example(self):
        ex = CodeReviewExample(
            id="test-001",
            instruction="Review this code.",
            input="def foo():\n    return 42",
            output="Good function but add a docstring.",
            category="style",
            language="python",
            severity="low",
        )
        chat = ChatExample.from_review_example(ex)

        assert chat.id == "test-001"
        assert len(chat.messages) == 3
        assert chat.messages[0].role == "system"
        assert chat.messages[1].role == "user"
        assert chat.messages[2].role == "assistant"
        assert "Review this code." in chat.messages[1].content
        assert "def foo()" in chat.messages[1].content
        assert "docstring" in chat.messages[2].content

    def test_preserves_category_and_language(self):
        ex = CodeReviewExample(
            id="test-002",
            instruction="Review.",
            input="function x() { return 1; }",
            output="This function could use a better name.",
            category="naming",
            language="javascript",
            severity="low",
        )
        chat = ChatExample.from_review_example(ex)
        assert chat.category == ReviewCategory.NAMING
        assert chat.language == CodeLanguage.JAVASCRIPT
