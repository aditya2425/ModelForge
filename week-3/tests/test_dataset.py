"""Tests for HuggingFace dataset loading and formatting."""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.schemas import CodeReviewExample, ChatExample
from src.data.dataset import (
    load_jsonl,
    examples_to_chat_format,
    format_for_tokenizer,
    SYSTEM_PROMPT,
)


def _make_example(id="t1"):
    return CodeReviewExample(
        id=id,
        instruction="Review this code.",
        input="def foo():\n    return 42",
        output="This function returns a hardcoded value which limits reusability.",
        category="style",
        language="python",
        severity="low",
    )


class TestLoadJsonl:
    def test_load_valid_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(_make_example("a").model_dump_json() + "\n")
            f.write(_make_example("b").model_dump_json() + "\n")
            path = f.name

        try:
            examples = load_jsonl(path)
            assert len(examples) == 2
            assert examples[0].id == "a"
        finally:
            os.unlink(path)

    def test_load_empty_file(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            path = f.name

        try:
            examples = load_jsonl(path)
            assert examples == []
        finally:
            os.unlink(path)


class TestExamplesToChatFormat:
    def test_basic_conversion(self):
        examples = [_make_example()]
        chats = examples_to_chat_format(examples)
        assert len(chats) == 1
        assert "messages" in chats[0]
        assert len(chats[0]["messages"]) == 3

    def test_message_roles(self):
        chats = examples_to_chat_format([_make_example()])
        messages = chats[0]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"

    def test_system_prompt_content(self):
        chats = examples_to_chat_format([_make_example()])
        system_content = chats[0]["messages"][0]["content"]
        assert "code reviewer" in system_content.lower()

    def test_user_includes_code(self):
        chats = examples_to_chat_format([_make_example()])
        user_content = chats[0]["messages"][1]["content"]
        assert "def foo()" in user_content

    def test_assistant_is_review(self):
        chats = examples_to_chat_format([_make_example()])
        assistant_content = chats[0]["messages"][2]["content"]
        assert "hardcoded" in assistant_content


class TestFormatForTokenizer:
    def test_fallback_formatting(self):
        ex = _make_example()
        # No tokenizer — uses fallback
        text = format_for_tokenizer(ex, tokenizer=None)
        assert "<|system|>" in text
        assert "<|user|>" in text
        assert "<|assistant|>" in text

    def test_fallback_includes_code(self):
        ex = _make_example()
        text = format_for_tokenizer(ex, tokenizer=None)
        assert "def foo()" in text

    def test_fallback_includes_review(self):
        ex = _make_example()
        text = format_for_tokenizer(ex, tokenizer=None)
        assert "hardcoded" in text
