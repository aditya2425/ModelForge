"""Tests for dataset splitting."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.schemas import CodeReviewExample
from src.data.splitter import split_dataset, verify_no_overlap


def _make(id, category="bug", language="python"):
    return CodeReviewExample(
        id=id,
        instruction="Review this code.",
        input=f"def func_{id}():\n    return {id}",
        output=f"Review for function {id}: this looks reasonable overall.",
        category=category,
        language=language,
        severity="medium",
    )


def _make_dataset(n=50):
    categories = ["bug", "security", "performance", "style",
                  "best_practice", "error_handling", "naming", "documentation"]
    examples = []
    for i in range(n):
        cat = categories[i % len(categories)]
        examples.append(_make(f"ex-{i:03d}", category=cat))
    return examples


class TestSplitDataset:
    def test_split_ratios(self):
        examples = _make_dataset(100)
        splits = split_dataset(examples)
        total = sum(len(s) for s in splits.values())
        assert total == 100
        # Allow some tolerance due to rounding per category
        assert len(splits["train"]) >= 70
        assert len(splits["val"]) >= 5
        assert len(splits["test"]) >= 5

    def test_no_overlap(self):
        examples = _make_dataset(100)
        splits = split_dataset(examples)
        assert verify_no_overlap(splits) is True

    def test_all_examples_preserved(self):
        examples = _make_dataset(50)
        splits = split_dataset(examples)
        all_ids = set()
        for split_examples in splits.values():
            for ex in split_examples:
                all_ids.add(ex.id)
        assert len(all_ids) == 50

    def test_deterministic(self):
        examples = _make_dataset(50)
        splits1 = split_dataset(examples, seed=42)
        splits2 = split_dataset(examples, seed=42)
        for key in ["train", "val", "test"]:
            ids1 = [ex.id for ex in splits1[key]]
            ids2 = [ex.id for ex in splits2[key]]
            assert ids1 == ids2

    def test_different_seed_different_split(self):
        examples = _make_dataset(50)
        splits1 = split_dataset(examples, seed=42)
        splits2 = split_dataset(examples, seed=99)
        ids1 = {ex.id for ex in splits1["train"]}
        ids2 = {ex.id for ex in splits2["train"]}
        assert ids1 != ids2  # Very unlikely to be identical

    def test_stratification(self):
        examples = _make_dataset(80)  # 10 per category
        splits = split_dataset(examples)
        # Each category should appear in train
        train_cats = {ex.category.value for ex in splits["train"]}
        assert len(train_cats) == 8  # All categories represented

    def test_small_dataset(self):
        examples = _make_dataset(10)
        splits = split_dataset(examples)
        total = sum(len(s) for s in splits.values())
        assert total == 10
        assert len(splits["train"]) >= 5


class TestVerifyNoOverlap:
    def test_overlap_detected(self):
        ex = _make("shared")
        splits = {"train": [ex], "test": [ex]}
        assert verify_no_overlap(splits) is False

    def test_no_overlap_passes(self):
        splits = {"train": [_make("a")], "val": [_make("b")], "test": [_make("c")]}
        assert verify_no_overlap(splits) is True
