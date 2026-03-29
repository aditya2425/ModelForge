"""Tests for the training pipeline (unit tests, no actual model training).

The integration test (test_train_end_to_end) is skipped by default as it
requires downloading distilgpt2 (~330MB) and takes ~30 seconds on CPU.
Run with: pytest tests/test_trainer_local.py -k end_to_end --run-slow
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from src.training.qlora_config import get_local_config, TrainingConfig
from src.training.callbacks import MetricsLogger, ProgressPrinter


class TestMetricsLogger:
    def test_creates_log_dir(self, tmp_path):
        log_dir = str(tmp_path / "logs")
        logger = MetricsLogger(log_dir=log_dir)
        assert os.path.exists(log_dir)

    def test_log_path_set(self, tmp_path):
        logger = MetricsLogger(log_dir=str(tmp_path))
        assert logger.log_path.endswith("training_metrics.jsonl")


class TestProgressPrinter:
    def test_instantiation(self):
        printer = ProgressPrinter()
        assert printer is not None


class TestLocalConfig:
    def test_local_config_reasonable(self):
        config = get_local_config()
        assert config.max_steps > 0
        assert config.batch_size > 0
        assert config.learning_rate > 0
        assert config.max_seq_length > 0

    def test_output_dir(self):
        config = get_local_config()
        assert "local" in config.output_dir.lower()


# Integration test — skipped unless --run-slow is passed
def pytest_addoption(parser):
    try:
        parser.addoption("--run-slow", action="store_true", default=False)
    except ValueError:
        pass  # Option already added


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--run-slow", default=False):
        skip = pytest.mark.skip(reason="Needs --run-slow flag")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)


@pytest.mark.slow
def test_train_end_to_end(tmp_path):
    """Integration test: train distilgpt2 for 5 steps on CPU."""
    from src.training.trainer import train_and_save

    config = get_local_config()
    config = TrainingConfig(
        **{**config.__dict__, "output_dir": str(tmp_path / "model")}
    )

    train_texts = [
        '{"messages": [{"role": "system", "content": "You are a code reviewer."}, '
        '{"role": "user", "content": "Review: def f(): return 1"}, '
        '{"role": "assistant", "content": "Simple function, consider adding a docstring."}]}'
    ] * 10

    result = train_and_save(config, train_texts)

    assert "train_loss" in result
    assert isinstance(result["train_loss"], float)
    assert result["total_steps"] > 0
    assert os.path.exists(result["output_dir"])
