"""Tests for QLoRA configuration."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.training.qlora_config import (
    TrainingConfig,
    get_local_config,
    get_colab_config,
)
from src.training.hyperparams import (
    get_preset,
    apply_preset,
    list_presets,
    PRESETS,
)


class TestTrainingConfig:
    def test_default_values(self):
        config = TrainingConfig()
        assert config.model_name == "distilgpt2"
        assert config.use_4bit is False
        assert config.lora_rank == 16
        assert config.learning_rate == 2e-4

    def test_custom_config(self):
        config = TrainingConfig(
            model_name="gpt2",
            lora_rank=8,
            learning_rate=1e-4,
        )
        assert config.model_name == "gpt2"
        assert config.lora_rank == 8


class TestLocalConfig:
    def test_local_uses_distilgpt2(self):
        config = get_local_config()
        assert config.model_name == "distilgpt2"

    def test_local_no_quantization(self):
        config = get_local_config()
        assert config.use_4bit is False

    def test_local_small_batch(self):
        config = get_local_config()
        assert config.batch_size <= 4

    def test_local_short_sequence(self):
        config = get_local_config()
        assert config.max_seq_length <= 256

    def test_local_few_steps(self):
        config = get_local_config()
        assert config.max_steps <= 10

    def test_local_target_modules(self):
        config = get_local_config()
        assert "c_attn" in config.target_modules


class TestColabConfig:
    def test_colab_uses_mistral(self):
        config = get_colab_config()
        assert "mistral" in config.model_name.lower()

    def test_colab_4bit_enabled(self):
        config = get_colab_config()
        assert config.use_4bit is True

    def test_colab_target_modules(self):
        config = get_colab_config()
        assert "q_proj" in config.target_modules
        assert "v_proj" in config.target_modules

    def test_colab_larger_rank(self):
        config = get_colab_config()
        assert config.lora_rank >= 16

    def test_colab_full_epochs(self):
        config = get_colab_config()
        assert config.num_epochs >= 3

    def test_colab_longer_sequence(self):
        config = get_colab_config()
        assert config.max_seq_length >= 512


class TestHyperparamPresets:
    def test_list_presets(self):
        names = list_presets()
        assert "conservative" in names
        assert "default" in names
        assert "aggressive" in names

    def test_get_preset(self):
        preset = get_preset("default")
        assert "learning_rate" in preset
        assert "lora_rank" in preset

    def test_get_unknown_preset(self):
        try:
            get_preset("nonexistent")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_apply_preset(self):
        config = TrainingConfig()
        new_config = apply_preset(config, "aggressive")
        assert new_config.lora_rank == 32
        assert new_config.learning_rate == 5e-4
        assert new_config.num_epochs == 5

    def test_apply_preset_preserves_other_fields(self):
        config = TrainingConfig(model_name="my-model", output_dir="/tmp/test")
        new_config = apply_preset(config, "conservative")
        assert new_config.model_name == "my-model"
        assert new_config.output_dir == "/tmp/test"
        assert new_config.lora_rank == 8  # From preset

    def test_conservative_vs_aggressive(self):
        conservative = get_preset("conservative")
        aggressive = get_preset("aggressive")
        assert conservative["learning_rate"] < aggressive["learning_rate"]
        assert conservative["lora_rank"] < aggressive["lora_rank"]
