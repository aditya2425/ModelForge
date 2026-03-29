"""Hyperparameter presets and experiment configurations."""

from __future__ import annotations

from src.training.qlora_config import TrainingConfig, get_local_config, get_colab_config


PRESETS: dict[str, dict] = {
    "conservative": {
        "learning_rate": 1e-4,
        "lora_rank": 8,
        "lora_alpha": 16,
        "num_epochs": 2,
        "lora_dropout": 0.1,
    },
    "default": {
        "learning_rate": 2e-4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "num_epochs": 3,
        "lora_dropout": 0.05,
    },
    "aggressive": {
        "learning_rate": 5e-4,
        "lora_rank": 32,
        "lora_alpha": 64,
        "num_epochs": 5,
        "lora_dropout": 0.0,
    },
}


def get_preset(name: str) -> dict:
    """Get a hyperparameter preset by name."""
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    return PRESETS[name]


def apply_preset(config: TrainingConfig, preset_name: str) -> TrainingConfig:
    """Apply a hyperparameter preset to a config, returning a new config."""
    preset = get_preset(preset_name)
    import dataclasses
    updates = {k: v for k, v in preset.items() if hasattr(config, k)}
    return dataclasses.replace(config, **updates)


def list_presets() -> list[str]:
    """List available preset names."""
    return list(PRESETS.keys())
