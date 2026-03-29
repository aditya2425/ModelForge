"""QLoRA and training configuration builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class TrainingConfig:
    """All hyperparameters for a fine-tuning run."""

    # Model
    model_name: str = "distilgpt2"
    use_4bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["c_attn"])

    # Training
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 1024
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    max_steps: int = -1  # -1 = use num_epochs

    # Output
    output_dir: str = "./models/output"
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 50


def get_local_config() -> TrainingConfig:
    """Config for local testing with distilgpt2 on CPU."""
    return TrainingConfig(
        model_name="distilgpt2",
        use_4bit=False,
        target_modules=["c_attn"],
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        learning_rate=5e-4,
        num_epochs=1,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_seq_length=128,
        warmup_ratio=0.0,
        max_steps=5,
        output_dir="./models/local-test",
        logging_steps=1,
        save_steps=5,
        eval_steps=5,
    )


def get_colab_config() -> TrainingConfig:
    """Config for full fine-tuning on Colab with Mistral 7B."""
    return TrainingConfig(
        model_name="mistralai/Mistral-7B-Instruct-v0.3",
        use_4bit=True,
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_quant_type="nf4",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        learning_rate=2e-4,
        num_epochs=3,
        batch_size=4,
        gradient_accumulation_steps=4,
        max_seq_length=1024,
        warmup_ratio=0.03,
        weight_decay=0.01,
        max_steps=-1,
        output_dir="./models/mistral-code-review",
        logging_steps=10,
        save_steps=100,
        eval_steps=50,
    )


def build_lora_config(training_config: TrainingConfig):
    """Build a PEFT LoraConfig from our TrainingConfig."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=training_config.lora_rank,
        lora_alpha=training_config.lora_alpha,
        lora_dropout=training_config.lora_dropout,
        target_modules=training_config.target_modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )


def build_bnb_config(training_config: TrainingConfig):
    """Build a BitsAndBytesConfig for 4-bit quantization."""
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = getattr(torch, training_config.bnb_4bit_compute_dtype, torch.float16)

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=training_config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=True,
    )
