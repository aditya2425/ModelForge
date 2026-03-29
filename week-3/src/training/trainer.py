"""SFTTrainer wrapper for both local and Colab training."""

from __future__ import annotations

import os
from dataclasses import asdict

from src.training.qlora_config import TrainingConfig, build_lora_config


def build_trainer(
    config: TrainingConfig,
    train_texts: list[str],
    val_texts: list[str] | None = None,
):
    """Build an SFTTrainer from a TrainingConfig and text data.

    Works for both local (CPU, distilgpt2) and Colab (GPU, Mistral).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import get_peft_model
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model (with or without quantization)
    model_kwargs = {}
    if config.use_4bit:
        from src.training.qlora_config import build_bnb_config
        model_kwargs["quantization_config"] = build_bnb_config(config)
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(config.model_name, **model_kwargs)

    # Apply LoRA
    lora_config = build_lora_config(config)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Prepare datasets
    train_dataset = Dataset.from_dict({"text": train_texts})
    eval_dataset = Dataset.from_dict({"text": val_texts}) if val_texts else None

    # Training arguments
    os.makedirs(config.output_dir, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        eval_steps=config.eval_steps if eval_dataset else None,
        eval_strategy="steps" if eval_dataset else "no",
        max_steps=config.max_steps,
        max_length=config.max_seq_length,
        save_total_limit=2,
        report_to="none",
        fp16=False,
        bf16=False,
        use_cpu=not config.use_4bit,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
    )

    return trainer, tokenizer


def train_and_save(
    config: TrainingConfig,
    train_texts: list[str],
    val_texts: list[str] | None = None,
) -> dict:
    """Train the model and save the adapter.

    Returns a dict with training metrics.
    """
    trainer, tokenizer = build_trainer(config, train_texts, val_texts)

    result = trainer.train()

    # Save adapter weights
    trainer.model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)

    return {
        "train_loss": result.training_loss,
        "total_steps": result.global_step,
        "output_dir": config.output_dir,
    }
