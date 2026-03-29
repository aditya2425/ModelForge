"""Load a fine-tuned model and generate code reviews."""

from __future__ import annotations

import os


def load_model(model_dir: str, base_model: str | None = None):
    """Load a fine-tuned PEFT model and tokenizer.

    If base_model is not provided, reads from adapter config.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, PeftConfig

    # Read adapter config to get base model
    if base_model is None:
        peft_config = PeftConfig.from_pretrained(model_dir)
        base_model = peft_config.base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(base_model)
    model = PeftModel.from_pretrained(base, model_dir)
    model.eval()

    return model, tokenizer


def generate_review(
    model,
    tokenizer,
    code: str,
    instruction: str = "Review this code for potential issues.",
    max_new_tokens: int = 512,
    temperature: float = 0.3,
) -> str:
    """Generate a code review for the given code snippet."""
    import torch

    prompt = f"<|system|>\nYou are an expert code reviewer.\n<|user|>\n{instruction}\n\n```\n{code}\n```\n<|assistant|>\n"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the generated part (after the prompt)
    if "<|assistant|>" in full_text:
        return full_text.split("<|assistant|>")[-1].strip()
    return full_text[len(prompt):].strip()
