"""ModelForge Week 2 — Fine-Tuning Pipeline.

Usage:
    python main.py generate              # Generate examples from curated snippets
    python main.py clean                 # Clean and validate dataset
    python main.py split                 # Split into train/val/test
    python main.py stats                 # Show dataset statistics
    python main.py train-local           # Train distilgpt2 locally (CPU, ~60s)
    python main.py validate-model        # Validate a trained model
"""

import argparse
import json
import os
import sys

from src.config.settings import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR, MODELS_DIR,
)
from src.data.schemas import CodeReviewExample


def _ensure_dirs():
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)


def _load_jsonl(filepath: str) -> list[CodeReviewExample]:
    examples = []
    if not os.path.exists(filepath):
        return examples
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(CodeReviewExample(**json.loads(line)))
    return examples


def _save_jsonl(examples: list[CodeReviewExample], filepath: str) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(ex.model_dump_json() + "\n")


def cmd_generate():
    from src.data.generators.synthetic import generate_all_from_snippets
    _ensure_dirs()
    examples = generate_all_from_snippets()
    output_path = os.path.join(DATA_RAW_DIR, "snippets.jsonl")
    _save_jsonl(examples, output_path)
    print(f"Generated {len(examples)} examples → {output_path}")


def cmd_clean():
    from src.data.processors.cleaner import clean_batch
    from src.data.processors.deduplicator import deduplicate
    from src.data.processors.validator import validate_batch
    _ensure_dirs()
    raw_path = os.path.join(DATA_RAW_DIR, "snippets.jsonl")
    examples = _load_jsonl(raw_path)
    if not examples:
        print("No raw data. Run 'generate' first.")
        return
    cleaned = clean_batch(examples)
    deduped = deduplicate(cleaned)
    valid, rejected = validate_batch(deduped)
    output_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    _save_jsonl(valid, output_path)
    print(f"Processed: {len(valid)} valid, {len(rejected)} rejected → {output_path}")


def cmd_split():
    from src.data.splitter import split_dataset, verify_no_overlap
    _ensure_dirs()
    input_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    examples = _load_jsonl(input_path)
    if not examples:
        print("No processed data. Run 'clean' first.")
        return
    splits = split_dataset(examples)
    assert verify_no_overlap(splits)
    for name, split_examples in splits.items():
        path = os.path.join(DATA_SPLITS_DIR, f"{name}.jsonl")
        _save_jsonl(split_examples, path)
        print(f"  {name}: {len(split_examples)} examples → {path}")


def cmd_stats():
    from src.data.stats import compute_stats, format_stats
    examples = _load_jsonl(os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl"))
    if not examples:
        print("No processed data. Run 'clean' first.")
        return
    print(format_stats(compute_stats(examples)))


def cmd_train_local():
    """Train distilgpt2 on CPU with a few examples for pipeline validation."""
    from src.training.qlora_config import get_local_config
    from src.training.trainer import train_and_save
    from src.data.dataset import load_jsonl, examples_to_chat_format

    _ensure_dirs()

    # Load a few training examples
    train_path = os.path.join(DATA_SPLITS_DIR, "train.jsonl")
    if not os.path.exists(train_path):
        print("No training data. Run 'generate', 'clean', 'split' first.")
        return

    examples = load_jsonl(train_path)[:20]  # Only 20 for local test
    chat_data = examples_to_chat_format(examples)
    texts = [json.dumps(c) for c in chat_data]

    config = get_local_config()
    print(f"Training {config.model_name} locally ({config.max_steps} steps)...")

    result = train_and_save(config, texts)
    print(f"Done! Loss: {result['train_loss']:.4f}, Output: {result['output_dir']}")


def cmd_validate_model():
    """Test generating a review from a trained model."""
    from src.inference.generate import load_model, generate_review

    model_dir = os.path.join(MODELS_DIR, "local-test")
    if not os.path.exists(model_dir):
        print(f"No model found at {model_dir}. Run 'train-local' first.")
        return

    print(f"Loading model from {model_dir}...")
    model, tokenizer = load_model(model_dir)

    code = "def get_avg(nums):\n    return sum(nums) / len(nums)"
    print(f"\nCode:\n{code}\n")

    review = generate_review(model, tokenizer, code)
    print(f"Generated Review:\n{review}")


def main():
    parser = argparse.ArgumentParser(description="ModelForge — Fine-Tuning Pipeline")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("generate", help="Generate examples from snippets")
    subparsers.add_parser("clean", help="Clean and validate dataset")
    subparsers.add_parser("split", help="Split into train/val/test")
    subparsers.add_parser("stats", help="Show dataset statistics")
    subparsers.add_parser("train-local", help="Train distilgpt2 locally (CPU)")
    subparsers.add_parser("validate-model", help="Test a trained model")

    args = parser.parse_args()

    commands = {
        "generate": cmd_generate,
        "clean": cmd_clean,
        "split": cmd_split,
        "stats": cmd_stats,
        "train-local": cmd_train_local,
        "validate-model": cmd_validate_model,
    }

    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
