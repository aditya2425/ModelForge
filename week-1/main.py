"""ModelForge Week 1 — Data Preparation for Code Review Fine-Tuning.

Usage:
    python main.py generate              # Generate examples from curated snippets
    python main.py clean                 # Clean and validate dataset
    python main.py split                 # Split into train/val/test
    python main.py stats                 # Show dataset statistics
    python main.py validate              # Validate all examples
"""

import argparse
import json
import os
import sys

from src.config.settings import DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR
from src.data.schemas import CodeReviewExample


def _ensure_dirs():
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR]:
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
    """Generate code review examples from curated snippets."""
    from src.data.generators.synthetic import generate_all_from_snippets

    _ensure_dirs()
    examples = generate_all_from_snippets()

    output_path = os.path.join(DATA_RAW_DIR, "snippets.jsonl")
    _save_jsonl(examples, output_path)
    print(f"Generated {len(examples)} examples from curated snippets → {output_path}")


def cmd_clean():
    """Clean, deduplicate, and validate the dataset."""
    from src.data.processors.cleaner import clean_batch
    from src.data.processors.deduplicator import deduplicate
    from src.data.processors.validator import validate_batch

    _ensure_dirs()

    # Load all raw data
    raw_path = os.path.join(DATA_RAW_DIR, "snippets.jsonl")
    examples = _load_jsonl(raw_path)
    if not examples:
        print("No raw data found. Run 'generate' first.")
        return

    print(f"Loaded {len(examples)} raw examples")

    # Clean
    cleaned = clean_batch(examples)
    print(f"After cleaning: {len(cleaned)} examples")

    # Deduplicate
    deduped = deduplicate(cleaned)
    print(f"After deduplication: {len(deduped)} examples")

    # Validate
    valid, rejected = validate_batch(deduped)
    print(f"After validation: {len(valid)} valid, {len(rejected)} rejected")

    for ex_id, errors in rejected:
        print(f"  Rejected {ex_id}: {', '.join(errors)}")

    output_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    _save_jsonl(valid, output_path)
    print(f"Saved → {output_path}")


def cmd_split():
    """Split the processed dataset into train/val/test."""
    from src.data.splitter import split_dataset, verify_no_overlap

    _ensure_dirs()

    input_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    examples = _load_jsonl(input_path)
    if not examples:
        print("No processed data found. Run 'clean' first.")
        return

    splits = split_dataset(examples)
    assert verify_no_overlap(splits), "Split overlap detected!"

    for name, split_examples in splits.items():
        path = os.path.join(DATA_SPLITS_DIR, f"{name}.jsonl")
        _save_jsonl(split_examples, path)
        print(f"  {name}: {len(split_examples)} examples → {path}")

    print(f"\nTotal: {sum(len(s) for s in splits.values())} examples")


def cmd_stats():
    """Show dataset statistics."""
    from src.data.stats import compute_stats, format_stats

    processed_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    examples = _load_jsonl(processed_path)

    if not examples:
        print("No processed data found. Run 'clean' first.")
        return

    stats = compute_stats(examples)
    print(format_stats(stats))


def cmd_validate():
    """Validate all examples in the processed dataset."""
    from src.data.processors.validator import validate_batch

    processed_path = os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl")
    examples = _load_jsonl(processed_path)

    if not examples:
        print("No processed data found. Run 'clean' first.")
        return

    valid, rejected = validate_batch(examples)
    print(f"Valid: {len(valid)} / {len(examples)}")

    if rejected:
        print(f"\nRejected ({len(rejected)}):")
        for ex_id, errors in rejected:
            print(f"  {ex_id}: {', '.join(errors)}")
    else:
        print("All examples passed validation.")


def main():
    parser = argparse.ArgumentParser(
        description="ModelForge — Code Review Dataset Preparation"
    )
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("generate", help="Generate examples from curated snippets")
    subparsers.add_parser("clean", help="Clean, deduplicate, and validate dataset")
    subparsers.add_parser("split", help="Split into train/val/test")
    subparsers.add_parser("stats", help="Show dataset statistics")
    subparsers.add_parser("validate", help="Validate all examples")

    args = parser.parse_args()

    if args.command == "generate":
        cmd_generate()
    elif args.command == "clean":
        cmd_clean()
    elif args.command == "split":
        cmd_split()
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "validate":
        cmd_validate()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
