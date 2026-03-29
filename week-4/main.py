"""ModelForge Week 4 — Dashboard & Cost Analysis.

Usage:
    python main.py generate              # Generate examples from curated snippets
    python main.py clean                 # Clean and validate dataset
    python main.py split                 # Split into train/val/test
    python main.py stats                 # Show dataset statistics
    python main.py train-local           # Train distilgpt2 locally (CPU)
    python main.py evaluate              # Run evaluation with mock models
    python main.py report                # Generate comparison report
    python main.py dashboard             # Launch Streamlit dashboard
    python main.py cost                  # Print cost analysis summary
"""

import argparse
import json
import os
import sys

from src.config.settings import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR, MODELS_DIR, RESULTS_DIR,
)
from src.data.schemas import CodeReviewExample


def _ensure_dirs():
    for d in [DATA_RAW_DIR, DATA_PROCESSED_DIR, DATA_SPLITS_DIR, MODELS_DIR, RESULTS_DIR]:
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
    _save_jsonl(examples, os.path.join(DATA_RAW_DIR, "snippets.jsonl"))
    print(f"Generated {len(examples)} examples")


def cmd_clean():
    from src.data.processors.cleaner import clean_batch
    from src.data.processors.deduplicator import deduplicate
    from src.data.processors.validator import validate_batch
    _ensure_dirs()
    examples = _load_jsonl(os.path.join(DATA_RAW_DIR, "snippets.jsonl"))
    if not examples:
        print("No raw data. Run 'generate' first.")
        return
    cleaned = clean_batch(examples)
    deduped = deduplicate(cleaned)
    valid, rejected = validate_batch(deduped)
    _save_jsonl(valid, os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl"))
    print(f"Processed: {len(valid)} valid, {len(rejected)} rejected")


def cmd_split():
    from src.data.splitter import split_dataset, verify_no_overlap
    _ensure_dirs()
    examples = _load_jsonl(os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl"))
    if not examples:
        print("No processed data. Run 'clean' first.")
        return
    splits = split_dataset(examples)
    assert verify_no_overlap(splits)
    for name, split_examples in splits.items():
        path = os.path.join(DATA_SPLITS_DIR, f"{name}.jsonl")
        _save_jsonl(split_examples, path)
        print(f"  {name}: {len(split_examples)} examples")


def cmd_stats():
    from src.data.stats import compute_stats, format_stats
    examples = _load_jsonl(os.path.join(DATA_PROCESSED_DIR, "dataset.jsonl"))
    if not examples:
        print("No processed data.")
        return
    print(format_stats(compute_stats(examples)))


def cmd_train_local():
    from src.training.qlora_config import get_local_config
    from src.training.trainer import train_and_save
    from src.data.dataset import load_jsonl, examples_to_chat_format
    _ensure_dirs()
    train_path = os.path.join(DATA_SPLITS_DIR, "train.jsonl")
    if not os.path.exists(train_path):
        print("No training data. Run 'generate', 'clean', 'split' first.")
        return
    examples = load_jsonl(train_path)[:20]
    texts = [json.dumps(c) for c in examples_to_chat_format(examples)]
    config = get_local_config()
    print(f"Training {config.model_name} ({config.max_steps} steps)...")
    result = train_and_save(config, texts)
    print(f"Done! Loss: {result['train_loss']:.4f}")


def cmd_evaluate():
    """Run evaluation with mock models (no API calls)."""
    from src.evaluation.runner import EvaluationRunner
    from src.evaluation.models.hf_model import MockEvalModel

    _ensure_dirs()
    test_path = os.path.join(DATA_SPLITS_DIR, "test.jsonl")
    test_examples = _load_jsonl(test_path)
    if not test_examples:
        print("No test data. Run 'generate', 'clean', 'split' first.")
        return

    # Use first 5 examples for quick evaluation
    test_examples = test_examples[:5]

    runner = EvaluationRunner(results_dir=RESULTS_DIR)
    runner.register_model("mock_base", MockEvalModel("mock_base", "This code has issues."))
    runner.register_model("mock_finetuned", MockEvalModel("mock_finetuned",
        "This code has a potential bug: division by zero when the list is empty."))

    print(f"Running inference on {len(test_examples)} examples...")
    outputs = runner.run_inference(test_examples, force=True)

    print("Computing surface metrics...")
    scores = runner.run_surface_metrics(outputs)

    # Save scores
    scores_dir = os.path.join(RESULTS_DIR, "scores")
    os.makedirs(scores_dir, exist_ok=True)
    for model_name, model_scores in scores.items():
        path = os.path.join(scores_dir, f"{model_name}_scores.json")
        with open(path, "w") as f:
            json.dump(model_scores, f, indent=2)

    print("\n" + runner.generate_report(scores))


def cmd_report():
    """Generate report from saved scores."""
    from src.evaluation.report import generate_full_report
    scores_dir = os.path.join(RESULTS_DIR, "scores")
    report = generate_full_report(scores_dir)
    print(report)


def cmd_dashboard():
    """Launch the Streamlit dashboard."""
    import subprocess
    app_path = os.path.join(os.path.dirname(__file__), "src", "frontend", "app.py")
    print("Launching ModelForge dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True)


def cmd_cost():
    """Print cost analysis summary."""
    from src.analysis.cost_calculator import (
        compute_training_cost, compute_inference_cost, compute_breakeven,
    )

    print("=" * 60)
    print("ModelForge — Cost Analysis")
    print("=" * 60)

    print("\n── Training Cost ─────────────────────────────────────────")
    for gpu in ["T4", "A100-40GB", "V100", "L4"]:
        tc = compute_training_cost(gpu, 2.0)
        print(f"  {gpu:12s}  2h = ${tc.total_cost:.2f}")

    print("\n── Inference Cost per Query ──────────────────────────────")
    for model in ["gpt-4o", "gpt-4o-mini", "claude-sonnet", "mistral-7b-finetuned"]:
        ic = compute_inference_cost(model)
        print(f"  {model:25s}  ${ic.cost_per_query:.5f}/query")

    print("\n── Break-Even Analysis (fine-tuned vs API) ──────────────")
    tc = compute_training_cost("T4", 2.0)
    for api_model in ["gpt-4o", "gpt-4o-mini", "claude-sonnet"]:
        be = compute_breakeven("mistral-7b-finetuned", api_model, tc.total_cost)
        if be:
            print(f"  vs {api_model:20s}  {be:,} queries")
        else:
            print(f"  vs {api_model:20s}  N/A (no savings)")
    print()


def main():
    parser = argparse.ArgumentParser(description="ModelForge — Dashboard & Cost Analysis")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("generate", help="Generate examples")
    subparsers.add_parser("clean", help="Clean dataset")
    subparsers.add_parser("split", help="Split dataset")
    subparsers.add_parser("stats", help="Show statistics")
    subparsers.add_parser("train-local", help="Train locally")
    subparsers.add_parser("evaluate", help="Run evaluation")
    subparsers.add_parser("report", help="Generate report")
    subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")
    subparsers.add_parser("cost", help="Print cost analysis")

    args = parser.parse_args()
    commands = {
        "generate": cmd_generate, "clean": cmd_clean, "split": cmd_split,
        "stats": cmd_stats, "train-local": cmd_train_local,
        "evaluate": cmd_evaluate, "report": cmd_report,
        "dashboard": cmd_dashboard, "cost": cmd_cost,
    }
    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
