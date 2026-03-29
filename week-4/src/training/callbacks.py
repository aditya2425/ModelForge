"""Custom training callbacks for logging and checkpointing."""

from __future__ import annotations

import json
import os
from datetime import datetime

from transformers import TrainerCallback


class MetricsLogger(TrainerCallback):
    """Log training metrics to a JSONL file."""

    def __init__(self, log_dir: str = "./logs") -> None:
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, "training_metrics.jsonl")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "step": state.global_step,
                "epoch": state.epoch,
                **{k: v for k, v in logs.items() if isinstance(v, (int, float))},
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")


class ProgressPrinter(TrainerCallback):
    """Print training progress to stdout."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            step = state.global_step
            loss = logs.get("loss", "?")
            lr = logs.get("learning_rate", "?")
            print(f"  Step {step}: loss={loss:.4f}, lr={lr:.2e}")

    def on_train_end(self, args, state, control, **kwargs):
        print(f"  Training complete: {state.global_step} steps")
