import os
from dotenv import load_dotenv

load_dotenv()

# ── LLM Provider Keys ──────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")

# ── Azure OpenAI ────────────────────────────────────────────
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini")

# ── Model Selection ─────────────────────────────────────────
DEFAULT_LLM_PROVIDER = os.getenv("DEFAULT_LLM_PROVIDER", "openai")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
ANTHROPIC_CHAT_MODEL = os.getenv("ANTHROPIC_CHAT_MODEL", "claude-sonnet-4-20250514")
MISTRAL_CHAT_MODEL = os.getenv("MISTRAL_CHAT_MODEL", "mistral-small-latest")

# ── Data Paths ──────────────────────────────────────────────
DATA_RAW_DIR = os.getenv("DATA_RAW_DIR", "./data/raw")
DATA_PROCESSED_DIR = os.getenv("DATA_PROCESSED_DIR", "./data/processed")
DATA_SPLITS_DIR = os.getenv("DATA_SPLITS_DIR", "./data/splits")

# ── Generation Settings ─────────────────────────────────────
SYNTHETIC_BATCH_SIZE = int(os.getenv("SYNTHETIC_BATCH_SIZE", "10"))
SYNTHETIC_TEMPERATURE = float(os.getenv("SYNTHETIC_TEMPERATURE", "0.7"))
TARGET_DATASET_SIZE = int(os.getenv("TARGET_DATASET_SIZE", "500"))

# ── Split Ratios ────────────────────────────────────────────
TRAIN_RATIO = float(os.getenv("TRAIN_RATIO", "0.8"))
VAL_RATIO = float(os.getenv("VAL_RATIO", "0.1"))
TEST_RATIO = float(os.getenv("TEST_RATIO", "0.1"))

# ── Training Settings ──────────────────────────────────────
TRAINING_MODE = os.getenv("TRAINING_MODE", "local")
LOCAL_MODEL_NAME = os.getenv("LOCAL_MODEL_NAME", "distilgpt2")
COLAB_MODEL_NAME = os.getenv("COLAB_MODEL_NAME", "mistralai/Mistral-7B-Instruct-v0.3")
MODELS_DIR = os.getenv("MODELS_DIR", "./models")
LOGS_DIR = os.getenv("LOGS_DIR", "./logs")

# ── Weights & Biases ───────────────────────────────────────
WANDB_API_KEY = os.getenv("WANDB_API_KEY", "")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "modelforge-code-review")
WANDB_ENABLED = os.getenv("WANDB_ENABLED", "false").lower() == "true"

# ── Evaluation Settings ────────────────────────────────────
RESULTS_DIR = os.getenv("RESULTS_DIR", "./results")
EVAL_API_DELAY_SECONDS = float(os.getenv("EVAL_API_DELAY_SECONDS", "1.0"))
BERTSCORE_MODEL = os.getenv("BERTSCORE_MODEL", "roberta-base")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "openai")

# ── Dashboard Settings ─────────────────────────────────────
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))
