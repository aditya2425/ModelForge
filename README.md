# ModelForge — Fine-Tuning & Evaluation Pipeline

**Project 4** of the GenAI Developer Roadmap 2026.

Build a code review assistant by fine-tuning an open-source LLM (Mistral 7B via QLoRA), then evaluate it against base model, GPT-4, and Claude using automated metrics + LLM-as-judge, displayed in a Streamlit dashboard.

## Architecture

```
ModelForge/
├── week-1/   Data Preparation        (73 tests)
├── week-2/   Fine-Tuning Pipeline     (111 tests)
├── week-3/   Evaluation Pipeline      (166 passed, 4 skipped)
└── week-4/   Dashboard & Cost Analysis (227 passed, 4 skipped)
```

**Total: 577 tests across 4 weeks.**

## Week 1 — Data Preparation

Generates 500+ code review examples across 8 categories and 5 languages.

| Component | Description |
|-----------|-------------|
| `src/data/schemas.py` | Pydantic v2 models: `CodeReviewExample`, `ChatMessage`, `ChatExample` |
| `src/data/generators/` | Template-based + LLM-generated synthetic examples |
| `src/data/processors/` | Cleaner, deduplicator (SHA256 + fuzzy), validator |
| `src/data/splitter.py` | Stratified train/val/test split (80/10/10) |
| `src/data/stats.py` | Dataset statistics and distribution analysis |

**Categories:** bug, security, performance, style, best_practice, error_handling, naming, documentation
**Languages:** Python, JavaScript, TypeScript, Java, Go

```bash
cd week-1
python main.py generate   # Generate from curated snippets
python main.py clean       # Clean, deduplicate, validate
python main.py split       # Stratified train/val/test split
python main.py stats       # Dataset statistics
```

## Week 2 — Fine-Tuning Pipeline

QLoRA fine-tuning with dual-mode support: local CPU validation and Colab GPU training.

| Component | Description |
|-----------|-------------|
| `src/data/dataset.py` | JSONL to HuggingFace Dataset, chat template formatting |
| `src/training/qlora_config.py` | QLoRA + BitsAndBytes config (local/colab presets) |
| `src/training/trainer.py` | SFTTrainer wrapper (same code path for both modes) |
| `src/training/callbacks.py` | MetricsLogger (JSONL) + ProgressPrinter |
| `src/training/hyperparams.py` | Hyperparameter presets (conservative/default/aggressive) |
| `src/inference/generate.py` | Load fine-tuned model + generate responses |

**Local mode:** distilgpt2 (82M), no quantization, LoRA rank 8, 5 steps — validates full pipeline on CPU
**Colab mode:** Mistral 7B Instruct v0.3, 4-bit QLoRA, rank 16, alpha 32, 3 epochs

```bash
cd week-2
python main.py train-local   # Train distilgpt2 on CPU (~30s)
```

## Week 3 — Evaluation Pipeline

Multi-model evaluation with surface, semantic, and LLM-as-judge metrics.

| Component | Description |
|-----------|-------------|
| `src/evaluation/metrics/surface.py` | BLEU (nltk) + ROUGE (rouge-score) |
| `src/evaluation/metrics/semantic.py` | BERTScore (roberta-base) |
| `src/evaluation/metrics/llm_judge.py` | GPT-4/Claude as judge (1-10 scale, JSON output) |
| `src/evaluation/metrics/domain_specific.py` | Code reference accuracy, severity alignment, issue detection |
| `src/evaluation/models/` | Abstract model interface + OpenAI, Anthropic, HuggingFace implementations |
| `src/evaluation/runner.py` | Orchestrates eval across all models with caching |
| `src/evaluation/report.py` | Markdown comparison report generator |

**4 Models Evaluated:**
1. Base Mistral 7B Instruct (pre-generated outputs)
2. Fine-tuned Mistral (pre-generated outputs)
3. GPT-4 via OpenAI API
4. Claude via Anthropic API

```bash
cd week-3
python main.py evaluate   # Run evaluation with mock models
python main.py report     # Generate comparison report
```

## Week 4 — Dashboard & Cost Analysis

Streamlit dashboard with 5 tabs + cost analysis engine.

| Component | Description |
|-----------|-------------|
| `src/frontend/app.py` | Streamlit app (Overview, Comparison, Example Browser, Cost, Methodology) |
| `src/analysis/cost_calculator.py` | Training cost, inference cost, TCO, break-even analysis |
| `src/analysis/recommendations.py` | Fine-tune vs RAG vs Prompt Engineering recommendation engine |

**Dashboard Tabs:**
1. **Overview** — Metric cards, summary table
2. **Detailed Comparison** — Select 2 models, side-by-side metrics
3. **Example Browser** — Browse test examples + all model responses
4. **Cost Analysis** — GPU training cost, per-query inference cost, break-even
5. **Methodology** — When to fine-tune vs RAG vs prompt + interactive recommendation tool

```bash
cd week-4
python main.py dashboard   # Launch Streamlit dashboard
python main.py cost        # Print cost analysis summary
```

## Key Design Decisions

- **Same trainer code path** for local and Colab — different `TrainingConfig`, same `trainer.py`
- **Pre-generated outputs** for models that can't run locally (Mistral 7B, GPT-4, Claude)
- **Weighted scoring** for fine-tune vs RAG vs prompt recommendation (domain specificity, data availability, knowledge freshness, task complexity, budget)
- **Progressive weekly structure** — each week copies previous and extends

## Cost Analysis Highlights

| Model | Cost/Query | Break-Even vs GPT-4o |
|-------|------------|---------------------|
| GPT-4o | $0.00700 | — |
| GPT-4o-mini | $0.00026 | — |
| Claude Sonnet | $0.00600 | — |
| Mistral 7B (self-hosted) | $0.00000 | ~100 queries (T4 2h) |

## Testing

```bash
# Run any week's tests
cd week-N
python -m pytest tests/ -v

# Run slow tests (downloads models)
python -m pytest tests/ -v --run-slow
```

## Requirements

- Python 3.12+
- See each week's `requirements.txt` for dependencies
- GPU required only for Colab fine-tuning (T4/A100)
- API keys for GPT-4 and Claude evaluation (optional — mock models available)
