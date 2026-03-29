"""ModelForge — Streamlit Dashboard for Model Comparison."""

import json
import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.config.settings import RESULTS_DIR, DATA_SPLITS_DIR


def main():
    st.set_page_config(
        page_title="ModelForge — Code Review Model Evaluation",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("ModelForge — Code Review Model Evaluation")
    st.markdown("*Fine-tuning & evaluation pipeline for code review assistants*")

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        results_dir = st.text_input("Results Directory", RESULTS_DIR)
        st.divider()
        st.markdown("**ModelForge** v1.0")
        st.markdown("Project 4 — GenAI Developer Roadmap")

    # Load data
    scores = _load_scores(os.path.join(results_dir, "scores"))
    outputs = _load_outputs(os.path.join(results_dir, "outputs"))

    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Overview", "Detailed Comparison", "Example Browser",
        "Cost Analysis", "Methodology",
    ])

    with tab1:
        _render_overview(scores)

    with tab2:
        _render_comparison(scores)

    with tab3:
        _render_example_browser(outputs, scores)

    with tab4:
        _render_cost_analysis()

    with tab5:
        _render_methodology()


def _load_scores(scores_dir: str) -> dict[str, list[dict]]:
    model_scores = {}
    if not os.path.exists(scores_dir):
        return model_scores
    for f in os.listdir(scores_dir):
        if f.endswith("_scores.json"):
            model = f.replace("_scores.json", "")
            with open(os.path.join(scores_dir, f)) as fh:
                model_scores[model] = json.load(fh)
    return model_scores


def _load_outputs(outputs_dir: str) -> dict[str, list[dict]]:
    model_outputs = {}
    if not os.path.exists(outputs_dir):
        return model_outputs
    for f in os.listdir(outputs_dir):
        if f.endswith(".jsonl"):
            model = f.replace(".jsonl", "")
            entries = []
            with open(os.path.join(outputs_dir, f)) as fh:
                for line in fh:
                    if line.strip():
                        entries.append(json.loads(line))
            model_outputs[model] = entries
    return model_outputs


def _render_overview(scores: dict):
    st.header("Overview")

    if not scores:
        st.warning("No evaluation scores found. Run `python main.py evaluate` first.")
        return

    # Metric cards
    cols = st.columns(len(scores))
    for i, (model, model_scores) in enumerate(scores.items()):
        with cols[i]:
            n = len(model_scores)
            avg_bleu = sum(s.get("bleu", 0) for s in model_scores) / n if n else 0
            avg_r1 = sum(s.get("rouge_1", 0) for s in model_scores) / n if n else 0
            avg_rl = sum(s.get("rouge_l", 0) for s in model_scores) / n if n else 0

            st.metric(model, f"BLEU: {avg_bleu:.3f}")
            st.metric("ROUGE-1", f"{avg_r1:.3f}")
            st.metric("ROUGE-L", f"{avg_rl:.3f}")
            st.metric("Examples", n)

    # Summary table
    st.subheader("Summary Table")
    rows = []
    for model, model_scores in scores.items():
        n = len(model_scores)
        if n == 0:
            continue
        rows.append({
            "Model": model,
            "BLEU": f"{sum(s.get('bleu', 0) for s in model_scores) / n:.3f}",
            "ROUGE-1": f"{sum(s.get('rouge_1', 0) for s in model_scores) / n:.3f}",
            "ROUGE-2": f"{sum(s.get('rouge_2', 0) for s in model_scores) / n:.3f}",
            "ROUGE-L": f"{sum(s.get('rouge_l', 0) for s in model_scores) / n:.3f}",
            "N": n,
        })
    if rows:
        st.table(rows)


def _render_comparison(scores: dict):
    st.header("Detailed Comparison")

    if len(scores) < 2:
        st.info("Need at least 2 models for comparison.")
        return

    model_names = list(scores.keys())
    col1, col2 = st.columns(2)
    with col1:
        model_a = st.selectbox("Model A", model_names, index=0)
    with col2:
        model_b = st.selectbox("Model B", model_names, index=min(1, len(model_names) - 1))

    if model_a == model_b:
        st.warning("Select two different models.")
        return

    metrics = ["bleu", "rouge_1", "rouge_2", "rouge_l"]
    comparison = []
    for metric in metrics:
        avg_a = sum(s.get(metric, 0) for s in scores[model_a]) / len(scores[model_a]) if scores[model_a] else 0
        avg_b = sum(s.get(metric, 0) for s in scores[model_b]) / len(scores[model_b]) if scores[model_b] else 0
        winner = model_a if avg_a > avg_b else model_b
        comparison.append({
            "Metric": metric.upper(),
            model_a: f"{avg_a:.3f}",
            model_b: f"{avg_b:.3f}",
            "Winner": winner,
        })
    st.table(comparison)


def _render_example_browser(outputs: dict, scores: dict):
    st.header("Example Browser")

    if not outputs:
        st.info("No model outputs found.")
        return

    first_model = list(outputs.keys())[0]
    examples = outputs[first_model]

    if not examples:
        st.info("No examples found.")
        return

    idx = st.slider("Example", 0, len(examples) - 1, 0)
    example = examples[idx]

    st.subheader("Input")
    st.code(example.get("input", ""), language="python")

    st.subheader("Reference")
    st.markdown(example.get("reference", ""))

    st.subheader("Model Outputs")
    for model_name, model_outputs in outputs.items():
        if idx < len(model_outputs):
            with st.expander(f"{model_name}"):
                st.markdown(model_outputs[idx].get("output", ""))


def _render_cost_analysis():
    st.header("Cost Analysis")

    from src.analysis.cost_calculator import (
        compute_training_cost, compute_inference_cost, compute_breakeven,
    )

    st.subheader("Training Cost")
    gpu = st.selectbox("GPU Type", ["T4", "A100-40GB", "V100", "L4"])
    hours = st.slider("GPU Hours", 0.5, 10.0, 2.0, 0.5)
    tc = compute_training_cost(gpu, hours)
    st.metric("Total Training Cost", f"${tc.total_cost:.2f}")

    st.subheader("Inference Cost per Query")
    models = ["gpt-4o", "gpt-4o-mini", "claude-sonnet", "mistral-7b-finetuned"]
    for model in models:
        ic = compute_inference_cost(model)
        st.write(f"**{model}**: ${ic.cost_per_query:.5f}/query")

    st.subheader("Break-Even Analysis")
    breakeven = compute_breakeven("mistral-7b-finetuned", "gpt-4o", tc.total_cost)
    if breakeven:
        st.metric("Break-even vs GPT-4o", f"{breakeven:,} queries")
    else:
        st.info("Fine-tuned model doesn't save over API model.")


def _render_methodology():
    st.header("Methodology")

    st.markdown("""
### When to Fine-Tune vs RAG vs Prompt Engineering

| Approach | Best When | Trade-offs |
|----------|-----------|------------|
| **Fine-Tuning** | Domain-specific task, consistent style needed, 500+ examples | Upfront cost, model management |
| **RAG** | Knowledge changes often, need source attribution | Retrieval latency, context limits |
| **Prompt Engineering** | General task, few examples, frontier model works well | Token costs at scale, less control |

### Evaluation Methodology

1. **Surface Metrics**: BLEU (n-gram precision), ROUGE (recall-oriented)
2. **Semantic Metrics**: BERTScore (contextual embedding similarity)
3. **LLM-as-Judge**: GPT-4 scores on 1-10 scale for issue detection, explanation quality, actionability
4. **Domain-Specific**: Code reference accuracy, severity alignment, issue detection rate

### Dataset

- 500+ code review examples across 8 categories and 5 languages
- Split: 80% train / 10% validation / 10% test
- Categories: bug, security, performance, style, best_practice, error_handling, naming, documentation

### Training

- Model: Mistral 7B Instruct v0.3
- Method: QLoRA (4-bit quantization, LoRA rank 16, alpha 32)
- Hardware: Google Colab T4/A100
- Epochs: 3, Learning Rate: 2e-4
    """)

    from src.analysis.recommendations import compare_approaches

    st.subheader("Recommendation Tool")
    c1, c2 = st.columns(2)
    with c1:
        domain = st.slider("Domain Specificity", 0.0, 1.0, 0.7)
        data = st.slider("Data Availability", 0.0, 1.0, 0.6)
        freshness = st.slider("Knowledge Freshness", 0.0, 1.0, 0.3)
    with c2:
        complexity = st.slider("Task Complexity", 0.0, 1.0, 0.5)
        budget = st.slider("Budget Constraint", 0.0, 1.0, 0.4)

    results = compare_approaches(domain, data, freshness, complexity, budget)
    for r in results:
        st.write(f"**{r['approach'].replace('_', ' ').title()}** (score: {r['score']:.2f})")
        st.caption(r["description"])


if __name__ == "__main__":
    main()
