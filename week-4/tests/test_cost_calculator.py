"""Tests for cost calculator module."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analysis.cost_calculator import (
    TrainingCost,
    InferenceCost,
    GPU_PRICING,
    MODEL_PRICING,
    compute_training_cost,
    compute_inference_cost,
    compute_tco,
    compute_breakeven,
)


class TestTrainingCost:
    def test_t4_default(self):
        tc = compute_training_cost("T4", 2.0)
        assert tc.gpu_type == "T4"
        assert tc.gpu_hours == 2.0
        assert tc.cost_per_hour == 0.35
        assert tc.total_cost == 0.70

    def test_a100(self):
        tc = compute_training_cost("A100-40GB", 1.0)
        assert tc.total_cost == 3.00

    def test_v100(self):
        tc = compute_training_cost("V100", 3.0)
        assert tc.total_cost == 7.50

    def test_l4(self):
        tc = compute_training_cost("L4", 0.5)
        assert tc.total_cost == 0.40

    def test_unknown_gpu_fallback(self):
        tc = compute_training_cost("unknown-gpu", 2.0)
        assert tc.cost_per_hour == 1.0
        assert tc.total_cost == 2.0

    def test_zero_hours(self):
        tc = compute_training_cost("T4", 0.0)
        assert tc.total_cost == 0.0

    def test_returns_dataclass(self):
        tc = compute_training_cost("T4", 1.0)
        assert isinstance(tc, TrainingCost)

    def test_all_gpus_in_pricing(self):
        for gpu in GPU_PRICING:
            tc = compute_training_cost(gpu, 1.0)
            assert tc.cost_per_hour == GPU_PRICING[gpu]


class TestInferenceCost:
    def test_gpt4o(self):
        ic = compute_inference_cost("gpt-4o")
        assert ic.model_name == "gpt-4o"
        assert ic.cost_per_query > 0

    def test_gpt4o_mini_cheaper(self):
        ic_4o = compute_inference_cost("gpt-4o")
        ic_mini = compute_inference_cost("gpt-4o-mini")
        assert ic_mini.cost_per_query < ic_4o.cost_per_query

    def test_finetuned_free(self):
        ic = compute_inference_cost("mistral-7b-finetuned")
        assert ic.cost_per_query == 0.0

    def test_custom_tokens(self):
        ic = compute_inference_cost("gpt-4o", avg_input_tokens=1000, avg_output_tokens=500)
        expected = (1000 / 1000) * 0.005 + (500 / 1000) * 0.015
        assert abs(ic.cost_per_query - expected) < 1e-10

    def test_unknown_model_fallback(self):
        ic = compute_inference_cost("unknown-model")
        assert ic.cost_per_query > 0

    def test_returns_dataclass(self):
        ic = compute_inference_cost("gpt-4o")
        assert isinstance(ic, InferenceCost)

    def test_default_token_counts(self):
        ic = compute_inference_cost("gpt-4o")
        assert ic.avg_input_tokens == 500
        assert ic.avg_output_tokens == 300

    def test_claude_sonnet(self):
        ic = compute_inference_cost("claude-sonnet")
        assert ic.cost_per_1k_input == 0.003
        assert ic.cost_per_1k_output == 0.015

    def test_all_models_in_pricing(self):
        for model in MODEL_PRICING:
            ic = compute_inference_cost(model)
            assert isinstance(ic.cost_per_query, float)


class TestTCO:
    def test_api_model_scales_linearly(self):
        tco_100 = compute_tco("gpt-4o", 100)
        tco_200 = compute_tco("gpt-4o", 200)
        assert abs(tco_200 - 2 * tco_100) < 1e-10

    def test_training_cost_included(self):
        tco_no_train = compute_tco("gpt-4o", 100, training_cost=0.0)
        tco_with_train = compute_tco("gpt-4o", 100, training_cost=10.0)
        assert abs(tco_with_train - tco_no_train - 10.0) < 1e-10

    def test_zero_queries(self):
        tco = compute_tco("gpt-4o", 0, training_cost=5.0)
        assert tco == 5.0

    def test_selfhosted_only_training(self):
        tco = compute_tco("mistral-7b-finetuned", 10000, training_cost=0.70)
        assert tco == 0.70


class TestBreakeven:
    def test_finetuned_vs_gpt4o(self):
        be = compute_breakeven("mistral-7b-finetuned", "gpt-4o", 0.70)
        assert be is not None
        assert isinstance(be, int)
        assert be > 0

    def test_higher_training_cost_more_queries(self):
        be_low = compute_breakeven("mistral-7b-finetuned", "gpt-4o", 1.0)
        be_high = compute_breakeven("mistral-7b-finetuned", "gpt-4o", 10.0)
        assert be_high > be_low

    def test_same_model_returns_none(self):
        be = compute_breakeven("gpt-4o", "gpt-4o", 10.0)
        assert be is None

    def test_cheaper_api_returns_none(self):
        be = compute_breakeven("gpt-4o", "gpt-4o-mini", 10.0)
        assert be is None

    def test_zero_training_cost(self):
        be = compute_breakeven("mistral-7b-finetuned", "gpt-4o", 0.0)
        assert be is not None
        assert be == 1
