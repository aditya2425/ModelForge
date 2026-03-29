"""Tests for the recommendation engine."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.analysis.recommendations import (
    Recommendation,
    APPROACH_DESCRIPTIONS,
    recommend,
    compare_approaches,
)


class TestRecommend:
    def test_returns_recommendation(self):
        rec = recommend()
        assert isinstance(rec, Recommendation)

    def test_valid_approach(self):
        rec = recommend()
        assert rec.approach in ("fine_tuning", "rag", "prompt_engineering")

    def test_confidence_range(self):
        rec = recommend()
        assert 0.0 <= rec.confidence <= 1.0

    def test_has_reasoning(self):
        rec = recommend()
        assert len(rec.reasoning) > 0

    def test_high_domain_high_data_prefers_finetuning(self):
        rec = recommend(domain_specificity=0.9, data_availability=0.9,
                       knowledge_freshness=0.1, task_complexity=0.5, budget_constraint=0.2)
        assert rec.approach == "fine_tuning"

    def test_high_freshness_prefers_rag(self):
        rec = recommend(domain_specificity=0.2, data_availability=0.5,
                       knowledge_freshness=0.95, task_complexity=0.8, budget_constraint=0.2)
        assert rec.approach == "rag"

    def test_low_domain_low_data_high_budget_prefers_prompt(self):
        rec = recommend(domain_specificity=0.1, data_availability=0.1,
                       knowledge_freshness=0.1, task_complexity=0.1, budget_constraint=0.9)
        assert rec.approach == "prompt_engineering"

    def test_reasoning_matches_approach(self):
        rec = recommend()
        assert rec.reasoning == APPROACH_DESCRIPTIONS[rec.approach]

    def test_all_zeros(self):
        rec = recommend(0.0, 0.0, 0.0, 0.0, 0.0)
        assert rec.approach in ("fine_tuning", "rag", "prompt_engineering")

    def test_all_ones(self):
        rec = recommend(1.0, 1.0, 1.0, 1.0, 1.0)
        assert rec.approach in ("fine_tuning", "rag", "prompt_engineering")


class TestCompareApproaches:
    def test_returns_three_entries(self):
        results = compare_approaches()
        assert len(results) == 3

    def test_sorted_descending(self):
        results = compare_approaches()
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_all_approaches_present(self):
        results = compare_approaches()
        approaches = {r["approach"] for r in results}
        assert approaches == {"fine_tuning", "rag", "prompt_engineering"}

    def test_has_description(self):
        results = compare_approaches()
        for r in results:
            assert "description" in r
            assert len(r["description"]) > 0

    def test_has_score(self):
        results = compare_approaches()
        for r in results:
            assert "score" in r
            assert isinstance(r["score"], float)

    def test_scores_are_positive(self):
        results = compare_approaches()
        for r in results:
            assert r["score"] >= 0.0

    def test_first_result_matches_recommend(self):
        results = compare_approaches(0.8, 0.8, 0.1, 0.5, 0.3)
        rec = recommend(0.8, 0.8, 0.1, 0.5, 0.3)
        assert results[0]["approach"] == rec.approach

    def test_different_params_different_order(self):
        r1 = compare_approaches(0.9, 0.9, 0.1, 0.5, 0.2)
        r2 = compare_approaches(0.1, 0.1, 0.9, 0.8, 0.2)
        assert r1[0]["approach"] != r2[0]["approach"]


class TestApproachDescriptions:
    def test_all_three_present(self):
        assert "fine_tuning" in APPROACH_DESCRIPTIONS
        assert "rag" in APPROACH_DESCRIPTIONS
        assert "prompt_engineering" in APPROACH_DESCRIPTIONS

    def test_descriptions_non_empty(self):
        for desc in APPROACH_DESCRIPTIONS.values():
            assert len(desc) > 20
