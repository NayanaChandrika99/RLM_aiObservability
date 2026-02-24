# ABOUTME: Validates CLEAR-style metric helpers for fixed-subset TRAIL repeat evaluation.
# ABOUTME: Ensures Eff%, pass@k (R@k), and weighted CLEAR composite scoring remain deterministic.

from __future__ import annotations

import pytest

from arcgentica import trail_fixed_eval


def test_eff_percent_counts_exact_trace_successes() -> None:
    per_trace_joint = {
        "trace_a": 1.0,
        "trace_b": 0.6,
        "trace_c": 1.0,
        "trace_d": 0.0,
    }

    eff_percent = trail_fixed_eval._eff_percent(per_trace_joint)

    assert eff_percent == pytest.approx(50.0)


def test_pass_at_k_counts_traces_successful_in_all_k_repeats() -> None:
    per_repeat_trace_joint = [
        {"trace_a": 1.0, "trace_b": 1.0},
        {"trace_a": 1.0, "trace_b": 0.5},
        {"trace_a": 1.0, "trace_b": 1.0},
    ]

    pass_at_k, successes, total = trail_fixed_eval._pass_at_k(
        per_repeat_trace_joint=per_repeat_trace_joint,
        trace_ids=["trace_a", "trace_b"],
        k=3,
    )

    assert pass_at_k == pytest.approx(0.5)
    assert successes == 1
    assert total == 2


def test_clear_weighted_score_uses_expected_normalization() -> None:
    score, components, weights = trail_fixed_eval._clear_weighted_score(
        cna_mean=1500.0,
        sla_mean=90.0,
        eff_mean=70.0,
        pas_mean=0.8,
        pass_at_k=0.6,
        weights={
            "cost": 0.2,
            "latency": 0.2,
            "efficacy": 0.2,
            "assurance": 0.2,
            "reliability": 0.2,
        },
        cna_target=3000.0,
    )

    assert score == pytest.approx(70.0)
    assert components == {
        "cost": 50.0,
        "latency": 90.0,
        "efficacy": 70.0,
        "assurance": 80.0,
        "reliability": 60.0,
    }
    assert weights == {
        "cost": 0.2,
        "latency": 0.2,
        "efficacy": 0.2,
        "assurance": 0.2,
        "reliability": 0.2,
    }
