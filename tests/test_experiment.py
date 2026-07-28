"""Tests for the A/B experiment harness."""

import numpy as np
import pytest

from adaptive_engine import Item, ItemBank, Response
from adaptive_engine.experiment import assign_arm, compare_arms, learning_gain
from adaptive_engine.irt import probability


@pytest.fixture(scope="module")
def bank():
    rng = np.random.default_rng(5)
    return ItemBank(
        Item(f"q{i}", difficulty=float(d))
        for i, d in enumerate(rng.normal(0, 1, 80))
    )


class TestAssignArm:
    def test_stable(self):
        assert all(
            assign_arm("user-42") == assign_arm("user-42") for _ in range(10)
        )

    def test_roughly_balanced(self):
        arms = [assign_arm(f"user-{i}") for i in range(2000)]
        share = arms.count("treatment") / len(arms)
        assert 0.45 < share < 0.55

    def test_experiment_name_reshuffles(self):
        users = [f"user-{i}" for i in range(200)]
        a = [assign_arm(u, "exp-a") for u in users]
        b = [assign_arm(u, "exp-b") for u in users]
        assert a != b  # different experiments give independent splits

    def test_custom_arms(self):
        assert assign_arm("u", arms=("x", "y", "z")) in ("x", "y", "z")

    def test_empty_arms_raises(self):
        with pytest.raises(ValueError):
            assign_arm("u", arms=())


def simulate_user(bank, theta0, gain_per_q, n, rng):
    """A synthetic user whose true ability rises as they practise."""
    responses = []
    ids = rng.choice(bank.ids, size=n, replace=False)
    for k, item_id in enumerate(ids):
        theta = theta0 + gain_per_q * k
        item = bank[item_id]
        correct = bool(rng.random() < probability(theta, item.difficulty))
        responses.append(Response(item_id, correct, timestamp=float(k) * 60.0))
    return responses


class TestLearningGain:
    def test_ineligible_below_min_responses(self, bank):
        rng = np.random.default_rng(0)
        responses = simulate_user(bank, 0.0, 0.0, 10, rng)
        assert learning_gain(responses, bank) is None

    def test_improving_user_positive_gain(self, bank):
        rng = np.random.default_rng(1)
        gains = [
            learning_gain(simulate_user(bank, -0.5, 0.05, 60, rng), bank)
            for _ in range(30)
        ]
        assert np.mean(gains) > 0.4  # true gain is 1.0 theta per 20 q

    def test_static_user_near_zero_gain(self, bank):
        rng = np.random.default_rng(2)
        gains = [
            learning_gain(simulate_user(bank, 0.3, 0.0, 60, rng), bank)
            for _ in range(30)
        ]
        assert abs(np.mean(gains)) < 0.25

    def test_uses_timestamps_not_input_order(self, bank):
        rng = np.random.default_rng(3)
        responses = simulate_user(bank, -0.5, 0.06, 40, rng)
        shuffled = list(responses)
        rng.shuffle(shuffled)
        assert learning_gain(shuffled, bank) == pytest.approx(
            learning_gain(responses, bank)
        )

    def test_bad_window_config_raises(self, bank):
        with pytest.raises(ValueError):
            learning_gain([], bank, window=10, min_responses=15)


class TestCompareArms:
    def test_detects_real_difference(self, bank):
        rng = np.random.default_rng(4)
        treatment = [
            learning_gain(simulate_user(bank, -0.5, 0.05, 60, rng), bank)
            for _ in range(25)
        ]
        control = [
            learning_gain(simulate_user(bank, -0.5, 0.015, 60, rng), bank)
            for _ in range(25)
        ]
        result = compare_arms(treatment, control, seed=0)
        assert result.diff > 0
        assert result.diff_ci95[0] < result.diff < result.diff_ci95[1]
        assert result.cohens_d > 0.5
        assert result.p_value < 0.05

    def test_null_effect_not_significant(self, bank):
        rng = np.random.default_rng(6)
        arm = lambda: [
            learning_gain(simulate_user(bank, 0.0, 0.03, 60, rng), bank)
            for _ in range(15)
        ]
        result = compare_arms(arm(), arm(), seed=0)
        assert result.p_value > 0.05
        assert result.diff_ci95[0] < 0 < result.diff_ci95[1]

    def test_pct_improvement_only_with_positive_control(self):
        up = list(np.random.default_rng(7).normal(0.5, 0.1, 20))
        down = list(np.random.default_rng(8).normal(-0.2, 0.1, 20))
        result = compare_arms(up, down, seed=0)
        assert result.pct_improvement is None  # control mean negative

        result2 = compare_arms([x + 0.2 for x in up], up, seed=0)
        assert result2.pct_improvement is not None
        assert result2.pct_improvement > 0

    def test_small_samples_rejected(self):
        with pytest.raises(ValueError):
            compare_arms([0.1], [0.2, 0.3])

    def test_summary_is_printable(self):
        rng = np.random.default_rng(9)
        result = compare_arms(rng.normal(0.4, 0.2, 12), rng.normal(0.3, 0.2, 11), seed=0)
        text = result.summary()
        assert "treatment" in text and "95% CI" in text
