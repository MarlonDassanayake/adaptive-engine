"""Simulation tests.

Synthetic learners with known abilities answer items according to the
true IRT model; the estimator must recover those abilities, and
adaptive selection must reach a target precision in fewer items than
fixed-order presentation.
"""

import numpy as np
import pytest

from adaptive_engine.simulation import (
    ability_recovery,
    efficiency_experiment,
    make_synthetic_bank,
)


@pytest.fixture(scope="module")
def bank():
    return make_synthetic_bank(300, seed=42)


class TestAbilityRecovery:
    def test_adaptive_recovery_is_accurate(self, bank):
        result = ability_recovery(bank, n_learners=60, n_items_each=40, seed=0)
        assert result.correlation > 0.9
        assert result.rmse < 0.45

    def test_estimator_is_roughly_calibrated(self, bank):
        """The reported SE should approximate the actual estimation
        error — uncertainty honesty, not just point accuracy."""
        result = ability_recovery(bank, n_learners=60, n_items_each=40, seed=1)
        assert result.mean_se == pytest.approx(result.rmse, rel=0.4)

    def test_more_items_better_recovery(self, bank):
        short = ability_recovery(bank, n_learners=50, n_items_each=8, seed=2)
        long = ability_recovery(bank, n_learners=50, n_items_each=45, seed=2)
        assert long.rmse < short.rmse


class TestEfficiency:
    def test_adaptive_needs_fewer_items_than_fixed(self, bank):
        result = efficiency_experiment(
            bank, n_learners=40, target_se=0.35, max_items=120, seed=0
        )
        assert result.n_learners > 0
        assert result.mean_adaptive < result.mean_fixed
        assert result.pct_fewer_items > 0.0

    def test_efficiency_is_paired_and_finite(self, bank):
        result = efficiency_experiment(
            bank, n_learners=30, target_se=0.4, max_items=120, seed=3
        )
        both = ~np.isnan(result.adaptive_items) & ~np.isnan(result.fixed_items)
        assert result.n_learners == both.sum()
        assert np.isfinite(result.pct_fewer_items)
