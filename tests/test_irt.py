"""Unit tests for the IRT primitives."""

import numpy as np
import pytest

from adaptive_engine.irt import (
    calibrate,
    estimate_ability,
    fisher_information,
    probability,
)


class TestProbability:
    def test_at_difficulty_is_half(self):
        assert probability(0.7, 0.7) == pytest.approx(0.5)

    def test_monotone_in_theta(self):
        thetas = np.linspace(-4, 4, 50)
        p = probability(thetas, 0.0, 1.3)
        assert np.all(np.diff(p) > 0)

    def test_higher_ability_higher_probability(self):
        assert probability(1.0, 0.0) > probability(-1.0, 0.0)

    def test_discrimination_steepens_curve(self):
        # Above difficulty, a steeper item gives a higher probability.
        assert probability(1.0, 0.0, discrimination=2.5) > probability(
            1.0, 0.0, discrimination=0.5
        )

    def test_extreme_values_are_finite(self):
        p = probability(np.array([-50.0, 50.0]), 0.0, 3.0)
        assert np.all(np.isfinite(p))
        assert 0.0 <= p[0] < 1e-10
        assert 1.0 - 1e-10 < p[1] <= 1.0


class TestFisherInformation:
    def test_maximised_at_item_difficulty(self):
        thetas = np.linspace(-3, 3, 601)
        info = fisher_information(thetas, difficulty=0.8)
        assert thetas[np.argmax(info)] == pytest.approx(0.8, abs=0.02)

    def test_scales_with_discrimination_squared(self):
        i1 = fisher_information(0.0, 0.0, discrimination=1.0)
        i2 = fisher_information(0.0, 0.0, discrimination=2.0)
        assert i2 == pytest.approx(4.0 * i1)


class TestEstimateAbility:
    def test_no_responses_returns_prior(self):
        est = estimate_ability(np.array([]), np.array([]))
        assert est.theta == pytest.approx(0.0)
        assert est.se == pytest.approx(1.0, abs=0.05)

    def test_correct_answers_raise_estimate(self):
        difficulty = np.zeros(10)
        up = estimate_ability(np.ones(10), difficulty)
        down = estimate_ability(np.zeros(10), difficulty)
        assert up.theta > 0.5
        assert down.theta < -0.5

    def test_all_correct_stays_finite(self):
        # The MLE would be +inf here; EAP must stay finite and bounded.
        est = estimate_ability(np.ones(30), np.zeros(30))
        assert np.isfinite(est.theta)
        assert est.theta < 6.0

    def test_se_shrinks_with_more_evidence(self):
        rng = np.random.default_rng(0)
        difficulty = rng.normal(size=40)
        correct = (rng.random(40) < probability(0.5, difficulty)).astype(float)
        few = estimate_ability(correct[:5], difficulty[:5])
        many = estimate_ability(correct, difficulty)
        assert many.se < few.se

    def test_unpacks_as_tuple(self):
        theta, se = estimate_ability(np.array([1.0]), np.array([0.0]))
        assert isinstance(theta, float) and isinstance(se, float)


class TestCalibrate:
    # 40 items per learner keeps the theta-recovery ceiling (which is
    # limited by test length, not the estimator) above the asserted bar.
    def _make_data(self, model, n_learners=400, n_items=40, seed=1):
        rng = np.random.default_rng(seed)
        theta = rng.normal(0, 1, n_learners)
        b = rng.uniform(-2, 2, n_items)
        a = np.exp(rng.normal(0, 0.25, n_items)) if model == "2PL" else np.ones(n_items)
        p = probability(theta[:, None], b[None, :], a[None, :])
        resp = (rng.random((n_learners, n_items)) < p).astype(float)
        return resp, b, a, theta

    def test_1pl_recovers_difficulty_ordering(self):
        resp, b_true, _, _ = self._make_data("1PL")
        b_est, a_est, _ = calibrate(resp, model="1PL")
        assert np.corrcoef(b_true, b_est)[0, 1] > 0.95
        assert np.allclose(a_est, 1.0)  # 1PL never fits discrimination

    def test_2pl_recovers_parameters(self):
        resp, b_true, a_true, theta_true = self._make_data("2PL")
        b_est, a_est, theta_est = calibrate(resp, model="2PL")
        assert np.corrcoef(b_true, b_est)[0, 1] > 0.95
        assert np.corrcoef(a_true, a_est)[0, 1] > 0.5
        assert np.corrcoef(theta_true, theta_est)[0, 1] > 0.9

    def test_handles_missing_responses(self):
        resp, b_true, _, _ = self._make_data("1PL")
        rng = np.random.default_rng(2)
        mask = rng.random(resp.shape) < 0.5  # half the entries missing
        resp_missing = np.where(mask, np.nan, resp)
        b_est, _, _ = calibrate(resp_missing, model="1PL")
        assert np.corrcoef(b_true, b_est)[0, 1] > 0.9

    def test_rejects_bad_model(self):
        with pytest.raises(ValueError):
            calibrate(np.ones((3, 3)), model="3PL")

    def test_rejects_all_nan(self):
        with pytest.raises(ValueError):
            calibrate(np.full((3, 3), np.nan))
