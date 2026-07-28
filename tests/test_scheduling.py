"""Unit tests for the spaced-repetition scheduler."""

import pytest

from adaptive_engine.scheduling import (
    EASE_FACTOR,
    INITIAL_HALF_LIFE_HOURS,
    MAX_HALF_LIFE_HOURS,
    is_due,
    next_due_time,
    recall_probability,
    update_memory,
)

HOUR = 3600.0


class TestUpdateMemory:
    def test_first_correct_review(self):
        m = update_memory(None, correct=True, now=0.0)
        assert m.half_life == INITIAL_HALF_LIFE_HOURS
        assert m.streak == 1
        assert m.n_reviews == 1

    def test_first_failed_review_shorter_half_life(self):
        m = update_memory(None, correct=False, now=0.0)
        assert m.half_life < INITIAL_HALF_LIFE_HOURS
        assert m.streak == 0

    def test_success_grows_half_life(self):
        m = update_memory(None, correct=True, now=0.0)
        m2 = update_memory(m, correct=True, now=24 * HOUR)
        assert m2.half_life == pytest.approx(m.half_life * EASE_FACTOR)
        assert m2.streak == 2
        assert m2.n_reviews == 2

    def test_failure_shrinks_half_life_and_resets_streak(self):
        m = update_memory(None, correct=True, now=0.0)
        m = update_memory(m, correct=True, now=24 * HOUR)
        m2 = update_memory(m, correct=False, now=48 * HOUR)
        assert m2.half_life < m.half_life
        assert m2.streak == 0

    def test_half_life_capped(self):
        m = update_memory(None, correct=True, now=0.0)
        for i in range(1, 60):
            m = update_memory(m, correct=True, now=i * HOUR)
        assert m.half_life <= MAX_HALF_LIFE_HOURS

    def test_spacing_effect_intervals_grow(self):
        """The classic spacing effect: successive successful reviews are
        scheduled further and further apart."""
        m = update_memory(None, correct=True, now=0.0)
        gaps = []
        now = 0.0
        for _ in range(4):
            due = next_due_time(m)
            gaps.append(due - now)
            now = due
            m = update_memory(m, correct=True, now=now)
        assert all(b > a for a, b in zip(gaps, gaps[1:]))


class TestRecallProbability:
    def test_immediately_after_review_is_one(self):
        m = update_memory(None, correct=True, now=0.0)
        assert recall_probability(m, now=0.0) == pytest.approx(1.0)

    def test_half_at_one_half_life(self):
        m = update_memory(None, correct=True, now=0.0)
        assert recall_probability(m, now=m.half_life * HOUR) == pytest.approx(0.5)

    def test_monotone_decay(self):
        m = update_memory(None, correct=True, now=0.0)
        probs = [recall_probability(m, now=t * HOUR) for t in range(0, 100, 10)]
        assert all(b < a for a, b in zip(probs, probs[1:]))

    def test_clock_skew_does_not_exceed_one(self):
        # A 'now' before last_review (clock skew) must not give p > 1.
        m = update_memory(None, correct=True, now=100 * HOUR)
        assert recall_probability(m, now=0.0) == pytest.approx(1.0)


class TestDueness:
    def test_due_exactly_at_next_due_time(self):
        m = update_memory(None, correct=True, now=0.0)
        due_at = next_due_time(m, threshold=0.5)
        assert not is_due(m, due_at - HOUR, threshold=0.5)
        assert is_due(m, due_at + 1.0, threshold=0.5)

    def test_default_threshold_is_one_half_life(self):
        m = update_memory(None, correct=True, now=0.0)
        assert next_due_time(m, 0.5) == pytest.approx(m.half_life * HOUR)

    def test_bad_threshold_raises(self):
        m = update_memory(None, correct=True, now=0.0)
        with pytest.raises(ValueError):
            next_due_time(m, threshold=1.5)
