"""Tests of the AdaptiveEngine facade and the data model."""

import numpy as np
import pytest

from adaptive_engine import (
    AdaptiveEngine,
    EngineConfig,
    Item,
    ItemBank,
    LearnerState,
    Response,
)

HOUR = 3600.0


@pytest.fixture
def bank():
    return ItemBank(
        Item(f"q{i}", difficulty=float(d), tags=("even" if i % 2 == 0 else "odd",))
        for i, d in enumerate(np.linspace(-2.5, 2.5, 30))
    )


class TestModels:
    def test_duplicate_item_ids_rejected(self):
        with pytest.raises(ValueError):
            ItemBank([Item("a", 0.0), Item("a", 1.0)])

    def test_empty_bank_rejected(self):
        with pytest.raises(ValueError):
            ItemBank([])

    def test_nonpositive_discrimination_rejected(self):
        with pytest.raises(ValueError):
            Item("a", 0.0, discrimination=0.0)

    def test_state_serialisation_roundtrip(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        for t in range(5):
            item = engine.next_item(state)
            state = engine.record_response(
                state, Response(item.id, correct=t % 2 == 0, timestamp=t * HOUR)
            )
        restored = LearnerState.from_dict(state.to_dict())
        assert restored.ability == state.ability
        assert restored.ability_se == state.ability_se
        assert len(restored.responses) == len(state.responses)
        assert restored.memory.keys() == state.memory.keys()
        # And the restored state drives the engine identically.
        assert engine.estimate_ability(restored).theta == engine.estimate_ability(state).theta


class TestRecordResponse:
    def test_returns_new_state_without_mutating_input(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        new = engine.record_response(state, Response("q0", True, 0.0))
        assert state.responses == [] and state.memory == {}
        assert len(new.responses) == 1 and "q0" in new.memory

    def test_ability_moves_with_evidence(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        up, down = LearnerState(), LearnerState()
        for t, item_id in enumerate(bank.ids[:10]):
            up = engine.record_response(up, Response(item_id, True, t * HOUR))
            down = engine.record_response(down, Response(item_id, False, t * HOUR))
        assert up.ability > 0.5
        assert down.ability < -0.5
        assert up.ability_se < 1.0  # tighter than the prior

    def test_unknown_item_rejected(self, bank):
        engine = AdaptiveEngine(bank)
        with pytest.raises(KeyError):
            engine.record_response(LearnerState(), Response("nope", True, 0.0))


class TestNextItem:
    def test_never_repeats_unseen_items(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        served = []
        for t in range(len(bank)):
            item = engine.next_item(state)
            assert item is not None
            served.append(item.id)
            state = engine.record_response(state, Response(item.id, True, t * 1.0))
        assert len(set(served)) == len(bank)  # each item exactly once
        # Bank exhausted, nothing due yet at the same instant:
        assert engine.next_item(state, now=served and t * 1.0) is None

    def test_difficulty_adapts_upward_for_strong_learner(self, bank):
        engine = AdaptiveEngine(bank, EngineConfig(exposure_k=1), seed=0)
        state = LearnerState()
        difficulties = []
        for t in range(12):
            item = engine.next_item(state)
            difficulties.append(item.difficulty)
            state = engine.record_response(state, Response(item.id, True, t * HOUR))
        assert difficulties[-1] > difficulties[0]  # all-correct drives difficulty up

    def test_serves_due_review_when_no_unseen_left(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        for t, item_id in enumerate(bank.ids):
            state = engine.record_response(state, Response(item_id, True, t * 1.0))
        much_later = 365 * 24 * HOUR
        item = engine.next_item(state, now=much_later)
        assert item is not None  # everything long-forgotten -> review served

    def test_next_items_returns_distinct_queue(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        queue = engine.next_items(LearnerState(), n=10)
        ids = [i.id for i in queue]
        assert len(ids) == 10 and len(set(ids)) == 10

    def test_next_items_caps_at_bank_size(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        queue = engine.next_items(LearnerState(), n=100)
        assert len(queue) == len(bank)

    def test_content_targets_respected(self):
        items = [
            Item(f"q{i}", difficulty=0.0, tags=("a" if i < 50 else "b",))
            for i in range(100)
        ]
        engine = AdaptiveEngine(
            ItemBank(items),
            EngineConfig(exposure_k=3, content_targets={"a": 0.8, "b": 0.2}),
            seed=0,
        )
        queue = engine.next_items(LearnerState(), n=20)
        share_a = sum("a" in i.tags for i in queue) / len(queue)
        assert share_a == pytest.approx(0.8, abs=0.1)


class TestReviews:
    def test_review_queue_ordered_most_forgotten_first(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        state = engine.record_response(state, Response("q0", True, 0.0))
        state = engine.record_response(state, Response("q1", True, 100 * HOUR))
        now = 200 * HOUR
        due = engine.review_queue(state, now=now)
        assert [i.id for i in due] == ["q0", "q1"]  # q0 reviewed longest ago

    def test_nothing_due_immediately_after_answering(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = engine.record_response(LearnerState(), Response("q0", True, 0.0))
        assert engine.review_queue(state, now=0.0) == []

    def test_review_schedule_covers_all_seen_items(self, bank):
        engine = AdaptiveEngine(bank, seed=0)
        state = LearnerState()
        for t, item_id in enumerate(bank.ids[:5]):
            state = engine.record_response(state, Response(item_id, True, t * HOUR))
        schedule = engine.review_schedule(state)
        assert set(schedule) == set(bank.ids[:5])
        assert all(due > 0 for due in schedule.values())


class TestDomainAgnosticism:
    def test_same_engine_runs_any_item_bank(self):
        """The engine must work identically on completely unrelated
        domains — here, a vocabulary bank with string metadata."""
        vocab = ItemBank(
            Item(word, difficulty=len(word) / 4 - 1.5, metadata={"definition": "..."})
            for word in ["cat", "ephemeral", "dog", "perspicacious", "sun", "ubiquitous"]
        )
        engine = AdaptiveEngine(vocab, seed=0)
        state = LearnerState()
        for t in range(4):
            item = engine.next_item(state)
            state = engine.record_response(
                state, Response(item.id, correct=len(item.id) < 6, timestamp=t * HOUR)
            )
        assert np.isfinite(state.ability)
        assert len(state.responses) == 4
