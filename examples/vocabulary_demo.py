"""Second-domain demo: English vocabulary flashcards.

The item bank here is GRE-style vocabulary, nothing to do with 11-plus
exam prep, and the engine drives it unchanged - which is the point: an
:class:`Item` is just an id + IRT parameters + free-form metadata, and
the engine doesn't care whether the metadata holds word definitions or
maths questions.

Run with  ``python examples/vocabulary_demo.py``  from the repo root.

The demo simulates a learner with a fixed (hidden) vocabulary ability
working through three daily sessions, and shows: adaptive word selection
homing in on their level, the ability estimate converging, and the
spaced-repetition scheduler bringing words back for review across days.
"""

from __future__ import annotations

import numpy as np

from adaptive_engine import (
    AdaptiveEngine,
    EngineConfig,
    Item,
    ItemBank,
    LearnerState,
    Response,
)
from adaptive_engine.irt import probability

HOUR = 3600.0
DAY = 24 * HOUR

# ---------------------------------------------------------------------------
# A small vocabulary bank. Difficulty is on the usual IRT logit scale:
# negative = easy (most learners know it), positive = hard.
# In a real deployment these come from `adaptive_engine.irt.calibrate`
# run over learners' response history; here they are hand-set for a demo.
# ---------------------------------------------------------------------------
WORDS = [
    # (word, difficulty, definition)
    ("happy", -2.5, "feeling or showing pleasure"),
    ("brave", -2.0, "ready to face danger or pain"),
    ("ancient", -1.5, "belonging to the very distant past"),
    ("reluctant", -0.8, "unwilling and hesitant"),
    ("candid", -0.3, "truthful and straightforward"),
    ("frugal", 0.0, "sparing or economical with money"),
    ("pragmatic", 0.3, "dealing with things sensibly and realistically"),
    ("ephemeral", 0.8, "lasting for a very short time"),
    ("obsequious", 1.3, "obedient or attentive to an excessive degree"),
    ("perspicacious", 1.8, "having keen insight and understanding"),
    ("recondite", 2.3, "little known; abstruse"),
    ("sesquipedalian", 2.8, "characterised by long words; long-winded"),
]


def build_bank() -> ItemBank:
    return ItemBank(
        Item(
            id=word,
            difficulty=difficulty,
            tags=("vocabulary",),
            metadata={"definition": definition},
        )
        for word, difficulty, definition in WORDS
    )


def simulate_answer(true_ability: float, item: Item, rng: np.random.Generator) -> bool:
    """The simulated learner answers according to the true IRT model."""
    return bool(rng.random() < probability(true_ability, item.difficulty, item.discrimination))


def run_session(engine, state, true_ability, start_time, n_questions, rng, label):
    print(f"\n--- {label} ---")
    for i in range(n_questions):
        now = start_time + i * 30.0  # a question every 30 seconds
        item = engine.next_item(state, now=now)
        if item is None:
            print("  (bank exhausted, nothing due)")
            break
        correct = simulate_answer(true_ability, item, rng)
        seen_before = item.id in state.seen_item_ids
        state = engine.record_response(state, Response(item.id, correct, now))
        kind = "review" if seen_before else "new   "
        print(
            f"  {kind}  {item.id:<15} (difficulty {item.difficulty:+.1f})  "
            f"{'correct' if correct else 'WRONG':<7}  "
            f"-> ability {state.ability:+.2f} (se {state.ability_se:.2f})"
        )
    return state


def main():
    rng = np.random.default_rng(11)
    true_ability = 0.6  # hidden from the engine
    bank = build_bank()
    engine = AdaptiveEngine(bank, EngineConfig(exposure_k=2, review_priority=0.6), seed=7)
    state = LearnerState()

    print(f"Vocabulary demo - simulated learner with hidden ability {true_ability:+.1f}")
    print(f"Bank: {len(bank)} words, difficulties "
          f"{min(i.difficulty for i in bank):+.1f} to {max(i.difficulty for i in bank):+.1f}")

    state = run_session(engine, state, true_ability, 0.0, 8, rng, "Day 1 session")
    state = run_session(engine, state, true_ability, 1 * DAY, 6, rng, "Day 2 session")
    state = run_session(engine, state, true_ability, 3 * DAY, 6, rng, "Day 4 session")

    print(f"\nFinal ability estimate: {state.ability:+.2f} (se {state.ability_se:.2f}) "
          f"vs true {true_ability:+.2f}")

    print("\nReview forecast (when each word next comes due):")
    schedule = engine.review_schedule(state)
    for word, due in sorted(schedule.items(), key=lambda kv: kv[1]):
        print(f"  {word:<15} due at day {due / DAY:5.1f}")


if __name__ == "__main__":
    main()
