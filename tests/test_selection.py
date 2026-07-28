"""Unit tests for CAT item selection."""

import numpy as np
import pytest

from adaptive_engine.models import Item
from adaptive_engine.selection import select_next


def make_items(difficulties, tags=None):
    return [
        Item(
            id=f"q{i}",
            difficulty=float(d),
            tags=(tags[i],) if tags else (),
        )
        for i, d in enumerate(difficulties)
    ]


class TestSelectNext:
    def test_deterministic_max_information(self):
        # With exposure_k=1 the item nearest theta must always win.
        items = make_items([-2.0, -1.0, 0.0, 1.0, 2.0])
        chosen = select_next(theta=0.9, candidates=items, exposure_k=1)
        assert chosen.id == "q3"  # difficulty 1.0 is closest to theta 0.9

    def test_tracks_ability(self):
        items = make_items(np.linspace(-3, 3, 61))
        for theta in (-2.5, -1.0, 0.0, 1.7):
            chosen = select_next(theta=theta, candidates=items, exposure_k=1)
            assert chosen.difficulty == pytest.approx(theta, abs=0.11)

    def test_exposure_control_varies_selection(self):
        items = make_items(np.linspace(-1, 1, 21))
        rng = np.random.default_rng(0)
        picks = {
            select_next(0.0, items, exposure_k=5, rng=rng).id for _ in range(50)
        }
        assert len(picks) > 1  # randomesque pool actually spreads exposure

    def test_exposure_pool_is_top_k(self):
        # Every randomesque pick must come from the k most informative items.
        items = make_items(np.linspace(-3, 3, 31))
        rng = np.random.default_rng(1)
        for _ in range(100):
            chosen = select_next(0.0, items, exposure_k=5, rng=rng)
            assert abs(chosen.difficulty) <= 0.5  # top-5 around theta=0

    def test_content_balancing_hits_targets(self):
        tags = ["maths", "verbal"] * 20
        items = make_items(np.linspace(-2, 2, 40), tags=tags)
        targets = {"maths": 0.75, "verbal": 0.25}
        rng = np.random.default_rng(2)
        administered = []
        remaining = list(items)
        for _ in range(20):
            chosen = select_next(
                0.0, remaining, administered, exposure_k=3,
                content_targets=targets, rng=rng,
            )
            administered.append(chosen)
            remaining.remove(chosen)
        maths_share = sum("maths" in i.tags for i in administered) / len(administered)
        assert maths_share == pytest.approx(0.75, abs=0.1)

    def test_reproducible_with_seed(self):
        items = make_items(np.linspace(-1, 1, 21))
        a = [select_next(0.0, items, exposure_k=5, rng=np.random.default_rng(7)).id for _ in range(5)]
        b = [select_next(0.0, items, exposure_k=5, rng=np.random.default_rng(7)).id for _ in range(5)]
        assert a == b

    def test_empty_candidates_raises(self):
        with pytest.raises(ValueError):
            select_next(0.0, [])

    def test_bad_exposure_k_raises(self):
        with pytest.raises(ValueError):
            select_next(0.0, make_items([0.0]), exposure_k=0)
