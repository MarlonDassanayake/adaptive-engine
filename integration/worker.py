"""Scheduled precompute worker.

Every run: read each active user's attempt history from Postgres,
rebuild their :class:`LearnerState`, and upsert their ability estimate,
adaptive next-item queue and review schedule into
``adaptive_user_state`` for the app to read. Stateless and idempotent —
safe to run from any scheduler (Inngest-invoked host, cron, GitHub
Actions).

Environment:
    DATABASE_URL   Postgres connection string (Supabase pooled URL).

Adjust the ``SCHEMA`` mapping below to the platform's actual table and
column names before deploying.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

import psycopg

from adaptive_engine import (
    AdaptiveEngine,
    EngineConfig,
    Item,
    ItemBank,
    LearnerState,
    Response,
)
from adaptive_engine.experiment import assign_arm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("adaptive-worker")

# ---------------------------------------------------------------------------
# Platform schema mapping — the ONLY thing to edit when deploying.
# ---------------------------------------------------------------------------
SCHEMA = {
    # Source-of-truth attempts table (already exists in the platform).
    "attempts_table": "user_answers",
    "attempts_user_col": "user_id",
    "attempts_item_col": "question_id",
    "attempts_correct_col": "is_correct",
    "attempts_time_col": "answered_at",
}

QUEUE_LENGTH = 10  # questions precomputed per user per run
ACTIVE_WINDOW_DAYS = 60  # only recompute users active in this window
EXPERIMENT = "adaptive-vs-fixed"

ENGINE_CONFIG = EngineConfig(exposure_k=5, review_priority=0.4)


def load_bank(conn: psycopg.Connection) -> ItemBank:
    rows = conn.execute(
        "select item_id, difficulty, discrimination from adaptive_item_params"
    ).fetchall()
    if not rows:
        raise RuntimeError(
            "adaptive_item_params is empty - run integration/calibrate_items.py first"
        )
    return ItemBank(
        Item(id=str(r[0]), difficulty=float(r[1]), discrimination=float(r[2]))
        for r in rows
    )


def load_active_user_responses(
    conn: psycopg.Connection,
) -> dict[str, list[Response]]:
    s = SCHEMA
    query = f"""
        select {s['attempts_user_col']}, {s['attempts_item_col']},
               {s['attempts_correct_col']},
               extract(epoch from {s['attempts_time_col']})
        from {s['attempts_table']}
        where {s['attempts_user_col']} in (
            select distinct {s['attempts_user_col']}
            from {s['attempts_table']}
            where {s['attempts_time_col']} > now() - interval '{ACTIVE_WINDOW_DAYS} days'
        )
        order by {s['attempts_time_col']}
    """
    by_user: dict[str, list[Response]] = {}
    for user_id, item_id, correct, epoch in conn.execute(query):
        by_user.setdefault(str(user_id), []).append(
            Response(item_id=str(item_id), correct=bool(correct), timestamp=float(epoch))
        )
    return by_user


def compute_state(
    engine: AdaptiveEngine, responses: list[Response], now: float
) -> tuple[LearnerState, list[str], dict[str, float]]:
    state = LearnerState()
    for r in responses:
        if r.item_id in engine.bank:
            state = engine.record_response(state, r)
    queue = [item.id for item in engine.next_items(state, QUEUE_LENGTH, now=now)]
    schedule = engine.review_schedule(state)
    return state, queue, schedule


def upsert_user_state(
    conn: psycopg.Connection,
    user_id: str,
    arm: str,
    state: LearnerState,
    queue: list[str],
    schedule: dict[str, float],
) -> None:
    conn.execute(
        """
        insert into adaptive_user_state
            (user_id, arm, theta, theta_se, n_responses, next_items,
             review_schedule, updated_at)
        values (%s, %s, %s, %s, %s, %s, %s, now())
        on conflict (user_id) do update set
            arm = excluded.arm,
            theta = excluded.theta,
            theta_se = excluded.theta_se,
            n_responses = excluded.n_responses,
            next_items = excluded.next_items,
            review_schedule = excluded.review_schedule,
            updated_at = now()
        """,
        (
            user_id,
            arm,
            state.ability,
            state.ability_se,
            len(state.responses),
            json.dumps(queue),
            json.dumps(schedule),
        ),
    )


def run() -> int:
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        log.error("DATABASE_URL is not set")
        return 2

    started = time.time()
    with psycopg.connect(dsn) as conn:
        bank = load_bank(conn)
        by_user = load_active_user_responses(conn)
        log.info("bank=%d items, active users=%d", len(bank), len(by_user))

        now = time.time()
        for user_id, responses in by_user.items():
            arm = assign_arm(user_id, EXPERIMENT)
            # Control users get ability tracking too (useful analytics),
            # but the app only serves adaptive queues to treatment.
            engine = AdaptiveEngine(bank, ENGINE_CONFIG, seed=abs(hash(user_id)) % 2**31)
            state, queue, schedule = compute_state(engine, responses, now)
            upsert_user_state(conn, user_id, arm, state, queue, schedule)
        conn.commit()

    log.info("done: %d users in %.1fs", len(by_user), time.time() - started)
    return 0


if __name__ == "__main__":
    sys.exit(run())
