"""One-off / weekly item calibration job.

Builds the (learners x items) response matrix from the platform's
attempts table, fits 2PL item parameters by marginal maximum likelihood
(`adaptive_engine.irt.calibrate`), and writes them to
``adaptive_item_params``.

Run BEFORE the A/B experiment starts, then freeze (do not re-run) until
the experiment ends — both arms must be scored on identical parameters.

Environment:
    DATABASE_URL   Postgres connection string.

Items with too few attempts for a stable fit are seeded from the
platform's editorial difficulty instead: questions.difficulty_grade
(4.0-9.0) is mapped linearly onto the IRT logit scale,
b = (grade - 6.5) * 0.6, discrimination 1.0. These rows are marked
source='seeded' (vs 'em') so they can be re-fitted once attempts accrue.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import psycopg

from adaptive_engine.irt import calibrate
from worker import SCHEMA  # same schema mapping as the worker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("adaptive-calibrate")

MIN_ATTEMPTS_PER_ITEM = 10
MIN_ATTEMPTS_PER_USER = 5

# Editorial-difficulty seeding for items without enough attempt data:
# grade 4.0 (easiest) -> b = -1.5, grade 6.5 -> 0.0, grade 9.0 -> +1.5.
SEED_GRADE_CENTER = 6.5
SEED_GRADE_SCALE = 0.6


def fetch_editorial_difficulty(conn) -> dict[str, float]:
    """question_id -> seeded IRT difficulty from questions.difficulty_grade."""
    rows = conn.execute(
        "select id, difficulty_grade from public.questions"
    ).fetchall()
    return {
        str(qid): (float(grade) - SEED_GRADE_CENTER) * SEED_GRADE_SCALE
        for qid, grade in rows
        if grade is not None
    }


def build_response_matrix(conn):
    s = SCHEMA
    rows = conn.execute(
        f"""
        select {s['attempts_user_col']}, {s['attempts_item_col']},
               -- last attempt per (user, item) wins
               (array_agg({s['attempts_correct_col']}
                          order by {s['attempts_time_col']} desc))[1]
        from {s['attempts_table']}
        group by 1, 2
        """
    ).fetchall()
    users = sorted({str(r[0]) for r in rows})
    items = sorted({str(r[1]) for r in rows})
    u_idx = {u: i for i, u in enumerate(users)}
    i_idx = {it: j for j, it in enumerate(items)}
    matrix = np.full((len(users), len(items)), np.nan)
    for user_id, item_id, correct in rows:
        matrix[u_idx[str(user_id)], i_idx[str(item_id)]] = float(bool(correct))

    # Trim sparse rows/columns for a stabler fit.
    keep_items = np.nansum(~np.isnan(matrix), axis=0) >= MIN_ATTEMPTS_PER_ITEM
    keep_users = np.nansum(~np.isnan(matrix), axis=1) >= MIN_ATTEMPTS_PER_USER
    return (
        matrix[np.ix_(keep_users, keep_items)],
        [it for it, k in zip(items, keep_items) if k],
        [it for it, k in zip(items, keep_items) if not k],
    )


def run() -> int:
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        log.error("DATABASE_URL is not set")
        return 2

    with psycopg.connect(dsn) as conn:
        seeded_b = fetch_editorial_difficulty(conn)
        matrix, calibrated_ids, skipped_ids = build_response_matrix(conn)
        log.info(
            "matrix: %d users x %d items (%d items too sparse -> seeded from difficulty_grade)",
            matrix.shape[0], matrix.shape[1], len(skipped_ids),
        )
        if matrix.size > 0 and matrix.shape[0] >= 3:
            difficulty, discrimination, _ = calibrate(matrix, model="2PL")
        else:
            log.warning("not enough attempt data to run EM - seeding everything")
            calibrated_ids, skipped_ids = [], calibrated_ids + skipped_ids
            difficulty, discrimination = [], []

        for item_id, b, a in zip(calibrated_ids, difficulty, discrimination):
            conn.execute(
                """
                insert into adaptive_item_params
                    (item_id, difficulty, discrimination, source, calibrated_at)
                values (%s, %s, %s, 'em', now())
                on conflict (item_id) do update set
                    difficulty = excluded.difficulty,
                    discrimination = excluded.discrimination,
                    source = 'em',
                    calibrated_at = now()
                """,
                (item_id, float(b), float(a)),
            )

        # Every question not calibrated from data gets a seeded difficulty,
        # so the whole bank is usable from day one.
        all_ids = set(seeded_b)
        for item_id in (all_ids - set(calibrated_ids)) | set(skipped_ids):
            conn.execute(
                """
                insert into adaptive_item_params
                    (item_id, difficulty, discrimination, source, calibrated_at)
                values (%s, %s, 1.0, 'seeded', now())
                on conflict (item_id) do nothing
                """,
                (item_id, seeded_b.get(item_id, 0.0)),
            )
        conn.commit()
    log.info(
        "calibrated %d items from data, seeded %d from difficulty_grade",
        len(calibrated_ids), len(all_ids - set(calibrated_ids)) + len(set(skipped_ids) - all_ids),
    )
    return 0


if __name__ == "__main__":
    sys.exit(run())
