"""Export the attempts + item-parameter CSVs consumed by the A/B
analysis (``experiment/run_analysis.py``).

Usage::

    DATABASE_URL=... python integration/export_experiment_csv.py out_dir/

Produces ``out_dir/attempts.csv`` (user_id, item_id, correct, timestamp)
and ``out_dir/items.csv`` (item_id, difficulty, discrimination). Then::

    python experiment/run_analysis.py out_dir/attempts.csv out_dir/items.csv \
        --start <experiment start date>
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import psycopg

from worker import SCHEMA


def run(out_dir: Path) -> int:
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        print("DATABASE_URL is not set", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    s = SCHEMA

    with psycopg.connect(dsn) as conn:
        with open(out_dir / "attempts.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "item_id", "correct", "timestamp"])
            for row in conn.execute(
                f"""
                select {s['attempts_user_col']}, {s['attempts_item_col']},
                       ({s['attempts_correct_col']})::int,
                       extract(epoch from {s['attempts_time_col']})
                from {s['attempts_table']}
                order by {s['attempts_time_col']}
                """
            ):
                w.writerow(row)

        with open(out_dir / "items.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["item_id", "difficulty", "discrimination"])
            for row in conn.execute(
                "select item_id, difficulty, discrimination from adaptive_item_params"
            ):
                w.writerow(row)

    print(f"Exported to {out_dir}/attempts.csv and {out_dir}/items.csv")
    return 0


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("export")))
