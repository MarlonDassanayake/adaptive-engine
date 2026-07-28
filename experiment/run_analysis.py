"""A/B experiment analysis runner.

Computes the pre-registered learning-gain comparison (see
``PREREGISTRATION.md`` in this directory) from an attempts CSV export.

Usage::

    python experiment/run_analysis.py attempts.csv items.csv [--start 2026-08-01]

``attempts.csv`` columns:  user_id, item_id, correct (0/1), timestamp (ISO or epoch seconds)
``items.csv`` columns:     item_id, difficulty, discrimination

Arms are derived from ``user_id`` with the same stable hash the platform
uses, so the analysis needs no arm column and cannot disagree with the
serving assignment. In production the integration layer exports these
CSVs straight from Postgres (see ``integration/``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

from adaptive_engine import Item, ItemBank, Response
from adaptive_engine.experiment import assign_arm, compare_arms, learning_gain

EXPERIMENT = "adaptive-vs-fixed"


def load_bank(items_csv: Path) -> ItemBank:
    items = pd.read_csv(items_csv)
    return ItemBank(
        Item(
            id=str(row.item_id),
            difficulty=float(row.difficulty),
            discrimination=float(getattr(row, "discrimination", 1.0)),
        )
        for row in items.itertuples()
    )


def load_responses(attempts_csv: Path, start: str | None) -> dict[str, list[Response]]:
    df = pd.read_csv(attempts_csv)
    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="mixed")
    if ts.isna().any():  # maybe epoch seconds
        ts = pd.to_datetime(df["timestamp"], unit="s", utc=True, errors="coerce")
    df = df.assign(parsed_ts=ts).dropna(subset=["parsed_ts"])
    if start:
        df = df[df["parsed_ts"] >= pd.Timestamp(start, tz="UTC")]
    by_user: dict[str, list[Response]] = defaultdict(list)
    for row in df.itertuples():
        by_user[str(row.user_id)].append(
            Response(
                item_id=str(row.item_id),
                correct=bool(int(row.correct)),
                timestamp=row.parsed_ts.timestamp(),
            )
        )
    return by_user


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("attempts_csv", type=Path)
    ap.add_argument("items_csv", type=Path)
    ap.add_argument("--start", default=None, help="experiment start date (ISO)")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    bank = load_bank(args.items_csv)
    by_user = load_responses(args.attempts_csv, args.start)
    print(f"Loaded {sum(len(v) for v in by_user.values())} attempts "
          f"from {len(by_user)} users; item bank: {len(bank)} items.\n")

    gains: dict[str, list[float]] = {"treatment": [], "control": []}
    ineligible = 0
    for user_id, responses in by_user.items():
        gain = learning_gain(responses, bank)
        if gain is None:
            ineligible += 1
            continue
        gains[assign_arm(user_id, EXPERIMENT)].append(gain)

    print(f"Eligible users (>= 16 scoreable answers): "
          f"treatment={len(gains['treatment'])}, control={len(gains['control'])} "
          f"({ineligible} ineligible)\n")

    if len(gains["treatment"]) < 2 or len(gains["control"]) < 2:
        print("Not enough eligible users per arm to run the comparison yet.")
        return 1

    result = compare_arms(gains["treatment"], gains["control"])
    print("Pre-registered learning-gain comparison (theta per 20 questions):")
    print(result.summary())

    if len(gains["treatment"]) < 8 or len(gains["control"]) < 8:
        print(
            "\nNOTE (pre-registered): fewer than 8 eligible users in an arm — "
            "this result is underpowered and must be described as directional "
            "evidence only; lean on the simulation efficiency figure."
        )

    if args.json_out:
        args.json_out.write_text(json.dumps({
            "n_treatment": result.n_treatment,
            "n_control": result.n_control,
            "mean_treatment": result.mean_treatment,
            "mean_control": result.mean_control,
            "diff": result.diff,
            "diff_ci95": result.diff_ci95,
            "pct_improvement": result.pct_improvement,
            "pct_improvement_ci95": result.pct_improvement_ci95,
            "cohens_d": result.cohens_d,
            "p_value": result.p_value,
        }, indent=2))
        print(f"\nSaved JSON to {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
