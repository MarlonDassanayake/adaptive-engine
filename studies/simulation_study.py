"""Simulation study: the engine's sample-independent validation.

Run with  ``python studies/simulation_study.py``  from the repo root.

Three experiments, all on synthetic learners whose true abilities are
known (so correctness is checkable by construction):

1. **Ability recovery** — can the EAP estimator recover known thetas
   from adaptively-selected responses?
2. **Adaptive efficiency** — how many items does adaptive (CAT)
   selection need to reach a target ability-estimate precision,
   versus presenting the same bank in a fixed order? (The headline
   "N% fewer items" figure.)
3. **Calibration recovery** — does the Bock–Aitkin EM calibrator
   recover known item parameters from a response matrix?

Results are printed and saved to ``studies/results/simulation_results.json``
(plus PNG figures if matplotlib is installed). Everything is seeded, so
the study is exactly reproducible.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaptive_engine.irt import calibrate, probability
from adaptive_engine.simulation import (
    ability_recovery,
    efficiency_experiment,
    make_synthetic_bank,
)

RESULTS_DIR = Path(__file__).parent / "results"
SEED = 2026

BANK_SIZE = 500
N_LEARNERS_RECOVERY = 300
N_ITEMS_EACH = 40
N_LEARNERS_EFFICIENCY = 200
TARGET_SES = (0.40, 0.35, 0.30)
MAX_ITEMS = 200


def run_ability_recovery(bank):
    print("\n=== 1. Ability recovery (adaptive administration) ===")
    result = ability_recovery(
        bank,
        n_learners=N_LEARNERS_RECOVERY,
        n_items_each=N_ITEMS_EACH,
        seed=SEED,
    )
    print(f"  learners: {N_LEARNERS_RECOVERY}, items each: {N_ITEMS_EACH}")
    print(f"  correlation(true theta, estimated theta) = {result.correlation:.3f}")
    print(f"  RMSE = {result.rmse:.3f}   mean reported SE = {result.mean_se:.3f}")
    return {
        "n_learners": N_LEARNERS_RECOVERY,
        "n_items_each": N_ITEMS_EACH,
        "correlation": round(result.correlation, 4),
        "rmse": round(result.rmse, 4),
        "mean_reported_se": round(result.mean_se, 4),
    }, result


def run_efficiency(bank):
    print("\n=== 2. Adaptive vs fixed-order efficiency ===")
    out = []
    for target_se in TARGET_SES:
        r = efficiency_experiment(
            bank,
            n_learners=N_LEARNERS_EFFICIENCY,
            target_se=target_se,
            max_items=MAX_ITEMS,
            seed=SEED,
        )
        print(
            f"  target SE {target_se:.2f}: adaptive {r.mean_adaptive:5.1f} items, "
            f"fixed {r.mean_fixed:5.1f} items  ->  "
            f"{r.pct_fewer_items:.1f}% fewer items  (paired n={r.n_learners})"
        )
        out.append(
            {
                "target_se": target_se,
                "mean_items_adaptive": round(r.mean_adaptive, 2),
                "mean_items_fixed": round(r.mean_fixed, 2),
                "pct_fewer_items": round(r.pct_fewer_items, 2),
                "n_learners_paired": r.n_learners,
            }
        )
    return out


def run_calibration_recovery():
    print("\n=== 3. Item-calibration recovery (Bock–Aitkin EM) ===")
    rng = np.random.default_rng(SEED)
    n_learners, n_items = 800, 40
    theta = rng.normal(0, 1, n_learners)
    b_true = rng.uniform(-2.5, 2.5, n_items)
    a_true = np.exp(rng.normal(0, 0.25, n_items))
    p = probability(theta[:, None], b_true[None, :], a_true[None, :])
    resp = (rng.random((n_learners, n_items)) < p).astype(float)
    # Realistic sparsity: each learner answered ~60% of the bank.
    resp[rng.random(resp.shape) > 0.6] = np.nan

    b_est, a_est, theta_est = calibrate(resp, model="2PL")
    corr_b = float(np.corrcoef(b_true, b_est)[0, 1])
    corr_a = float(np.corrcoef(a_true, a_est)[0, 1])
    corr_t = float(np.corrcoef(theta, theta_est)[0, 1])
    rmse_b = float(np.sqrt(np.mean((b_true - b_est) ** 2)))
    print(f"  learners: {n_learners}, items: {n_items}, ~60% response density")
    print(f"  correlation(true b, estimated b) = {corr_b:.3f}   RMSE(b) = {rmse_b:.3f}")
    print(f"  correlation(true a, estimated a) = {corr_a:.3f}")
    print(f"  correlation(true theta, estimated theta) = {corr_t:.3f}")
    return {
        "n_learners": n_learners,
        "n_items": n_items,
        "response_density": 0.6,
        "correlation_difficulty": round(corr_b, 4),
        "rmse_difficulty": round(rmse_b, 4),
        "correlation_discrimination": round(corr_a, 4),
        "correlation_theta": round(corr_t, 4),
    }


def maybe_plot(recovery_result, efficiency_rows):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n(matplotlib not installed - skipping figures)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    ax = axes[0]
    ax.scatter(
        recovery_result.theta_true, recovery_result.theta_est, s=14, alpha=0.6,
        color="#2563eb", edgecolors="none",
    )
    lim = (-3.2, 3.2)
    ax.plot(lim, lim, color="#9ca3af", lw=1, ls="--", zorder=0)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("True ability (theta)")
    ax.set_ylabel("Estimated ability (EAP)")
    ax.set_title(
        f"Ability recovery: r = {recovery_result.correlation:.3f}, "
        f"RMSE = {recovery_result.rmse:.2f}"
    )

    ax = axes[1]
    targets = [row["target_se"] for row in efficiency_rows]
    xs = np.arange(len(targets))
    width = 0.38
    ax.bar(xs - width / 2, [r["mean_items_adaptive"] for r in efficiency_rows],
           width, label="Adaptive (CAT)", color="#2563eb")
    ax.bar(xs + width / 2, [r["mean_items_fixed"] for r in efficiency_rows],
           width, label="Fixed order", color="#9ca3af")
    for x, row in zip(xs, efficiency_rows):
        ax.text(x, max(row["mean_items_adaptive"], row["mean_items_fixed"]) + 2,
                f"-{row['pct_fewer_items']:.0f}%", ha="center", fontsize=10,
                fontweight="bold", color="#111827")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"SE ≤ {t:.2f}" for t in targets])
    ax.set_ylabel("Mean items to reach target precision")
    ax.set_title("Items needed: adaptive vs fixed order")
    ax.legend(frameon=False)

    fig.tight_layout()
    out = RESULTS_DIR / "simulation_study.png"
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Simulation study  (seed={SEED}, bank={BANK_SIZE} 2PL items)")

    bank = make_synthetic_bank(BANK_SIZE, seed=SEED)
    recovery_json, recovery_result = run_ability_recovery(bank)
    efficiency_rows = run_efficiency(bank)
    calibration_json = run_calibration_recovery()

    results = {
        "seed": SEED,
        "bank_size": BANK_SIZE,
        "ability_recovery": recovery_json,
        "efficiency": efficiency_rows,
        "calibration_recovery": calibration_json,
    }
    out = RESULTS_DIR / "simulation_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {out}")

    maybe_plot(recovery_result, efficiency_rows)

    best = max(efficiency_rows, key=lambda r: r["pct_fewer_items"])
    print(
        f"\nSummary: adaptive selection reached SE <= {best['target_se']:.2f} in "
        f"{best['pct_fewer_items']:.1f}% fewer items than fixed-order presentation "
        f"(paired n={best['n_learners_paired']} simulated learners)."
    )


if __name__ == "__main__":
    main()
