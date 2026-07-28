# Pre-registration: adaptive engine vs fixed syllabus (11plusquestions.com)

**Status:** registered before any live experiment data was collected or
analysed. This document is fixed; if anything here must change after
data collection starts, the change and its reason will be recorded in
the "Amendments" section below rather than silently edited.

## Experiment

- **Platform:** 11plusquestions.com (live users).
- **Unit of randomisation:** user account.
- **Assignment:** deterministic hash — `adaptive_engine.experiment.assign_arm(user_id, experiment="adaptive-vs-fixed")`, SHA-256 based, 50/50, stable across sessions and deploys.
- **Control:** the platform's existing fixed-syllabus question ordering.
- **Treatment:** question order served by the adaptive engine (IRT ability estimation + maximum-information CAT selection + spaced-repetition review interleaving).
- Item parameters used for scoring are calibrated once from pre-experiment historical attempts (`adaptive_engine.irt.calibrate`, 2PL) and **frozen for the duration of the experiment**, so both arms are scored on identical item parameters.

## Primary metric (the CV's "[X]% improvement in learning gain")

**Per-user learning gain** = ability growth per 20 questions answered:

1. Take the user's chronologically ordered, scoreable experiment answers
   (answers to items with calibrated parameters, made after the
   experiment start date).
2. `theta_start` = EAP ability estimate over their **first 8** answers;
   `theta_end` = EAP over their **last 8** answers.
3. `gain = (theta_end − theta_start) × 20 / (n − 8)` where `n` is their
   total scoreable answers (the denominator is the number of questions
   between the two window midpoints).

**Eligibility:** users with ≥ 16 scoreable experiment answers. Users are
analysed in the arm they were assigned (intention-to-treat); no
exclusions based on outcomes.

**Comparison:** mean per-user gain, treatment vs control
(`adaptive_engine.experiment.compare_arms`):

- primary report: **absolute difference** in mean gain with a 10,000-resample
  bootstrap 95% CI, Cohen's d, and Welch's t-test p-value;
- the **percentage improvement** `[X] = 100 × (mean_T − mean_C) / mean_C`
  is reported **only if the control mean gain is positive** (a ratio to a
  zero/negative baseline is meaningless); its CI is the bootstrap
  percentile CI.

**Why ability, not raw accuracy:** the adaptive arm deliberately serves
questions near each learner's level, which pins accuracy near a
constant regardless of learning; raw accuracy is therefore confounded
by item difficulty. EAP ability estimates are difficulty-adjusted by
construction and comparable across arms.

## Secondary / descriptive outcomes (reported, not the headline)

- Questions answered per user per week (engagement).
- Mean ability-estimate SE at equal question counts (measurement efficiency).
- Review-question share in treatment (scheduler behaviour check).

## Honesty constraints (fixed in advance)

- Sample size is small (the platform has a few dozen active users), so
  the result will be reported as **directional evidence with its CI and
  sample sizes**, never as a significant effect unless the statistics
  actually support that.
- No post-hoc metric changes, no subgroup mining, no early stopping on
  a favourable number. The analysis script is
  `experiment/run_analysis.py`; whatever it prints is the result.
- If fewer than 8 eligible users per arm accrue, the live A/B is
  reported as underpowered and the CV claim falls back to the
  simulation efficiency figure only.

## Amendments

*(none)*
