# Platform integration (11plusquestions.com)

The glue that deploys the engine into the live platform. The library
itself (`src/adaptive_engine/`) knows nothing about any platform;
everything platform-specific lives in this directory.

## Architecture: scheduled precompute worker

```
Supabase Postgres                      Python worker (this dir)          Next.js app
─────────────────                      ────────────────────────          ───────────
user_answers  ───── read history ────▶ rebuild LearnerState per user
adaptive_item_params ── read ────────▶ EAP ability + CAT queue +
                                       review schedule per user
adaptive_user_state ◀── upsert ─────── (theta, se, next_items JSON)  ──▶ tRPC reads the
                                                                         precomputed queue
                                                                         to serve questions
```

- `worker.py` runs on a schedule (Inngest scheduled function invoking a
  small host, GitHub Actions cron, Railway cron — anything that can run
  Python every few minutes). Each run is stateless: read attempts,
  recompute, upsert; a crashed run just gets redone next tick.
- `calibrate_items.py` runs weekly (or one-off before the experiment):
  fits 2PL item parameters from the full historical response matrix and
  writes `adaptive_item_params`. Parameters are **frozen during the A/B
  experiment** (see `../experiment/PREREGISTRATION.md`).
- `export_experiment_csv.py` dumps the attempts + item CSVs consumed by
  `../experiment/run_analysis.py`.
- A/B arms come from `adaptive_engine.experiment.assign_arm(user_id)` —
  a pure SHA-256 hash, so the TypeScript side can compute the identical
  assignment (same hash, same bucketing) without a network call; the
  worker also writes each user's arm into `adaptive_user_state` so the
  app can simply read it.

App-side behaviour (the only platform change needed):

- **treatment** users: serve the next question from
  `adaptive_user_state.next_items`, falling back to the existing fixed
  ordering if the queue is empty/stale.
- **control** users: existing fixed-syllabus ordering, unchanged.
- All answers keep flowing into `user_answers` exactly as today — the
  worker needs nothing else.

## Setup

1. `psql < migrations/001_adaptive_tables.sql` (or run it in the
   Supabase SQL editor).
2. Map your column names: the worker reads its queries from the
   `SCHEMA` dict at the top of `worker.py` — adjust table/column names
   there to match the platform schema (defaults follow the 11plus
   `user_answers` layout).
3. Environment: `DATABASE_URL` (the Supabase Postgres connection
   string; use the pooled connection for serverless hosts).
4. Calibrate once: `python integration/calibrate_items.py`.
5. Schedule `python integration/worker.py` every 5–15 minutes.

## Dependencies

`pip install adaptive-engine psycopg[binary] pandas`
