-- Adaptive engine integration tables.
-- Run once (Supabase SQL editor or psql). Idempotent.

-- Calibrated IRT parameters per question. Written by calibrate_items.py,
-- read by worker.py and export_experiment_csv.py. Frozen during the A/B
-- experiment so both arms are scored identically.
create table if not exists adaptive_item_params (
    item_id        text primary key,
    difficulty     double precision not null,
    discrimination double precision not null default 1.0,
    -- 'em' = fitted from response data; 'seeded' = a prior (e.g. mapped from
    -- an editorial difficulty rating) until the item has enough attempts.
    source         text not null default 'seeded' check (source in ('em', 'seeded')),
    calibrated_at  timestamptz not null default now()
);

-- NOTE: this is the generic template. The platform's actual migration
-- (with UUID keys and FKs to its own tables) lives in the platform repo:
-- supabase/migrations/20260728193420_adaptive_engine.sql

-- Precomputed per-user adaptive state. Written by worker.py, read by the
-- app's tRPC layer when serving the next question to treatment users.
create table if not exists adaptive_user_state (
    user_id         text primary key,
    arm             text not null check (arm in ('treatment', 'control')),
    theta           double precision not null,
    theta_se        double precision not null,
    n_responses     integer not null,
    next_items      jsonb not null default '[]',   -- ordered item_id queue
    review_schedule jsonb not null default '{}',   -- item_id -> epoch seconds due
    updated_at      timestamptz not null default now()
);

-- The app reads this table with the user's own id; row-level security
-- keeps users from reading each other's state (service role bypasses
-- RLS for the worker).
alter table adaptive_user_state enable row level security;
drop policy if exists "users read own adaptive state" on adaptive_user_state;
create policy "users read own adaptive state"
    on adaptive_user_state for select
    using (auth.uid()::text = user_id);
