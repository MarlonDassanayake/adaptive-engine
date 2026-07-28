# adaptive-engine

Adaptive learning engine as a standalone Python library: IRT ability
estimation, adaptive item selection (CAT), and spaced-repetition review
scheduling. It works on any item bank - the engine only ever sees item
ids, IRT parameters and optional tags, so the same code can drive maths
questions, vocabulary flashcards, or anything else you can score as
correct/incorrect.

I built it to power question selection on
[11plusquestions.com](https://11plusquestions.com), my 11-plus exam prep
platform, but the library itself has no dependency on it (or on anything
except NumPy). `examples/vocabulary_demo.py` runs the identical library
on a vocabulary bank to make that concrete. Platform-specific code lives
separately in `integration/`.

## Setup

```
pip install -e .            # library (NumPy is the only dependency)
pip install -e ".[dev]"     # + pytest, pandas
pytest
```

## Usage

```python
from adaptive_engine import AdaptiveEngine, Item, ItemBank, LearnerState, Response

bank = ItemBank([
    Item("q1", difficulty=-0.8),                    # easy
    Item("q2", difficulty=0.0, discrimination=1.4), # medium, discriminates sharply
    Item("q3", difficulty=1.1, tags=("algebra",)),  # hard
])
engine = AdaptiveEngine(bank)

state = LearnerState()                 # new learner: theta 0.0 +/- 1.0
item = engine.next_item(state)         # most informative item for them
state = engine.record_response(
    state, Response(item.id, correct=True, timestamp=1_755_000_000.0)
)
print(state.ability, state.ability_se) # updated estimate + uncertainty

engine.next_items(state, n=10)         # precompute a queue (for a batch worker)
engine.review_queue(state, now=...)    # spaced repetition: what's due
state.to_dict()                        # JSON-safe, persist anywhere
```

The engine holds no learner state internally: every call takes a
`LearnerState` in and returns results (or a new state) back. That makes
it easy to run inside a web handler, a scheduled worker, or a notebook,
with state persisted wherever you like.

## How it works

**Ability estimation.** Responses follow the two-parameter logistic
(2PL) IRT model: a learner with ability θ answers an item with
difficulty *b* and discrimination *a* correctly with probability

> P(correct | θ) = 1 / (1 + e^(−a(θ−b)))

Setting a = 1 everywhere gives the 1PL (Rasch) model. Ability is
estimated by EAP (expected a posteriori): the posterior mean of θ under
a N(0,1) prior, computed by quadrature. I used EAP rather than maximum
likelihood because the MLE diverges on all-correct/all-wrong response
patterns, and the posterior SD gives a usable uncertainty estimate
(`ability_se`) for free.

**Item selection.** The next item maximises Fisher information at the
current θ estimate, I(θ) = a²p(1−p), i.e. the item expected to shrink
uncertainty fastest - for the 2PL that means difficulty close to
current ability. Two practical additions: randomesque exposure control
(pick uniformly among the top-k informative items, so sessions vary and
no single item gets hammered - Kingsbury & Zara 1989), and optional
content balancing against a `tag -> proportion` blueprint.

**Spaced repetition.** Each seen item has a memory half-life; predicted
recall decays as 2^(−Δt/h). A correct review multiplies the half-life
(spacing effect), a failure shrinks it. Items whose predicted recall
drops below a threshold become due, and `next_item` interleaves due
reviews with new material.

**Item calibration.** `adaptive_engine.irt.calibrate` fits item
parameters from a (learners × items) response matrix, missing entries
allowed, using marginal maximum likelihood via the Bock-Aitkin EM
algorithm - the same estimator standard IRT software uses. Estimated
abilities come out as a by-product.

## Validation (simulation)

Since synthetic learners have *known* abilities, correctness is
directly checkable. `python studies/simulation_study.py` reproduces
everything below (seeded); outputs are saved in `studies/results/`.

Ability recovery - 300 learners × 40 adaptively-selected items from a
500-item 2PL bank:

| metric | value |
|---|---|
| corr(true θ, estimated θ) | 0.978 |
| RMSE | 0.225 |
| mean reported SE | 0.216 |

(The reported SE matching the RMSE means the uncertainty estimates are
well calibrated, not just the point estimates.)

Efficiency - items needed to reach a target precision, adaptive vs the
same bank in fixed order (paired, n = 200 simulated learners):

| target precision | adaptive | fixed order | fewer items |
|---|---|---|---|
| SE ≤ 0.40 | 8.4 | 23.7 | 64% |
| SE ≤ 0.35 | 11.6 | 34.0 | 66% |
| SE ≤ 0.30 | 17.8 | 49.0 | 64% |

Calibration recovery - 800 learners × 40 items at 60% response density:
corr(true, estimated difficulty) = 0.991, RMSE 0.19; discrimination
corr = 0.88.

## Deployment and A/B experiment

`integration/` contains the 11plusquestions.com glue: a scheduled
worker that rebuilds each user's state from the platform's Postgres
attempt log and writes back their ability, next-question queue and
review schedule for the app to serve, plus a weekly calibration job and
the SQL migration.

`experiment/` contains the A/B test comparing the engine against the
platform's existing fixed-syllabus ordering. The learning-gain metric
was pre-registered before any data collection
(`experiment/PREREGISTRATION.md`); arms are assigned by a stable hash
of the user id; the analysis reports the effect with a bootstrap 95%
CI, Cohen's d and sample sizes. The user base is small (a few dozen
active users), so the pre-registration commits to reporting the result
as directional evidence with its CI - the simulation numbers above are
the sample-size-independent evidence that the engine works.

Status: integration layer built; platform deployment in progress. The
live result will be added here verbatim from
`experiment/run_analysis.py` when the experiment window closes.

## Layout

```
src/adaptive_engine/     the library
tests/                   unit + simulation-recovery tests
examples/                vocabulary_demo.py (second domain, same library)
studies/                 simulation study + saved results
experiment/              pre-registration + A/B analysis
integration/             platform worker, calibration job, SQL migration
```

MIT licence.
