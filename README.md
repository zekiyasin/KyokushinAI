# KyokushinAI

Can a tournament draw be chosen so that the matches spectators most enjoy watching actually happen?

This project models expected spectator enjoyment for match-ups between kyokushin karate athletes
and searches for single-elimination brackets (with optional first-round byes and seeding/club
constraints) that maximise expected total enjoyment over the tournament.

It began as a university course notebook. That notebook ran end to end and reported good-looking
numbers, but on review it was not measuring what it claimed to. This repository is the rebuild:
the same question, done so that every reported result can be traced and defended.

**Status:** Phases 0–3 (clean pipeline, enjoyment models, exact/local bracket search, bye-aware
fixture scoring & recommendation, and masked RL benchmarking) are complete and tested. Phase 4
(Space of Tournament integration) lives in a separate repository. All numbers below are backed by
[docs/deney-gunlugu.md](docs/deney-gunlugu.md).

## Key findings so far (and limits)

- **Proxy metric, no spectator headcounts:** The dataset contains 1–5 survey enjoyment ratings, not
  attendance or ticket counts (`D-1`..`D-10`). Expected enjoyment is used as a proxy for spectator
  interest; the package never predicts spectator headcounts.
- **Inter-rater reliability (`D-1`):** Individual survey responses have low agreement
  (`ICC(2,1) = 0.2579`, `Krippendorff alpha = 0.2474`), while the 45-response panel mean per pair
  is reliable (`ICC(3,k) = 0.9579`).
- **Enjoyment prediction (`D-3`, `D-5`):** On leave-one-athlete-out (`8` folds) and
  leave-one-pair-out (`28` folds), `ridge/all` achieves `MAE 0.200531` and `0.147590` vs. the
  `athlete_mean` baseline (`0.457128` and `0.313069`). On `respondent_grouped` splits, no feature
  model clearly beats the `pair_mean` baseline (`0.315512`): side attributes do not beat
  memorising pair means when predicting new respondents on the same pairs.
- **Exact search & stability at `N = 8` (`D-6`, `D-7`):** Under the assumed logistic win model
  (`k = 2`, equal round weights), the best of all `315` brackets scores `28.154561` vs. random
  draw mean `27.265442` (`+0.889119` across 7 matches, ~`+0.13` per match). Under respondent
  cluster bootstrap (`2000` replicates), the full-data optimum stays #1 in `0.4325` of replicates
  and changes when `k < 1.5`.
- **Larger brackets (`D-9`, `D-10`):** On synthetic instances (`N = 16, 32, 64`), `hill_climb`
  beats equal-budget `random_search` in `25/25` runs in every cell; `simulated_annealing` with its
  untuned schedule does not beat `hill_climb`. Any `N >= 2` is now supported via indistinguishable
  first-round `BYE` slots (`30` brackets for `N=5`, `135` for `N=6`), with top seeds receiving
  byes first when seeding is provided.
- **Masked RL vs. local search (`D-11`, `D-12`):** `BracketEnv` with dead-end-free action masking,
  PyTorch masked Double-DQN (`masked_dqn`), and `sb3-contrib` `MaskablePPO` (`maskable_ppo`) run
  with zero invalid actions and match the `N = 8` optimum at budget `500` (`9/10` and `10/10`
  best-seen). On synthetic `N = 16` and `N = 32` (`rho = 0.7` and `0.0`, `5` independent instances,
  budget `2,000`), both RL agents beat `random_search` (`+3.70..+6.08` vs. `+2.92..+4.38`),
  confirming they learn beyond random draws, **but lose to `hill_climb` in `0/5` wins in every
  cell** (e.g., `N = 32, rho = 0.7`: `masked_dqn` `118.8810`, `maskable_ppo` `119.8842`,
  `hill_climb` `123.3873`). At equal wall-clock time (`5.55 s` at `N = 32`), `hill_climb`
  evaluates `102,529.8` brackets (`124.3432`) while `masked_dqn` completes `2,000` (`118.8810`).
  For this problem, exhaustive search (`N <= 8`) and restart hill climbing (`N > 8`) are the
  practical solvers.

## Data

Collected in November 2024 with survey forms, published here in pseudonymised form
(`data/anon/`):

| File | Rows | What it holds |
|---|---|---|
| `ratings.csv` | 1,260 | 45 survey responses × 28 match-ups, each rated 1–5 for expected spectator enjoyment |
| `attributes.csv` | 80 | 8 athletes × 10 raters, six attributes scored 1–5 (condition, power, endurance, technique, combination, flexibility) |
| `results.csv` | 18 | competition placings 2022–2024 (rank, weight class, age category) |

Athletes are `A1`–`A8`, survey respondents `R01`–`R42`, attribute raters `E01`–`E10`. Names and
timestamps were removed by `kyokushinai.anonymize`; the raw files are not in this repository.
The 45 responses come from 42 distinct respondent ids — two ids answered more than once.

This is pseudonymisation, not anonymisation: the results table could identify an athlete to
someone who knows the competitions.

## What was wrong with the original notebook

- The enjoyment model was trained on a target that was itself the output of another model (a
  linear fit over survey row order), not on the survey ratings.
- Its headline score came from a single six-row test split.
- The "optimal fixture" search kept the first-round pairings fixed and searched over match
  winners, so it never compared different draws.
- The DQN agent chose from a fixed set of 28 actions while the set of valid pairings shrank each
  step, with no action masking, so episodes ended on invalid actions.
- With eight athletes there are only 315 distinct brackets; exhaustive search is enough at that
  size, and reinforcement learning cannot be meaningfully evaluated on it.

Details (in Turkish): [docs/mevcut-durum.md](docs/mevcut-durum.md).

## Running

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check . && uv run pytest
```

Score a fixture or recommend the highest-enjoyment draw (with optional byes, seeds, and club
separation):

```bash
uv run python -m kyokushinai.recommend recommend
uv run python -m kyokushinai.recommend recommend --athletes A1,A2,A3,A4,A5,A6 --seeds A1,A2
uv run python -m kyokushinai.recommend score --bracket "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))"
```

Launch the interactive Bracket Studio & Experiment Showcase in your browser:

```bash
uv run python -m kyokushinai.ui --open
```

For new participants not in `A1`–`A8`, pass `--participants participants.csv` (uses `ridge/all` if
weight and results are given, otherwise `ridge/overall`). All experiment commands are in
[docs/runbook.md](docs/runbook.md) and the plan is in
[plans/_arsiv/duzeltme/README.md](plans/_arsiv/duzeltme/README.md).

## Repository conventions

Rules for contributors and AI agents are in [AGENTS.md](AGENTS.md) (Turkish). The central one:
every number that appears in this README or the docs must be backed by an entry in
[docs/deney-gunlugu.md](docs/deney-gunlugu.md) with the command, seed and commit that produced it.
