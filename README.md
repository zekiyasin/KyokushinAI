# KyokushinAI

Can a tournament draw be chosen so that the matches people most want to watch actually happen?

This project models how much spectators would enjoy each possible match-up between eight
kyokushin karate athletes, and searches for the single-elimination bracket that maximises that
enjoyment over the whole tournament.

It began as a university course notebook. That notebook ran end to end and reported good-looking
numbers, but on review it was not measuring what it claimed to. This repository is the rebuild:
the same question, done so that every reported result can be traced and defended.

**Status: work in progress.** The data pipeline is in place. The model, the bracket search and
the reinforcement-learning agent are not rebuilt yet, so there are no results to report here yet.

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

## Plan

1. **Honest enjoyment model** — train on the real ratings, evaluate with leave-one-athlete-out
   and leave-one-pair-out splits, always against a baseline; measure inter-rater agreement as the
   noise ceiling.
2. **One objective, exact search** — expected total enjoyment of a bracket under a win-probability
   model, computed exactly on the tree; exhaustive search gives the true optimum for eight
   athletes; local search for 16–64 synthetic athletes.
3. **Reinforcement learning, benchmarked** — a masked-action agent compared with local search and
   random draws under equal budgets, and against the known optimum at eight athletes. Whichever
   way it comes out is what gets reported.

Task list and open decisions (in Turkish): [plans/duzeltme/README.md](plans/duzeltme/README.md).

## Running

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run ruff check . && uv run pytest
```

## Repository conventions

Rules for contributors and AI agents are in [AGENTS.md](AGENTS.md) (Turkish). The central one:
every number that appears in this README or the docs must be backed by an entry in
[docs/deney-gunlugu.md](docs/deney-gunlugu.md) with the command, seed and commit that produced it.
