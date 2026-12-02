"""THE bracket objective: expected total viewing enjoyment of the matches a bracket produces.

This module is the single definition of the bracket score (AGENTS.md section 6). Exhaustive
search, local search and RL must all call :meth:`Problem.score` (or :meth:`Problem.score_indices`,
the same kernel on integer slots); no solver may compute its own score.

Bracket representation
    A tuple of ``M = 2**m`` slots holding ``N >= 2`` distinct athlete ids and ``M - N``
    indistinguishable ``BYE`` tokens (where ``M = 2**ceil(log2(N))``). Slots (0, 1), (2, 3), ...
    meet in round 1; the winners of consecutive matches meet in the next round, up to the final
    (round ``m``). Byes are allowed only in round 1, bye-vs-bye is forbidden, a real athlete
    advances past a bye with probability 1, and a bye match contributes 0 enjoyment (so exactly
    ``N - 1`` real matches are played).

Symmetry
    Swapping the left and right subtrees at any node gives the same tournament. :func:`canonical`
    removes that symmetry (at every node the subtree holding the smallest id, by natural order
    "A2" < "A10" < "BYE", goes left); there are ``C(M/2, B) * N! / 2**(N-1)`` distinct brackets
    (315 for N=8, 135 for N=6, 30 for N=5, 3 for N=3), produced lazily, once each, by
    :func:`enumerate_brackets`.

Objective (exact, no sampling)
    ``E[a, b]`` is the enjoyment of a match between ``a`` and ``b`` (symmetric) and
    ``W[a, b] = p(a beats b)`` with ``W + W.T == 1`` (an assumption, see
    :mod:`kyokushinai.winprob`). For each node, with ``P_L`` / ``P_R`` the probabilities that an
    athlete wins the left / right subtree, the node's match contributes
    ``sum_a sum_b P_L(a) P_R(b) E[a, b]`` and the winner distribution passed upward is
    ``P_L(a) * sum_b P_R(b) W[a, b]`` (and symmetrically for the right side). The score is the
    round-weighted sum of these expected match values; with all weights 1 (plan K-8 main
    analysis) it is the expected total enjoyment of the ``N - 1`` matches played. Cost is
    O(N^2) per call. The score is linear in ``E`` for a fixed ``W``.

    Only the first round is free of the win assumption. From round 2 on, who meets whom depends
    on ``W``; for the real athletes ``W`` comes from subjectively rated strength that is itself
    related to how enjoyable an athlete's matches were rated, so larger ``k`` raises every
    bracket's score (a random bracket's too) and shapes which bracket is optimal. Scores under
    different ``k`` are not comparable; ``k = 0`` uses no strength information
    (see :mod:`kyokushinai.winprob`).

Constraints (plan K-9)
    Seeding and same-group separation are a separate feasibility filter (:func:`violations`,
    :func:`is_feasible`); they never change the score (no penalty). The real eight athletes have
    no clubs or official seeds, so the real analysis is unconstrained; the mechanism is tested on
    synthetic labels only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from kyokushinai.data import ATHLETES, load_ratings, pair_summary
from kyokushinai.winprob import K_MAIN, real_strength, win_matrix

BYE: str = "BYE"
_DIGITS = re.compile(r"(\d+)")
_TOL = 1e-9


# --------------------------------------------------------------------------- bracket structure


def _sort_key(athlete: str) -> tuple:
    """Natural order ("A2" < "A10" < "BYE"); the raw string breaks ties so the order is total."""
    if athlete == BYE:
        return (1, (), BYE)
    parts = _DIGITS.split(athlete)
    return (0, tuple(int(p) if i % 2 else p for i, p in enumerate(parts)), athlete)


def _n_rounds(n: int) -> int:
    if n < 2 or n & (n - 1):
        raise ValueError(f"slot count must be a power of two >= 2, got {n}")
    return n.bit_length() - 1


def bracket_size(n: int) -> int:
    """Smallest power of two >= ``n`` (for ``n >= 2`` real athletes)."""
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 2:
        raise ValueError(f"number of athletes must be an int >= 2, got {n!r}")
    return 1 << (int(n) - 1).bit_length()


def n_byes(n: int) -> int:
    """Number of first-round byes needed for ``n >= 2`` athletes."""
    return bracket_size(n) - int(n)


def _validate_athletes(athletes: Sequence[str]) -> tuple[str, ...]:
    out = tuple(athletes)
    if len(out) < 2:
        raise ValueError(f"need at least 2 athletes, got {len(out)}")
    for athlete in out:
        if not isinstance(athlete, str):
            raise ValueError(f"athlete ids must be strings, got {athlete!r}")
        if athlete == BYE:
            raise ValueError(f"{BYE!r} is reserved for byes and cannot be an athlete id")
    if len(set(out)) != len(out):
        dup = sorted({a for a in out if out.count(a) > 1}, key=_sort_key)
        raise ValueError(f"athletes list repeats ids: {dup}")
    return out


def _validate(bracket: Sequence[str]) -> tuple[str, ...]:
    out = tuple(bracket)
    m = len(out)
    _n_rounds(m)
    for athlete in out:
        if not isinstance(athlete, str):
            raise ValueError(f"athlete ids must be strings, got {athlete!r}")
    real = [a for a in out if a != BYE]
    if len(set(real)) != len(real):
        dup = sorted({a for a in real if real.count(a) > 1}, key=_sort_key)
        raise ValueError(f"bracket repeats athlete ids: {dup}")
    if len(real) < 2 or bracket_size(len(real)) != m:
        raise ValueError(
            f"bracket with {len(real)} real athletes must have {bracket_size(max(2, len(real)))} "
            f"slots, got {m}"
        )
    for i in range(0, m, 2):
        if out[i] == BYE and out[i + 1] == BYE:
            raise ValueError("first-round bye-vs-bye match is not allowed")
    return out


def n_distinct(n: int) -> int:
    """Number of distinct single-elimination brackets for ``n >= 2`` athletes."""
    m = bracket_size(n)
    b = m - int(n)
    return math.comb(m // 2, b) * math.factorial(int(n)) // 2 ** (int(n) - 1)


def canonical(bracket: Sequence[str]) -> tuple[str, ...]:
    """Canonical form: at every node the subtree containing the smaller (natural-order) id is
    on the left. Idempotent; equal for any two brackets that differ by subtree swaps."""

    def rec(seq: tuple[str, ...]) -> tuple[tuple[str, ...], tuple]:
        if len(seq) == 1:
            return seq, _sort_key(seq[0])
        half = len(seq) // 2
        left, left_min = rec(seq[:half])
        right, right_min = rec(seq[half:])
        if right_min < left_min:
            return right + left, right_min
        return left + right, left_min

    return rec(_validate(bracket))[0]


def enumerate_brackets(athletes: Sequence[str]) -> Iterator[tuple[str, ...]]:
    """Lazily yield every distinct bracket of ``athletes`` exactly once, in canonical form.

    ``n_distinct(len(athletes))`` items (3 for N=3/4, 30 for N=5, 135 for N=6, 315 for N=7/8,
    about 6.4e8 for N=16): never materialise this as a list beyond N=8.
    """
    items = tuple(sorted(_validate_athletes(athletes), key=_sort_key))
    n = len(items)
    m = bracket_size(n)
    byes = m - n

    def rec(group: tuple[str, ...], size: int, n_bye: int) -> Iterator[tuple[str, ...]]:
        if size == 2:
            if n_bye == 1:
                yield (group[0], BYE)
            else:
                yield (group[0], group[1])
            return
        half = size // 2
        first, rest = group[0], group[1:]
        max_side = half // 2
        low_b = max(0, n_bye - max_side)
        high_b = min(n_bye, max_side)
        for b_left in range(low_b, high_b + 1):
            b_right = n_bye - b_left
            k_left = half - b_left
            for combo in combinations(rest, k_left - 1):
                chosen = set(combo)
                left = (first, *combo)
                right = tuple(a for a in rest if a not in chosen)
                for left_bracket in rec(left, half, b_left):
                    for right_bracket in rec(right, half, b_right):
                        yield left_bracket + right_bracket

    return rec(items, m, byes)


# --------------------------------------------------------------------------- objective


def doubling_weights(n: int) -> tuple[float, ...]:
    """Round weights ``(1, 2, 4, ...)`` for a bracket of ``n`` athletes."""
    return tuple(float(2**r) for r in range(_n_rounds(bracket_size(n))))


@dataclass(frozen=True)
class MatchNode:
    """Node-level expectations and advancing probabilities inside a tournament bracket."""

    round_index: int
    match_index: int
    is_bye: bool
    expected_enjoyment: float
    weighted_enjoyment: float
    left_probs: tuple[tuple[str, float], ...]
    right_probs: tuple[tuple[str, float], ...]
    advance_probs: tuple[tuple[str, float], ...]


@dataclass(frozen=True, eq=False)
class Problem:
    """Pre-indexed objective. ``enjoyment[i, j]`` / ``win[i, j]`` refer to ``athletes[i]``,
    ``athletes[j]``; ``round_weights[r]`` weights round ``r + 1`` (first round first).

    The arrays are copied, their diagonals set to 0 (never used) and made read-only.
    ``enjoyment`` must be symmetric and ``win + win.T == 1`` off the diagonal (tolerance 1e-9).
    """

    athletes: tuple[str, ...]
    enjoyment: np.ndarray
    win: np.ndarray
    round_weights: tuple[float, ...]
    _index: dict[str, int] = field(init=False, repr=False)
    _n_slots: int = field(init=False, repr=False)
    _e_pad: np.ndarray = field(init=False, repr=False)
    _w_pad: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        athletes = _validate_athletes(self.athletes)
        n = len(athletes)
        m_slots = bracket_size(n)
        m = _n_rounds(m_slots)
        mats = {}
        for name in ("enjoyment", "win"):
            arr = np.array(getattr(self, name), dtype="float64", copy=True)
            if arr.shape != (n, n):
                raise ValueError(f"{name} must have shape {(n, n)}, got {arr.shape}")
            np.fill_diagonal(arr, 0.0)
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} has missing or non-finite off-diagonal values")
            arr.flags.writeable = False
            mats[name] = arr
        e, w = mats["enjoyment"], mats["win"]
        if not np.allclose(e, e.T, rtol=0.0, atol=_TOL):
            raise ValueError("enjoyment must be symmetric")
        off = ~np.eye(n, dtype=bool)
        if ((w < 0) | (w > 1)).any() or not np.allclose((w + w.T)[off], 1.0, rtol=0, atol=_TOL):
            raise ValueError("win must be in [0, 1] with win + win.T == 1 off the diagonal")
        weights = tuple(float(x) for x in self.round_weights)
        if len(weights) != m:
            raise ValueError(f"round_weights needs {m} values for N={n}, got {len(weights)}")
        if not all(math.isfinite(x) and x >= 0 for x in weights):
            raise ValueError(f"round_weights must be finite and >= 0, got {weights}")

        if m_slots == n:
            e_pad, w_pad = e, w
        else:
            e_pad = np.zeros((m_slots, m_slots), dtype="float64")
            e_pad[:n, :n] = e
            e_pad.flags.writeable = False
            w_pad = np.full((m_slots, m_slots), 0.5, dtype="float64")
            w_pad[:n, :n] = w
            w_pad[:n, n:] = 1.0
            w_pad[n:, :n] = 0.0
            np.fill_diagonal(w_pad, 0.0)
            w_pad.flags.writeable = False

        object.__setattr__(self, "athletes", athletes)
        object.__setattr__(self, "enjoyment", e)
        object.__setattr__(self, "win", w)
        object.__setattr__(self, "round_weights", weights)
        object.__setattr__(self, "_index", {a: i for i, a in enumerate(athletes)})
        object.__setattr__(self, "_n_slots", m_slots)
        object.__setattr__(self, "_e_pad", e_pad)
        object.__setattr__(self, "_w_pad", w_pad)

    @property
    def n(self) -> int:
        return len(self.athletes)

    @property
    def n_slots(self) -> int:
        return self._n_slots

    @property
    def n_byes(self) -> int:
        return self._n_slots - len(self.athletes)

    @property
    def n_matches(self) -> int:
        return len(self.athletes) - 1

    @property
    def n_rounds(self) -> int:
        return len(self.round_weights)

    def indices(self, bracket: Sequence[str]) -> np.ndarray:
        """Slot order as integer indices into ``athletes`` (``BYE`` -> ``n .. n_slots-1``)."""
        m = self._n_slots
        if len(bracket) != m:
            raise ValueError(f"bracket must have {m} slots for N={self.n}, got {len(bracket)}")
        order = np.empty(m, dtype=np.intp)
        bye_cursor = self.n
        for slot, athlete in enumerate(bracket):
            if athlete == BYE:
                if bye_cursor >= m:
                    raise ValueError(f"bracket has too many {BYE!r} slots (expected {self.n_byes})")
                order[slot] = bye_cursor
                bye_cursor += 1
            else:
                try:
                    order[slot] = self._index[athlete]
                except KeyError as err:
                    raise ValueError(f"unknown athlete {err.args[0]!r} in bracket") from None
        if bye_cursor != m or np.unique(order).size != m:
            raise ValueError("bracket repeats athlete ids or has wrong number of byes")
        if self.n_byes > 0 and ((order[0::2] >= self.n) & (order[1::2] >= self.n)).any():
            raise ValueError("first-round bye-vs-bye match is not allowed")
        return order

    def bracket_from_indices(self, order: Sequence[int] | np.ndarray) -> tuple[str, ...]:
        """Convert integer slot order back to athlete / ``BYE`` ids."""
        arr = np.asarray(order, dtype=np.intp)
        m = self._n_slots
        if arr.shape != (m,) or np.unique(arr).size != m or arr.min() < 0 or arr.max() >= m:
            raise ValueError(f"order must be a permutation of range({m})")
        if self.n_byes > 0 and ((arr[0::2] >= self.n) & (arr[1::2] >= self.n)).any():
            raise ValueError("first-round bye-vs-bye match is not allowed")
        return tuple(self.athletes[k] if k < self.n else BYE for k in arr)

    def breakdown_indices(self, order: Sequence[int] | np.ndarray) -> tuple[float, ...]:
        """Weighted expected enjoyment per round for an integer slot order (the kernel)."""
        order = np.asarray(order, dtype=np.intp)
        m = self._n_slots
        if order.shape != (m,) or np.unique(order).size != m or order.min() < 0 or order.max() >= m:
            raise ValueError(f"order must be a permutation of range({m})")
        if self.n_byes > 0 and ((order[0::2] >= self.n) & (order[1::2] >= self.n)).any():
            raise ValueError("first-round bye-vs-bye match is not allowed")
        e, w = self._e_pad, self._w_pad
        reach = np.ones(m)  # P(athlete in slot wins its current subtree)
        out = []
        half = 1
        for weight in self.round_weights:
            matches = m // (2 * half)
            slots = order.reshape(matches, 2, half)
            left, right = slots[:, 0, :], slots[:, 1, :]
            p = reach.reshape(matches, 2, half)
            p_left, p_right = p[:, 0, :], p[:, 1, :]
            e_block = e[left[:, :, None], right[:, None, :]]  # (matches, half, half)
            value = np.einsum("ms,mst,mt->", p_left, e_block, p_right)
            out.append(weight * float(value))
            beat_right = np.einsum("mst,mt->ms", w[left[:, :, None], right[:, None, :]], p_right)
            beat_left = np.einsum("mts,ms->mt", w[right[:, :, None], left[:, None, :]], p_left)
            reach = np.stack((p_left * beat_right, p_right * beat_left), axis=1).reshape(m)
            half *= 2
        return tuple(out)

    def score_indices(self, order: Sequence[int] | np.ndarray) -> float:
        """Objective for an integer slot order; identical to :meth:`score`."""
        return float(sum(self.breakdown_indices(order)))

    def breakdown(self, bracket: Sequence[str]) -> tuple[float, ...]:
        """Weighted expected enjoyment contributed by each round; ``sum(...) == score``."""
        return self.breakdown_indices(self.indices(bracket))

    def score(self, bracket: Sequence[str]) -> float:
        """THE objective: round-weighted expected total enjoyment of the bracket's matches."""
        return float(sum(self.breakdown(bracket)))

    def tree_nodes(self, bracket: Sequence[str]) -> tuple[tuple[MatchNode, ...], ...]:
        """Exact per-node expected enjoyment and advancing probabilities for every round."""
        order = self.indices(bracket)
        n = self.n
        m = self._n_slots
        e, w = self._e_pad, self._w_pad
        reach = np.ones(m, dtype="float64")
        rounds: list[tuple[MatchNode, ...]] = []
        half = 1

        def _sorted_probs(
            indices_arr: np.ndarray, probs_arr: np.ndarray
        ) -> tuple[tuple[str, float], ...]:
            items = [
                (self.athletes[int(idx)], float(pr))
                for idx, pr in zip(indices_arr, probs_arr, strict=True)
                if int(idx) < n and pr > 1e-12
            ]
            items.sort(key=lambda kv: (-kv[1], _sort_key(kv[0])))
            return tuple(items)

        for r_idx, weight in enumerate(self.round_weights, start=1):
            matches = m // (2 * half)
            slots = order.reshape(matches, 2, half)
            left, right = slots[:, 0, :], slots[:, 1, :]
            p = reach.reshape(matches, 2, half)
            p_left, p_right = p[:, 0, :], p[:, 1, :]
            e_block = e[left[:, :, None], right[:, None, :]]
            match_values = np.einsum("ms,mst,mt->m", p_left, e_block, p_right)
            beat_right = np.einsum("mst,mt->ms", w[left[:, :, None], right[:, None, :]], p_right)
            beat_left = np.einsum("mts,ms->mt", w[right[:, :, None], left[:, None, :]], p_left)
            adv_left = p_left * beat_right
            adv_right = p_right * beat_left

            nodes: list[MatchNode] = []
            for m_idx in range(matches):
                is_bye = r_idx == 1 and (
                    int(left[m_idx, 0]) >= n or int(right[m_idx, 0]) >= n
                )
                raw_e = 0.0 if is_bye else float(match_values[m_idx])
                adv_idx = np.concatenate((left[m_idx], right[m_idx]))
                adv_pr = np.concatenate((adv_left[m_idx], adv_right[m_idx]))
                nodes.append(
                    MatchNode(
                        round_index=r_idx,
                        match_index=m_idx,
                        is_bye=is_bye,
                        expected_enjoyment=raw_e,
                        weighted_enjoyment=float(weight) * raw_e,
                        left_probs=_sorted_probs(left[m_idx], p_left[m_idx]),
                        right_probs=_sorted_probs(right[m_idx], p_right[m_idx]),
                        advance_probs=_sorted_probs(adv_idx, adv_pr),
                    )
                )
            rounds.append(tuple(nodes))
            reach = np.stack((adv_left, adv_right), axis=1).reshape(m)
            half *= 2
        return tuple(rounds)


def make_problem(
    enjoyment: pd.DataFrame,
    win: pd.DataFrame,
    round_weights: Sequence[float] | None = None,
) -> Problem:
    """Build a :class:`Problem` from labelled matrices (index = columns = athlete ids).

    Athlete order is ``enjoyment.index``; ``win`` is aligned to it by label. ``round_weights``
    defaults to all ones (plan K-8 main analysis).
    """
    athletes = tuple(enjoyment.index)
    for name, frame in (("enjoyment", enjoyment), ("win", win)):
        if frame.index.has_duplicates or frame.columns.has_duplicates:
            raise ValueError(f"{name} has duplicate labels")
        if set(frame.index) != set(athletes) or set(frame.columns) != set(athletes):
            raise ValueError(f"{name} must be indexed and columned by the same athlete ids")
    e = enjoyment.loc[list(athletes), list(athletes)].to_numpy(dtype="float64")
    w = win.loc[list(athletes), list(athletes)].to_numpy(dtype="float64")
    m = _n_rounds(bracket_size(len(athletes)))
    weights = (1.0,) * m if round_weights is None else tuple(round_weights)
    return Problem(athletes=athletes, enjoyment=e, win=w, round_weights=weights)


def expected_enjoyment(
    bracket: Sequence[str],
    enjoyment: pd.DataFrame,
    win: pd.DataFrame,
    round_weights: Sequence[float] | None = None,
) -> float:
    """Convenience wrapper: ``make_problem(enjoyment, win, round_weights).score(bracket)``."""
    return make_problem(enjoyment, win, round_weights).score(bracket)


def survey_enjoyment(
    ratings: pd.DataFrame | None = None, directory: Path | None = None
) -> pd.DataFrame:
    """Real pair enjoyment (plan K-6): survey mean per pair as a symmetric A1-A8 matrix.

    ``ratings`` defaults to all of ``data/anon/ratings.csv`` (or ``directory``); pass e.g.
    ``first_response_only(load_ratings())`` for the K-5 sensitivity run. Diagonal is NaN.
    """
    if ratings is None:
        ratings = load_ratings(directory)
    summary = pair_summary(ratings)
    index = pd.Index(ATHLETES, name="athlete_id")
    out = pd.DataFrame(np.nan, index=index, columns=index.copy())
    for row in summary.itertuples(index=False):
        if row.athlete_a not in index or row.athlete_b not in index:
            raise ValueError(f"unknown athlete in pair {row.pair_id}")
        out.loc[row.athlete_a, row.athlete_b] = row.mean
        out.loc[row.athlete_b, row.athlete_a] = row.mean
    off = ~np.eye(len(index), dtype=bool)
    if out.to_numpy()[off].size != np.isfinite(out.to_numpy()[off]).sum():
        raise ValueError("ratings do not cover every pair of A1-A8")
    return out


def real_problem(
    k: float = K_MAIN,
    round_weights: Sequence[float] | None = None,
    ratings: pd.DataFrame | None = None,
    directory: Path | None = None,
) -> Problem:
    """The real 8-athlete problem: survey-mean enjoyment (K-6) and assumed win matrix (K-7)."""
    enjoyment = survey_enjoyment(ratings, directory)
    win = win_matrix(real_strength(directory), k)
    return make_problem(enjoyment, win, round_weights)


# --------------------------------------------------------------------------- constraints (K-9)


@dataclass(frozen=True)
class Constraints:
    """Optional feasibility rules; they filter brackets and never change the score.

    ``seeds``: athlete ids in seed order (1st seed first). For every ``j >= 1`` the top
    ``2**j`` seeds lie in pairwise different subtrees of size ``N / 2**j`` (1 and 2 in different
    halves, 1-4 in different quarters, ...). Equivalently: seeds ``#a < #b`` must not share a
    subtree of size ``N / 2**ceil(log2(b))``.

    ``groups``: athlete id -> group label (e.g. club); athletes not in the mapping are
    ungrouped. Two athletes of the same group must not meet in the first round. A group with more
    than ``N / 2`` members cannot be separated (there are only ``N / 2`` first-round matches):
    then no bracket is feasible and :func:`violations` says so explicitly.
    """

    seeds: tuple[str, ...] = ()
    groups: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if BYE in seeds:
            raise ValueError(f"{BYE!r} cannot appear in seeds")
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"seeds repeat athlete ids: {seeds}")
        if self.groups is not None and BYE in self.groups:
            raise ValueError(f"{BYE!r} cannot appear in groups")
        object.__setattr__(self, "seeds", seeds)


def violations(bracket: Sequence[str], constraints: Constraints) -> tuple[str, ...]:
    """Human-readable constraint violations, sorted; empty means feasible.

    Depends only on subtree membership and round-1 bye pairings, so it is invariant under
    subtree swaps (and hence under :func:`canonical`). Raises ``ValueError`` if a constraint names
    an athlete not in the bracket or the bracket is invalid.
    """
    order = _validate(bracket)
    m = len(order)
    slot = {a: i for i, a in enumerate(order) if a != BYE}
    b_count = m - len(slot)
    seeds = constraints.seeds
    groups = dict(constraints.groups or {})
    unknown = sorted((set(seeds) | set(groups)) - set(slot), key=_sort_key)
    if unknown:
        raise ValueError(f"constraints name athletes not in the bracket: {unknown}")

    found: list[str] = []
    for b in range(2, len(seeds) + 1):
        size = m // 2 ** math.ceil(math.log2(b))
        for a in range(1, b):
            sa, sb = seeds[a - 1], seeds[b - 1]
            if slot[sa] // size == slot[sb] // size:
                found.append(
                    f"seed #{a} {sa} and seed #{b} {sb} share a subtree of size {size}"
                )

    for idx in range(min(b_count, len(seeds))):
        s = seeds[idx]
        if order[slot[s] ^ 1] != BYE:
            found.append(f"seed #{idx + 1} {s} must receive a first-round bye")

    members: dict[str, list[str]] = {}
    for athlete, label in groups.items():
        members.setdefault(label, []).append(athlete)
    for label in sorted(members):
        if len(members[label]) > m // 2:
            found.append(
                f"group {label!r} has {len(members[label])} members but only {m // 2} "
                "first-round matches: no bracket can separate them"
            )
    for i in range(0, m, 2):
        if BYE in order[i : i + 2]:
            continue
        x, y = sorted(order[i : i + 2], key=_sort_key)
        if x in groups and y in groups and groups[x] == groups[y]:
            found.append(f"first-round match {x} vs {y}: both in group {groups[x]!r}")
    return tuple(sorted(found))


def is_feasible(bracket: Sequence[str], constraints: Constraints) -> bool:
    """True if ``bracket`` breaks none of ``constraints``."""
    return not violations(bracket, constraints)
