"""Gymnasium environment for slot-by-slot tournament bracket construction (plan item f3-01).

State
    Complete Markov representation of the partially filled binary tournament tree:
    one-hot encoding of all ``M`` slots (``0`` for unfilled), one-hot current slot cursor,
    and remaining-token indicators (unused athletes plus remaining ``BYE`` fraction when
    ``problem.n_byes > 0``).

Action mask
    Dead-end-free boolean mask over ``Discrete(N)`` (or ``Discrete(N + 1)`` with ``BYE``):
    never repeats an athlete, forbids round-1 ``BYE`` vs ``BYE``, and guarantees enough slots
    remain to place all remaining byes without forcing a bye-vs-bye match later in the episode.

Reward
    ``0.0`` at intermediate steps; at episode termination (when all ``M`` slots are filled), the
    exact single objective :meth:`Problem.score_indices` (routed through
    :class:`kyokushinai.localsearch.BudgetedObjective` when provided; AGENTS.md §6).
"""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np

from kyokushinai.localsearch import BudgetedObjective
from kyokushinai.objective import Problem, canonical


class BracketEnv(gymnasium.Env[np.ndarray, int]):
    """Slot-by-slot single-elimination bracket construction with dead-end-free action masking."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        problem: Problem,
        *,
        objective: BudgetedObjective | None = None,
        fix_first_slot: bool = True,
    ) -> None:
        super().__init__()
        if objective is not None and objective.problem is not problem:
            raise ValueError("objective.problem must match problem")
        self.problem = problem
        self.objective = objective
        self.n = problem.n
        self.m = problem.n_slots
        self.n_byes = problem.n_byes
        self.fix_first_slot = bool(fix_first_slot)

        k_tok = self.n if self.n_byes == 0 else self.n + 1
        obs_dim = self.m * k_tok + self.m + k_tok
        self.action_space = gymnasium.spaces.Discrete(k_tok)
        self.observation_space = gymnasium.spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self._order = np.full(self.m, -1, dtype=np.intp)
        self._used = np.zeros(self.n, dtype=bool)
        self._rem_byes = self.n_byes
        self._bye_cursor = self.n
        self._slot = 0
        self._done = False

    def _obs(self) -> np.ndarray:
        k_tok = int(self.action_space.n)
        slot_matrix = np.zeros((self.m, k_tok), dtype=np.float32)
        for s in range(self._slot):
            tok = int(self._order[s])
            col = tok if tok < self.n else self.n
            slot_matrix[s, col] = 1.0

        current_slot = np.zeros(self.m, dtype=np.float32)
        if self._slot < self.m:
            current_slot[self._slot] = 1.0

        remaining = np.zeros(k_tok, dtype=np.float32)
        remaining[: self.n] = (~self._used).astype(np.float32)
        if self.n_byes > 0:
            remaining[self.n] = np.float32(self._rem_byes / self.n_byes)

        return np.concatenate((slot_matrix.ravel(), current_slot, remaining))

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions at the current slot (compatible with MaskablePPO)."""
        k_tok = int(self.action_space.n)
        if self._done:
            return np.zeros(k_tok, dtype=bool)
        if self.n_byes == 0:
            return (~self._used).copy()

        cur_m = self._slot // 2
        future_matches = (self.m // 2) - 1 - cur_m
        max_byes_after_real = (1 + future_matches) if (self._slot % 2 == 0) else future_matches
        mask = np.zeros(k_tok, dtype=bool)
        if self._rem_byes <= max_byes_after_real:
            mask[: self.n] = ~self._used
        bye_ok = self._rem_byes > 0 and (
            self._slot % 2 == 0 or int(self._order[self._slot - 1]) < self.n
        )
        mask[self.n] = bye_ok
        if not mask.any():  # pragma: no cover - invariant guard
            raise RuntimeError(f"no valid action at slot {self._slot}")
        return mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._order = np.full(self.m, -1, dtype=np.intp)
        self._used = np.zeros(self.n, dtype=bool)
        self._rem_byes = self.n_byes
        self._bye_cursor = self.n
        self._slot = 0
        self._done = False
        if self.fix_first_slot:
            self._order[0] = 0
            self._used[0] = True
            self._slot = 1
        return self._obs(), {"action_mask": self.action_masks()}

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("episode already terminated; call reset()")
        act = int(action)
        mask = self.action_masks()
        if act < 0 or act >= len(mask) or not mask[act]:
            raise ValueError(
                f"invalid action {act} at slot {self._slot}; valid={np.flatnonzero(mask).tolist()}"
            )

        if act < self.n:
            self._order[self._slot] = act
            self._used[act] = True
        else:
            self._order[self._slot] = self._bye_cursor
            self._bye_cursor += 1
            self._rem_byes -= 1
        self._slot += 1

        if self._slot < self.m:
            return self._obs(), 0.0, False, False, {"action_mask": self.action_masks()}

        self._done = True
        score = (
            self.objective.evaluate(self._order)
            if self.objective is not None
            else self.problem.score_indices(self._order)
        )
        bracket = canonical(self.problem.bracket_from_indices(self._order))
        info = {
            "action_mask": np.zeros(int(self.action_space.n), dtype=bool),
            "bracket": bracket,
            "score": float(score),
        }
        return self._obs(), float(score), True, False, info


def rollout_random(
    env: BracketEnv, rng: np.random.Generator
) -> tuple[tuple[str, ...], float]:
    """Run one uniform random masked episode and return ``(canonical_bracket, score)``."""
    _, info = env.reset()
    terminated = False
    reward = 0.0
    while not terminated:
        valid = np.flatnonzero(info["action_mask"])
        action = int(rng.choice(valid))
        _, reward, terminated, _, info = env.step(action)
    return info["bracket"], float(reward)
