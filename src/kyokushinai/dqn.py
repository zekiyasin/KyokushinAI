"""PyTorch masked Double-DQN for single-instance tournament bracket search (plan item f3-02).

Fixed pre-registered hyperparameters (set before running f3-03; never tuned post-hoc):
    * Network: MLP ``(128, 128)`` with ReLU activations, mapping ``BracketEnv`` observations to
      per-action Q-values. Invalid actions are masked to ``-inf`` in both action selection and
      Double-DQN bootstrap targets.
    * Optimiser: Adam (``lr = 1e-3``), Smooth L1 (Huber) loss, gradient norm clipped at ``1.0``.
    * Episodic return: ``gamma = 1.0``. Terminal rewards are affine-standardised using only the
      random warmup episodes (``(r - mean) / std``), which preserves ``argmax Q*(s, a)`` while
      keeping Q-targets ``O(1)`` across ``N = 8, 16, 32``.
    * Replay & target network: uniform replay buffer (capacity ``20_000``), batch size ``64``,
      ``4`` gradient updates per completed episode after warmup, Polyak target ``tau = 0.05``.
    * Exploration: random warmup for ``min(train_episodes, max(2, train_episodes // 10))`` episodes
      (capped at ``32``), then linear epsilon decay from ``1.0`` to ``0.05`` over ``90%`` of the
      remaining training episodes. The final (``budget``-th) evaluation is always a deterministic
      greedy rollout of the trained policy.

Every bracket evaluation passes through :class:`kyokushinai.localsearch.BudgetedObjective` so the
evaluation budget matches the heuristic solvers one-for-one (AGENTS.md §6).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from kyokushinai.env import BracketEnv
from kyokushinai.exhaustive import exhaustive_search, format_bracket, summarize
from kyokushinai.localsearch import BudgetedObjective
from kyokushinai.objective import Problem, canonical, real_problem

HIDDEN_DIMS: tuple[int, int] = (128, 128)
LR: float = 1e-3
GRAD_CLIP: float = 1.0
GAMMA: float = 1.0
BUFFER_CAPACITY: int = 20_000
BATCH_SIZE: int = 64
UPDATES_PER_EPISODE: int = 4
TAU: float = 0.05
EPS_START: float = 1.0
EPS_END: float = 0.05
EPS_DECAY_FRAC: float = 0.9
DQN_STREAM: int = 6_006


@dataclass(frozen=True)
class RLSearchResult:
    """Result of a budgeted RL search run (best-seen bracket plus final greedy policy rollout)."""

    bracket: tuple[str, ...]
    score: float
    greedy_bracket: tuple[str, ...]
    greedy_score: float
    evaluations: int
    wall_seconds: float
    history: tuple[tuple[int, float], ...]
    solver: str
    seed: int
    budget: int


class _QNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int) -> None:
        super().__init__()
        h1, h2 = HIDDEN_DIMS
        self.net = nn.Sequential(
            nn.Linear(obs_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, n_actions: int) -> None:
        self.capacity = capacity
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.act = np.empty(capacity, dtype=np.int64)
        self.rew = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.done = np.empty(capacity, dtype=bool)
        self.next_mask = np.empty((capacity, n_actions), dtype=bool)
        self._pos = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        obs: np.ndarray,
        act: int,
        rew: float,
        next_obs: np.ndarray,
        done: bool,
        next_mask: np.ndarray,
    ) -> None:
        i = self._pos
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.done[i] = done
        self.next_mask[i] = next_mask
        self._pos = (i + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.integers(self._size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.rew[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.done[idx]),
            torch.from_numpy(self.next_mask[idx]),
        )


def _greedy_action(net: _QNet, obs: np.ndarray, mask: np.ndarray) -> int:
    with torch.no_grad():
        obs_t = torch.from_numpy(obs).unsqueeze(0)
        q = net(obs_t).squeeze(0)
        q = q.masked_fill(~torch.from_numpy(mask), -torch.inf)
        return int(torch.argmax(q).item())


def _run_episode(
    env: BracketEnv,
    net: _QNet,
    epsilon: float,
    rng: np.random.Generator,
    buffer: _ReplayBuffer | None,
) -> tuple[tuple[str, ...], float]:
    obs, info = env.reset()
    terminated = False
    reward = 0.0
    while not terminated:
        mask = info["action_mask"]
        if epsilon >= 1.0 or (epsilon > 0.0 and rng.random() < epsilon):
            act = int(rng.choice(np.flatnonzero(mask)))
        else:
            act = _greedy_action(net, obs, mask)
        next_obs, reward, terminated, _, info = env.step(act)
        if buffer is not None:
            buffer.add(obs, act, reward, next_obs, terminated, info["action_mask"])
        obs = next_obs
    return info["bracket"], float(reward)


def _update_step(
    online_net: _QNet,
    target_net: _QNet,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    buffer: _ReplayBuffer,
    batch_size: int,
    ret_mean: float,
    ret_std: float,
    rng: np.random.Generator,
) -> None:
    obs_t, act_t, rew_t, next_obs_t, done_t, next_mask_t = buffer.sample(batch_size, rng)
    scaled_r = torch.where(done_t, (rew_t - ret_mean) / ret_std, rew_t)
    with torch.no_grad():
        next_q_online = online_net(next_obs_t).masked_fill(~next_mask_t, -torch.inf)
        safe_q = torch.where(
            done_t.unsqueeze(1), torch.zeros_like(next_q_online), next_q_online
        )
        next_act = safe_q.argmax(dim=1, keepdim=True)
        next_q_target = target_net(next_obs_t).gather(1, next_act).squeeze(1)
        target = torch.where(done_t, scaled_r, scaled_r + GAMMA * next_q_target)

    pred = online_net(obs_t).gather(1, act_t.unsqueeze(1)).squeeze(1)
    loss = loss_fn(pred, target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online_net.parameters(), GRAD_CLIP)
    optimizer.step()

    with torch.no_grad():
        for p_target, p_online in zip(
            target_net.parameters(), online_net.parameters(), strict=True
        ):
            p_target.data.lerp_(p_online.data, TAU)


def masked_dqn(
    problem: Problem,
    budget: int,
    seed: int,
    *,
    fix_first_slot: bool = True,
) -> RLSearchResult:
    """Train a masked Double-DQN for ``budget`` evaluations on ``problem``."""
    if isinstance(budget, bool) or not isinstance(budget, int | np.integer) or int(budget) < 1:
        raise ValueError(f"budget must be an int >= 1, got {budget!r}")
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or int(seed) < 0:
        raise ValueError(f"seed must be an int >= 0, got {seed!r}")
    budget = int(budget)
    seed = int(seed)

    t0 = time.perf_counter()
    torch.set_num_threads(1)
    ss = np.random.SeedSequence([DQN_STREAM, seed])
    c_np, c_py, c_torch = ss.spawn(3)
    rng = np.random.default_rng(c_np)
    random.seed(int(c_py.generate_state(1)[0]))
    torch.manual_seed(int(c_torch.generate_state(1)[0]))

    objective = BudgetedObjective(problem, budget)
    env = BracketEnv(problem, objective=objective, fix_first_slot=fix_first_slot)
    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)

    online_net = _QNet(obs_dim, n_actions)
    target_net = _QNet(obs_dim, n_actions)
    target_net.load_state_dict(online_net.state_dict())
    optimizer = torch.optim.Adam(online_net.parameters(), lr=LR)
    loss_fn = nn.SmoothL1Loss()

    if budget == 1:
        greedy_bracket, _ = _run_episode(env, online_net, 0.0, rng, None)
    else:
        train_episodes = budget - 1
        warmup_episodes = min(train_episodes, 32, max(2, train_episodes // 10))
        buffer = _ReplayBuffer(BUFFER_CAPACITY, obs_dim, n_actions)

        warmup_scores = [
            _run_episode(env, online_net, 1.0, rng, buffer)[1] for _ in range(warmup_episodes)
        ]
        ret_mean = float(np.mean(warmup_scores))
        ret_std = max(float(np.std(warmup_scores)), 1e-3)

        n_active = train_episodes - warmup_episodes
        decay_eps = max(1, int(math.ceil(EPS_DECAY_FRAC * max(1, n_active))))
        ep_len = (problem.n_slots - 1) if fix_first_slot else problem.n_slots
        min_batch = min(BATCH_SIZE, ep_len)

        for ep in range(n_active):
            frac = min(1.0, ep / decay_eps)
            eps = EPS_START + frac * (EPS_END - EPS_START)
            _run_episode(env, online_net, eps, rng, buffer)
            if len(buffer) >= min_batch:
                bs = min(BATCH_SIZE, len(buffer))
                for _ in range(UPDATES_PER_EPISODE):
                    _update_step(
                        online_net, target_net, optimizer, loss_fn,
                        buffer, bs, ret_mean, ret_std, rng,
                    )

        greedy_bracket, _ = _run_episode(env, online_net, 0.0, rng, None)

    wall = time.perf_counter() - t0
    if objective.evaluations != budget or objective.best_order is None:  # pragma: no cover
        raise RuntimeError(f"expected {budget} evaluations, got {objective.evaluations}")
    best_bracket = canonical(problem.bracket_from_indices(objective.best_order))
    best_score = problem.score(best_bracket)
    greedy_score = problem.score(greedy_bracket)
    return RLSearchResult(
        bracket=best_bracket,
        score=best_score,
        greedy_bracket=greedy_bracket,
        greedy_score=greedy_score,
        evaluations=objective.evaluations,
        wall_seconds=wall,
        history=tuple(objective.history),
        solver="masked_dqn",
        seed=seed,
        budget=budget,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Masked Double-DQN sanity check on real N=8.")
    parser.add_argument("--budgets", type=int, nargs="+", default=[150, 500])
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args(argv)

    problem = real_problem()
    table = exhaustive_search(problem)
    summary = summarize(table)
    rank_of = dict(zip(table["bracket"], table["rank"], strict=True))
    print(f"Real N=8 exhaustive optimum: {summary['best_score']:.6f} "
          f"({format_bracket(summary['best_bracket'])}); random mean {summary['mean']:.6f}")
    for budget in args.budgets:
        runs = [masked_dqn(problem, budget, s) for s in range(args.seeds)]
        opt = sum(rank_of[r.bracket] == 1 for r in runs)
        g_opt = sum(rank_of[r.greedy_bracket] == 1 for r in runs)
        mean_gap = float(np.mean([summary["best_score"] - r.score for r in runs]))
        greedy_gap = float(np.mean([summary["best_score"] - r.greedy_score for r in runs]))
        mean_s = float(np.mean([r.wall_seconds for r in runs]))
        print(
            f"budget={budget:>4} seeds={args.seeds} | best: opt={opt}/{args.seeds} "
            f"mean_gap={mean_gap:.6f} | greedy: opt={g_opt}/{args.seeds} "
            f"mean_gap={greedy_gap:.6f} | wall={mean_s:.2f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
