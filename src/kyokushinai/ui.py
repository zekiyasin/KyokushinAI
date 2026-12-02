"""Local web UI and JSON API for interactive bracket inspection & showcase (KyokushinAI).

Serves a zero-dependency local web application backed by the Python package:
all scoring, node-level match expectations, recommendations, constraint checks, and synthetic
generation execute in :mod:`kyokushinai.objective`, :mod:`kyokushinai.recommend`,
:mod:`kyokushinai.localsearch`, and :mod:`kyokushinai.synthetic` (AGENTS.md §6).

CLI: ``uv run python -m kyokushinai.ui [--host 127.0.0.1] [--port 8765] [--open]``
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import webbrowser
from collections.abc import Sequence
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kyokushinai.data import ATHLETES, SchemaError, load_attributes, load_results
from kyokushinai.exhaustive import format_bracket
from kyokushinai.features import athlete_table
from kyokushinai.localsearch import _Space
from kyokushinai.objective import (
    BYE,
    Constraints,
    MatchNode,
    Problem,
    bracket_size,
    doubling_weights,
    survey_enjoyment,
)
from kyokushinai.recommend import (
    PROXY_WARNING,
    WIN_WARNING,
    PreparedProblem,
    RecommendReport,
    ScoreReport,
    build_known_problem,
    build_problem_from_participants,
    extract_constraints_from_participants,
    parse_bracket,
    recommend_fixture,
    score_fixture,
)
from kyokushinai.synthetic import SYNTHETIC_WARNING, SyntheticSpec, generate
from kyokushinai.winprob import K_MAIN

STATIC_DIR = Path(__file__).resolve().parent / "static"
RANDOM_DRAW_STREAM = 30_303
_MAX_BODY_BYTES = 2_000_000

# Structured findings matching docs/deney-gunlugu.md (D-1..D-12) verbatim.
EXPERIMENTS_DATA: dict[str, Any] = {
    "agreement_d1": {
        "n_pairs": 28,
        "n_responses": 45,
        "n_respondents": 42,
        "icc_2_1": 0.2579,
        "icc_2_k": 0.9399,
        "icc_3_1": 0.3361,
        "icc_3_k": 0.9579,
        "alpha_interval": 0.2474,
        "alpha_ordinal": 0.2804,
    },
    "models_d2_d3": [
        {
            "label": "grand_mean (taban)",
            "athlete_out": 0.567611,
            "pair_out": 0.520752,
            "respondent_grouped": 0.575417,
        },
        {
            "label": "athlete_mean (taban)",
            "athlete_out": 0.457128,
            "pair_out": 0.313069,
            "respondent_grouped": 0.367885,
        },
        {
            "label": "pair_mean (taban)",
            "athlete_out": None,
            "pair_out": None,
            "respondent_grouped": 0.315512,
        },
        {
            "label": "ridge / all",
            "athlete_out": 0.200531,
            "pair_out": 0.147590,
            "respondent_grouped": 0.327063,
        },
        {
            "label": "ridge / overall",
            "athlete_out": 0.208894,
            "pair_out": 0.198248,
            "respondent_grouped": 0.354276,
        },
        {
            "label": "random_forest / all",
            "athlete_out": 0.257979,
            "pair_out": 0.190503,
            "respondent_grouped": 0.322320,
        },
        {
            "label": "gradient_boosting / all",
            "athlete_out": 0.219176,
            "pair_out": 0.189373,
            "respondent_grouped": 0.314604,
        },
    ],
    "stability_d6_d7": {
        "n_brackets": 315,
        "best_bracket": "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))",
        "best_score": 28.154561,
        "random_mean": 27.265442,
        "std": 0.330583,
        "gap_best_minus_mean": 0.889119,
        "bootstrap_share_main_optimal": 0.4325,
        "bootstrap_distinct_optima": 32,
        "split_half_in_sample": 1.0418,
        "split_half_out_of_sample": 0.5388,
        "rater_bootstrap_share_optimal": 0.8830,
        "k_change_threshold": 1.5,
    },
    "rl_n8_d11": [
        {
            "budget": 150,
            "solver": "random_search",
            "opt": "3/10",
            "mean_gap": 0.083277,
            "greedy_opt": "n/a",
            "wall_s": 0.01,
        },
        {
            "budget": 150,
            "solver": "hill_climb",
            "opt": "9/10",
            "mean_gap": 0.010393,
            "greedy_opt": "n/a",
            "wall_s": 0.00,
        },
        {
            "budget": 150,
            "solver": "simulated_annealing",
            "opt": "5/10",
            "mean_gap": 0.079013,
            "greedy_opt": "n/a",
            "wall_s": 0.00,
        },
        {
            "budget": 150,
            "solver": "masked_dqn",
            "opt": "6/10",
            "mean_gap": 0.041573,
            "greedy_opt": "6/10",
            "wall_s": 0.24,
        },
        {
            "budget": 150,
            "solver": "maskable_ppo",
            "opt": "6/10",
            "mean_gap": 0.050597,
            "greedy_opt": "0/10",
            "wall_s": 0.16,
        },
        {
            "budget": 500,
            "solver": "random_search",
            "opt": "6/10",
            "mean_gap": 0.041573,
            "greedy_opt": "n/a",
            "wall_s": 0.02,
        },
        {
            "budget": 500,
            "solver": "hill_climb",
            "opt": "10/10",
            "mean_gap": 0.000000,
            "greedy_opt": "n/a",
            "wall_s": 0.02,
        },
        {
            "budget": 500,
            "solver": "simulated_annealing",
            "opt": "8/10",
            "mean_gap": 0.020787,
            "greedy_opt": "n/a",
            "wall_s": 0.02,
        },
        {
            "budget": 500,
            "solver": "masked_dqn",
            "opt": "9/10",
            "mean_gap": 0.010393,
            "greedy_opt": "9/10",
            "wall_s": 0.66,
        },
        {
            "budget": 500,
            "solver": "maskable_ppo",
            "opt": "10/10",
            "mean_gap": 0.000000,
            "greedy_opt": "0/10",
            "wall_s": 0.53,
        },
    ],
    "rl_synthetic_d12": [
        {
            "n": 16, "rho": 0.7, "solver": "random_search",
            "score": 58.5290, "wall_s": 0.08, "wins_vs_hc": "0/5",
        },
        {
            "n": 16, "rho": 0.7, "solver": "hill_climb",
            "score": 59.8063, "wall_s": 0.08, "wins_vs_hc": "-",
        },
        {
            "n": 16, "rho": 0.7, "solver": "simulated_annealing",
            "score": 59.5625, "wall_s": 0.09, "wins_vs_hc": "1/5",
        },
        {
            "n": 16, "rho": 0.7, "solver": "masked_dqn",
            "score": 59.2363, "wall_s": 3.45, "wins_vs_hc": "0/5",
        },
        {
            "n": 16, "rho": 0.7, "solver": "maskable_ppo",
            "score": 59.5015, "wall_s": 4.17, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.7, "solver": "random_search",
            "score": 117.9804, "wall_s": 0.11, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.7, "solver": "hill_climb",
            "score": 123.3873, "wall_s": 0.11, "wins_vs_hc": "-",
        },
        {
            "n": 32, "rho": 0.7, "solver": "simulated_annealing",
            "score": 123.5328, "wall_s": 0.11, "wins_vs_hc": "3/5",
        },
        {
            "n": 32, "rho": 0.7, "solver": "masked_dqn",
            "score": 118.8810, "wall_s": 5.55, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.7, "solver": "maskable_ppo",
            "score": 119.8842, "wall_s": 8.86, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.0, "solver": "random_search",
            "score": 112.7234, "wall_s": 0.11, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.0, "solver": "hill_climb",
            "score": 118.4005, "wall_s": 0.11, "wins_vs_hc": "-",
        },
        {
            "n": 32, "rho": 0.0, "solver": "simulated_annealing",
            "score": 117.9828, "wall_s": 0.11, "wins_vs_hc": "1/5",
        },
        {
            "n": 32, "rho": 0.0, "solver": "masked_dqn",
            "score": 113.1217, "wall_s": 5.53, "wins_vs_hc": "0/5",
        },
        {
            "n": 32, "rho": 0.0, "solver": "maskable_ppo",
            "score": 114.4256, "wall_s": 8.82, "wins_vs_hc": "0/5",
        },
    ],
    "equal_wall_n32_d12": [
        {"solver": "hill_climb", "score": 124.3432, "evals": 102529.8, "wall_s": 5.55},
        {"solver": "simulated_annealing", "score": 124.1769, "evals": 100024.0, "wall_s": 5.55},
        {"solver": "maskable_ppo", "score": 119.8842, "evals": 2000.0, "wall_s": 8.86},
        {"solver": "random_search", "score": 119.3330, "evals": 101584.2, "wall_s": 5.55},
        {"solver": "masked_dqn", "score": 118.8810, "evals": 2000.0, "wall_s": 5.55},
    ],
}


def _serialize_matrix(arr: np.ndarray) -> list[list[float | None]]:
    n = arr.shape[0]
    return [
        [None if i == j else round(float(arr[i, j]), 6) for j in range(n)]
        for i in range(n)
    ]


def _serialize_node(node: MatchNode) -> dict[str, Any]:
    return {
        "round_index": node.round_index,
        "match_index": node.match_index,
        "is_bye": node.is_bye,
        "expected_enjoyment": round(node.expected_enjoyment, 6),
        "weighted_enjoyment": round(node.weighted_enjoyment, 6),
        "left_probs": [[aid, round(p, 6)] for aid, p in node.left_probs],
        "right_probs": [[aid, round(p, 6)] for aid, p in node.right_probs],
        "advance_probs": [[aid, round(p, 6)] for aid, p in node.advance_probs],
    }


def _parse_constraints(
    payload: dict[str, Any], participants_df: pd.DataFrame | None
) -> Constraints | None:
    seeds_raw = payload.get("seeds")
    groups_raw = payload.get("groups")
    if seeds_raw is not None or groups_raw is not None:
        seeds = tuple(str(s) for s in (seeds_raw or ()) if str(s).strip())
        groups = (
            {str(k): str(v) for k, v in groups_raw.items() if str(v).strip()}
            if groups_raw
            else None
        )
        if not seeds and not groups:
            return None
        return Constraints(seeds=seeds, groups=groups)
    if participants_df is not None:
        return extract_constraints_from_participants(participants_df)
    return None


def _parse_int(val: Any, name: str, minimum: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {val!r}")
    if val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}")
    return int(val)


def _parse_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


class BracketStudioApp:
    """In-memory backend API for the KyokushinAI Bracket Studio web UI."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = directory

    def _build_context(
        self, payload: dict[str, Any], *, bracket_athletes: tuple[str, ...] | None = None
    ) -> tuple[
        PreparedProblem,
        pd.DataFrame | None,
        Constraints | None,
        float,
        tuple[float, ...] | None,
        int,
        int,
        int,
        bool,
        bool,
    ]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        mode = payload.get("mode", "known")
        if mode not in ("known", "custom"):
            raise ValueError(f"mode must be 'known' or 'custom', got {mode!r}")

        k = _parse_float(payload.get("k", K_MAIN), "k")
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        doubling = bool(payload.get("doubling", False))
        first_only = bool(payload.get("first_only", False))
        budget = _parse_int(payload.get("budget", 2_000), "budget", 1)
        seed = _parse_int(payload.get("seed", 0), "seed", 0)
        baseline_samples = _parse_int(
            payload.get("baseline_samples", 2_000), "baseline_samples", 10
        )
        is_synthetic = bool(payload.get("synthetic_tag", False))

        participants_df: pd.DataFrame | None = None
        if mode == "custom":
            rows = payload.get("participants")
            if not isinstance(rows, list) or not rows:
                raise ValueError("custom mode requires a non-empty 'participants' list")
            participants_df = pd.DataFrame(rows)
            n_real = len(participants_df)
            weights = doubling_weights(n_real) if doubling else None
            prepared = build_problem_from_participants(
                participants_df,
                k=k,
                round_weights=weights,
                first_only=first_only,
                directory=self.directory,
            )
        else:
            if bracket_athletes is not None:
                chosen = bracket_athletes
            else:
                raw_athletes = payload.get("athletes")
                chosen = tuple(ATHLETES) if raw_athletes is None else tuple(raw_athletes)
            weights = doubling_weights(len(chosen)) if doubling else None
            prepared = build_known_problem(
                chosen,
                k=k,
                round_weights=weights,
                first_only=first_only,
                directory=self.directory,
            )

        constraints = _parse_constraints(payload, participants_df)
        return (
            prepared,
            participants_df,
            constraints,
            k,
            weights,
            budget,
            seed,
            baseline_samples,
            first_only,
            is_synthetic,
        )

    def _serialize(
        self,
        rep: ScoreReport | RecommendReport,
        problem: Problem,
        is_synthetic: bool,
    ) -> dict[str, Any]:
        nodes = problem.tree_nodes(rep.bracket)
        warnings = list(rep.warnings)
        if is_synthetic and SYNTHETIC_WARNING not in warnings:
            warnings.insert(0, SYNTHETIC_WARNING)

        rep_dict: dict[str, Any] = {
            "bracket": list(rep.bracket),
            "formatted_bracket": format_bracket(rep.bracket),
            "n_athletes": rep.n_athletes,
            "n_byes": rep.n_byes,
            "n_matches": rep.n_matches,
            "k": rep.k,
            "round_weights": list(rep.round_weights),
            "score": round(rep.score, 6),
            "score_per_match": round(rep.score_per_match, 6),
            "breakdown": [round(x, 6) for x in rep.breakdown],
            "source": rep.source,
            "n_clipped_pairs": rep.n_clipped_pairs,
            "baseline_basis": rep.baseline_basis,
            "n_brackets_or_samples": rep.n_brackets_or_samples,
            "random_mean": round(rep.random_mean, 6),
            "random_std": round(rep.random_std, 6),
            "gain_vs_random": round(rep.gain_vs_random, 6),
            "gain_per_match": round(rep.gain_per_match, 6),
            "percentile_above_or_equal": round(rep.percentile_above_or_equal, 2),
            "k_sensitivity": rep.k_sensitivity.round(6).to_dict(orient="records"),
            "warnings": warnings,
        }
        if isinstance(rep, ScoreReport):
            rep_dict.update(
                canonical_bracket=list(rep.canonical_bracket),
                rank=rep.rank,
                violations=list(rep.violations),
                kind="score",
            )
        else:
            rep_dict.update(
                solver=rep.solver,
                exact=rep.exact,
                evaluations=rep.evaluations,
                constraints_applied=rep.constraints_applied,
                kind="recommend",
            )

        return {
            "report": rep_dict,
            "rounds": [[_serialize_node(node) for node in rnd] for rnd in nodes],
            "athletes_order": list(problem.athletes),
            "enjoyment_matrix": _serialize_matrix(problem.enjoyment),
            "win_matrix": _serialize_matrix(problem.win),
            "is_synthetic": is_synthetic,
        }

    def bootstrap(self) -> dict[str, Any]:
        """Return initial real athlete profiles, survey matrix, initial draw, and D-1..D-12."""
        table = athlete_table(load_attributes(self.directory), load_results(self.directory))
        athletes_rows = []
        for aid, row in table.iterrows():
            athletes_rows.append(
                {
                    "athlete_id": aid,
                    **{col: round(float(row[col]), 4) for col in table.columns},
                }
            )
        surv = survey_enjoyment(directory=self.directory)
        initial = self.recommend({"mode": "known", "athletes": list(ATHLETES), "k": K_MAIN})
        return {
            "athletes": athletes_rows,
            "survey_athletes": list(surv.index),
            "survey_matrix": _serialize_matrix(np.nan_to_num(surv.to_numpy(dtype=float), nan=0.0)),
            "initial": initial,
            "experiments": EXPERIMENTS_DATA,
            "warnings": {
                "proxy": PROXY_WARNING,
                "win": WIN_WARNING,
                "synthetic": SYNTHETIC_WARNING,
            },
        }

    def recommend(self, payload: dict[str, Any]) -> dict[str, Any]:
        (
            prepared,
            participants_df,
            constraints,
            k,
            weights,
            budget,
            seed,
            baseline_samples,
            first_only,
            is_synthetic,
        ) = self._build_context(payload)
        rep = recommend_fixture(
            athletes=None if participants_df is not None else prepared.problem.athletes,
            participants=participants_df,
            constraints=constraints,
            k=k,
            round_weights=weights,
            budget=budget,
            baseline_samples=baseline_samples,
            seed=seed,
            first_only=first_only,
            directory=self.directory,
        )
        return self._serialize(rep, prepared.problem, is_synthetic)

    def score(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_bracket = payload.get("bracket")
        if isinstance(raw_bracket, str):
            bracket: Sequence[str] = parse_bracket(raw_bracket)
        elif isinstance(raw_bracket, list):
            bracket = tuple(str(x) for x in raw_bracket)
        else:
            raise ValueError("bracket must be a bracket string or a list of slot strings")
        real_athletes = tuple(a for a in bracket if a != BYE)
        (
            prepared,
            participants_df,
            constraints,
            k,
            weights,
            _budget,
            seed,
            baseline_samples,
            first_only,
            is_synthetic,
        ) = self._build_context(payload, bracket_athletes=real_athletes)
        rep = score_fixture(
            bracket,
            participants=participants_df,
            constraints=constraints,
            k=k,
            round_weights=weights,
            baseline_samples=baseline_samples,
            seed=seed,
            first_only=first_only,
            directory=self.directory,
        )
        return self._serialize(rep, prepared.problem, is_synthetic)

    def random_draw(self, payload: dict[str, Any]) -> dict[str, Any]:
        (
            prepared,
            _participants_df,
            constraints,
            _k,
            _weights,
            _budget,
            seed,
            _baseline_samples,
            _first_only,
            _is_synthetic,
        ) = self._build_context(payload)
        rng = np.random.default_rng([RANDOM_DRAW_STREAM, seed])
        space = _Space(prepared.problem, constraints, rng)
        bracket = prepared.problem.bracket_from_indices(space.random_bracket())
        return self.score({**payload, "bracket": list(bracket)})

    def synthetic(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        n = _parse_int(payload.get("n", 8), "n", 2)
        if n > 64:
            raise ValueError("synthetic preview supports up to N=64 athletes")
        seed = _parse_int(payload.get("seed", 0), "seed", 0)
        rho = _parse_float(payload.get("rho", 0.7), "rho")
        if abs(rho) > 1.0:
            raise ValueError(f"|rho| must be <= 1, got {rho}")

        inst = generate(SyntheticSpec(n=bracket_size(n), seed=seed, rho=rho))
        ids = inst.athletes[:n]
        participants = [
            {
                "athlete_id": aid,
                "overall": round(float(np.clip(inst.strength.loc[aid], 1.0, 5.0)), 3),
            }
            for aid in ids
        ]
        return {
            "n": n,
            "n_byes": bracket_size(n) - n,
            "seed": seed,
            "rho": rho,
            "label": f"synthetic-n{n}-seed{seed}",
            "is_synthetic": True,
            "warning": SYNTHETIC_WARNING,
            "participants": participants,
        }


# --------------------------------------------------------------------------- HTTP server


_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
}


class _StudioHandler(BaseHTTPRequestHandler):
    def __init__(
        self, *args: Any, app: BracketStudioApp, static_dir: Path, **kwargs: Any
    ) -> None:
        self.app = app
        self.static_dir = static_dir
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, obj: Any) -> None:
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            json.dumps(obj, ensure_ascii=False).encode("utf-8"),
        )

    def do_GET(self) -> None:
        route = self.path.split("?", 1)[0]
        if route == "/api/bootstrap":
            try:
                self._send_json(HTTPStatus.OK, self.app.bootstrap())
            except Exception as err:  # pragma: no cover
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            return

        rel = "index.html" if route == "/" else route.lstrip("/")
        if rel not in ("index.html", "styles.css", "app.js"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {route}"})
            return
        file_path = self.static_dir / rel
        if not file_path.is_file():  # pragma: no cover
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"missing asset: {rel}"})
            return
        self._send_bytes(HTTPStatus.OK, _STATIC_TYPES[file_path.suffix], file_path.read_bytes())

    def do_POST(self) -> None:
        route = self.path.split("?", 1)[0]
        handlers = {
            "/api/recommend": self.app.recommend,
            "/api/score": self.app.score,
            "/api/random": self.app.random_draw,
            "/api/synthetic": self.app.synthetic,
        }
        fn = handlers.get(route)
        if fn is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {route}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > _MAX_BODY_BYTES:
                raise ValueError("invalid Content-Length")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            self._send_json(HTTPStatus.OK, fn(payload))
        except (ValueError, TypeError, SchemaError, json.JSONDecodeError) as err:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    directory: Path | None = None,
    static_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving the Bracket Studio UI."""
    app = BracketStudioApp(directory=directory)
    handler = partial(
        _StudioHandler, app=app, static_dir=STATIC_DIR if static_dir is None else static_dir
    )
    return ThreadingHTTPServer((host, port), handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Launch KyokushinAI Bracket Studio web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the UI in the default browser")
    args = parser.parse_args(argv)

    server = make_server(args.host, args.port)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(f"KyokushinAI Bracket Studio listening at {url}")
    print(PROXY_WARNING)
    print(WIN_WARNING)
    if args.open:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
