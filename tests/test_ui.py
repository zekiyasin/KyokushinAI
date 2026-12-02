"""Tests for kyokushinai.ui (BracketStudioApp API and live ThreadingHTTPServer)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from kyokushinai.data import ANON_DIR, ATHLETES, ATTRIBUTE_COLUMNS
from kyokushinai.objective import BYE
from kyokushinai.ui import EXPERIMENTS_DATA, BracketStudioApp, make_server

REAL = pytest.mark.skipif(not ANON_DIR.exists(), reason="data/anon not generated yet")


@REAL
def test_bootstrap_payload_and_documented_constants():
    app = BracketStudioApp()
    boot = app.bootstrap()
    assert len(boot["athletes"]) == 8
    assert boot["survey_athletes"] == list(ATHLETES)
    assert len(boot["survey_matrix"]) == 8
    init_rep = boot["initial"]["report"]
    assert init_rep["score"] == pytest.approx(28.154561, abs=1e-6)
    assert init_rep["random_mean"] == pytest.approx(27.265442, abs=1e-6)
    assert boot["experiments"] == EXPERIMENTS_DATA
    assert boot["experiments"]["stability_d6_d7"]["bootstrap_share_main_optimal"] == 0.4325
    assert boot["experiments"]["equal_wall_n32_d12"][0]["score"] == 124.3432


@REAL
def test_recommend_score_and_random_endpoints():
    app = BracketStudioApp()

    # Known subset with 2 byes + seeds
    rec = app.recommend(
        {"mode": "known", "athletes": ["A1", "A2", "A3", "A4", "A5", "A6"], "seeds": ["A1", "A2"]}
    )
    assert rec["report"]["n_athletes"] == 6
    assert rec["report"]["n_byes"] == 2
    assert rec["report"]["score"] == pytest.approx(20.015447, abs=1e-6)
    assert len(rec["rounds"]) == 3

    # Swap two round-1 slots and re-score
    swapped = list(rec["report"]["bracket"])
    swapped[2], swapped[6] = swapped[6], swapped[2]
    scored = app.score(
        {
            "mode": "known",
            "bracket": swapped,
            "seeds": ["A1", "A2"],
        }
    )
    assert scored["report"]["kind"] == "score"
    assert scored["report"]["bracket"] == swapped
    assert scored["report"]["rank"] >= 1

    # Custom participants: ridge/overall and ridge/all
    overall_rows = [
        {"athlete_id": f"P0{i}", "overall": 2.5 + 0.3 * i} for i in range(1, 7)
    ]
    rec_ov = app.recommend({"mode": "custom", "participants": overall_rows})
    assert rec_ov["report"]["source"] == "ridge/overall"
    assert rec_ov["report"]["n_byes"] == 2

    all_rows = [
        {
            "athlete_id": f"P0{i}",
            **dict.fromkeys(ATTRIBUTE_COLUMNS, 2.5 + 0.2 * i),
            "weight_kg": 70.0 + i,
            "best_rank": 1,
            "mean_rank": 2.0,
            "n_results": 2,
        }
        for i in range(1, 5)
    ]
    rec_all = app.recommend({"mode": "custom", "participants": all_rows})
    assert rec_all["report"]["source"] == "ridge/all"

    # Random draw respects constraints
    rnd = app.random_draw({"mode": "known", "athletes": list(ATHLETES), "seeds": ["A1", "A2"]})
    assert rnd["report"]["violations"] == []


@REAL
def test_synthetic_endpoint_and_validation_errors():
    app = BracketStudioApp()
    syn = app.synthetic({"n": 6, "seed": 2, "rho": 0.7})
    assert syn["n"] == 6 and syn["n_byes"] == 2 and syn["is_synthetic"] is True
    assert "SYNTHETIC" in syn["warning"]
    assert len(syn["participants"]) == 6

    rec_syn = app.recommend(
        {"mode": "custom", "participants": syn["participants"], "synthetic_tag": True}
    )
    assert rec_syn["is_synthetic"] is True
    assert any("SYNTHETIC" in w for w in rec_syn["report"]["warnings"])

    with pytest.raises(ValueError, match="bye-vs-bye"):
        app.score({"mode": "known", "bracket": ["A1", "A2", BYE, BYE, "A3", "A4", "A5", "A6"]})

    with pytest.raises(ValueError, match="no silent imputation"):
        app.recommend(
            {
                "mode": "custom",
                "participants": [
                    {"athlete_id": "P1", "overall": 3.0, "weight_kg": 70.0},
                    {"athlete_id": "P2", "overall": 4.0, "weight_kg": 75.0},
                ],
            }
        )


@REAL
def test_live_http_server_assets_and_api():
    server = make_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert '<meta name="color-scheme" content="light dark">' in html
            assert 'role="tablist"' in html
            assert 'hidden="until-found"' in html

        for asset in ("styles.css", "app.js"):
            with opener.open(f"{base}/{asset}") as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        with opener.open(f"{base}/api/bootstrap") as resp:
            assert resp.status == 200
            boot = json.loads(resp.read().decode("utf-8"))
            assert len(boot["athletes"]) == 8

        req = urllib.request.Request(
            f"{base}/api/score",
            data=json.dumps(
                {"mode": "known", "bracket": "((A1 A2) (A4 A7)) ((A3 A5) (A6 A8))"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req) as resp:
            assert resp.status == 200
            scored = json.loads(resp.read().decode("utf-8"))
            assert scored["report"]["rank"] == 1
            assert scored["report"]["score"] == pytest.approx(28.154561, abs=1e-6)

        bad_req = urllib.request.Request(
            f"{base}/api/score",
            data=json.dumps(
                {"mode": "known", "bracket": ["A1", "A2", BYE, BYE, "A3", "A4", "A5", "A6"]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(bad_req)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert "bye-vs-bye" in err_body["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
