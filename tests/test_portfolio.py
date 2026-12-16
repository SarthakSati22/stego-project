"""Parametrized unit and API integration tests for Markowitz portfolio & 8 allocation strategies."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app3 import app
from src.crossmodal.pipeline3 import PLANS, embed, extract
from src.crypto.secret import derive_key
from src.portfolio.profiler import profile_clip_triad
from src.portfolio.risk_portfolio import (
    RiskPortfolioStrategy,
    compute_efficient_frontier,
    compute_feasible_variance_bounds,
    validate_and_regularize_covariance,
)
from src.portfolio.strategies import (
    AllocationError,
    MultimodalCapacityExceededError,
    get_allocation_strategy,
    shared_clamp_and_redistribute,
)
from tests.test_crossmodal import _toy

ALL_STRATEGIES = [
    "fixed",
    "capacity_proportional",
    "adaptive",
    "square_root_law",
    "random_key_seeded",
    "max_complexity_greedy",
    "minimax_risk",
    "portfolio",
]


@pytest.mark.parametrize("strategy_name", ALL_STRATEGIES)
def test_strategy_invariants_across_edge_cases(strategy_name):
    strat = get_allocation_strategy(strategy_name)
    features = {"complexity_scores": [0.85, 0.45, 0.25]}

    # Standard asymmetric capacities
    caps = [200, 400, 600]
    for B in (0, 1, 92, 599, 1199, 1200):
        alloc = strat.allocate(B, caps, features)
        assert len(alloc) == 3
        assert all(isinstance(x, int) and x >= 0 for x in alloc)
        assert sum(alloc) == B
        assert all(alloc[i] <= caps[i] for i in range(3))

    # One carrier near-zero capacity
    edge_caps = [0, 150, 350]
    alloc_edge = strat.allocate(300, edge_caps, features)
    assert alloc_edge[0] == 0
    assert sum(alloc_edge) == 300
    assert alloc_edge[1] <= 150 and alloc_edge[2] <= 350

    # Overflow must fail cleanly
    with pytest.raises(MultimodalCapacityExceededError):
        strat.allocate(sum(caps) + 1, caps, features)

    # Negative payload fails cleanly
    with pytest.raises(AllocationError):
        strat.allocate(-5, caps, features)


def test_markowitz_lambda_1_matches_capacity_proportional_with_diagonal_sigma():
    caps = [180, 360, 540]
    B = 300
    features = {"complexity_scores": [0.7, 0.5, 0.3]}
    p1 = RiskPortfolioStrategy(risk_tolerance=1.0).allocate(B, caps, features)
    cap_prop = get_allocation_strategy("capacity_proportional").allocate(B, caps, features)
    assert p1 == cap_prop


def test_covariance_spectral_regularization():
    non_psd = np.array([
        [2.0, 1.5, 0.2],
        [1.4, -0.5, 0.1],
        [0.2, 0.1, 0.0],
    ])
    res = validate_and_regularize_covariance(non_psd, epsilon=1e-4)
    assert res.was_regularized is True
    assert np.allclose(res.matrix, res.matrix.T)
    eigs = np.linalg.eigvalsh(res.matrix)
    assert np.min(eigs) >= 1e-4 - 1e-9


def test_markowitz_pipeline3_roundtrip_and_zero_byte_skip():
    a, f, i = _toy()
    key = derive_key("markowitz-key")
    profile = profile_clip_triad(a, f, i, video_mode="standard")

    # Test Markowitz portfolio
    strat = get_allocation_strategy("portfolio", risk_tolerance=0.5)
    secret = b"Markowitz QP integrated test"
    flen = len(secret) + 28
    plan_res = strat.allocate(flen, profile)
    byte_lengths = {c: plan_res.allocations[c].payload_bytes for c in ("audio", "video", "image")}
    sa, sf, si, meta = embed(a, f, i, secret, key, PLANS["markowitz_split3"], byte_lengths=byte_lengths)
    got, status = extract(sa, sf, si, key, meta)
    assert got == secret, status

    # Test edge case where one carrier gets 0 bytes (extreme concentration)
    zero_lengths = {"audio": flen, "video": 0, "image": 0}
    sa2, sf2, si2, meta2 = embed(a, f, i, secret, key, PLANS["markowitz_split3"], byte_lengths=zero_lengths)
    got2, status2 = extract(sa2, sf2, si2, key, meta2)
    assert got2 == secret
    assert status2 == ["ok", "unused", "unused"]


def test_efficient_frontier_and_variance_bounds():
    a, f, i = _toy()
    profile = profile_clip_triad(a, f, i)
    frontier = compute_efficient_frontier(profile, num_points=8)
    assert len(frontier) >= 2
    assert frontier[0].payload_bytes == 0
    assert frontier[0].unnormalized_variance == 0.0
    # Variance should increase monotonically along frontier capacity steps
    variances = [pt.unnormalized_variance for pt in frontier]
    assert all(variances[k] <= variances[k + 1] + 1e-6 for k in range(len(variances) - 1))

    caps = {
        "image": profile.image.max_usable_payload_bytes,
        "audio": profile.audio.max_usable_payload_bytes,
        "video": profile.video.max_usable_payload_bytes,
    }
    sigma = np.eye(3)
    v_min, v_max = compute_feasible_variance_bounds(caps, 100, sigma)
    assert 0 < v_min <= v_max


def test_api_portfolio_and_three_carrier_endpoints():
    client = TestClient(app)

    r_strats = client.get("/portfolio/strategies")
    assert r_strats.status_code == 200
    assert len(r_strats.json()["strategies"]) == 8

    r_clips = client.get("/clips?split=test&limit=5")
    assert r_clips.status_code == 200
    clips = r_clips.json()
    assert len(clips) > 0
    clip_id = clips[0]["clip_id"]

    r_analyze = client.post("/portfolio/analyze", json={"clip_id": clip_id, "video_mode": "standard"})
    assert r_analyze.status_code == 200
    an = r_analyze.json()
    assert "complexity_score" in an["profile"]["image"]

    r_compare = client.post(
        "/portfolio/compare",
        json={"clip_id": clip_id, "secret": "Benchmark test payload", "lambda_risk": 0.35},
    )
    assert r_compare.status_code == 200
    cmp_data = r_compare.json()
    assert len(cmp_data["rows"]) == 11  # 7 strategies + lam=0, 0.5, 1.0 + selected lam=0.35
    assert all(row["status"] == "success" for row in cmp_data["rows"])

    r_embed = client.post(
        "/embed3",
        json={
            "clip_id": clip_id,
            "secret": "Markowitz E2E secret",
            "passphrase": "test-passphrase-123",
            "plan": "markowitz_split3",
            "alloc_strategy": "portfolio",
            "lambda_risk": 0.5,
        },
    )
    assert r_embed.status_code == 200, r_embed.text
    job = r_embed.json()
    assert job["strategy_used"] == "portfolio"
    assert job["portfolio_metadata"]["risk_tolerance"] == 0.5

    r_ext = client.post(
        "/extract3",
        json={"job_id": job["job_id"], "passphrase": "test-passphrase-123", "scenario": "clean"},
    )
    assert r_ext.status_code == 200
    ext = r_ext.json()
    assert ext["recovered"] is True
    assert ext["secret"] == "Markowitz E2E secret"
