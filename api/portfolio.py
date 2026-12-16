"""Portfolio optimization and 8-strategy comparison API routes."""
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from api.main import DATA_ROOT, load_clip
from src.audio import stft_embed as A
from src.crossmodal import image_carrier as I
from src.crossmodal.pipeline3 import KEYS
from src.crypto.secret import NONCE_LEN, TAG_LEN
from src.portfolio.detectability import evaluate_allocation_metrics
from src.portfolio.profiler import profile_clip_triad
from src.portfolio.risk_portfolio import (
    RiskPortfolioStrategy,
    build_covariance_matrix,
    compute_efficient_frontier,
    compute_feasible_variance_bounds,
    validate_and_regularize_covariance,
)
from src.portfolio.strategies import (
    CARRIER_ORDER,
    STRATEGY_CATALOG,
    get_allocation_strategy,
)
from src.steganalysis.features import audio_features, video_features
from src.video import dct_embed as VS
from src.video import motion_embed as VM

router = APIRouter(prefix="/portfolio")


class AnalyzeClipRequest(BaseModel):
    clip_id: str
    video_mode: str = "standard"
    use_detector_risks: bool = False


class CompareClipRequest(BaseModel):
    clip_id: str
    payload_bytes: Optional[int] = Field(default=None, ge=1, le=512)
    secret: Optional[str] = Field(default=None, max_length=96)
    lambda_risk: float = Field(default=0.5, ge=0.0, le=1.0)
    video_mode: str = "standard"
    use_detector_risks: bool = False


def _load_clip_triad_arrays(clip_id: str):
    audio, frames = load_clip(clip_id)
    raw = DATA_ROOT / "data" / "raw" / f"{clip_id}.flv"
    if not raw.exists():
        raise HTTPException(
            400,
            f"Original source clip needed for image carrier (missing {raw.name} in data/raw)",
        )
    still = I.load_still(str(raw))
    return audio, frames, still


def _optional_detector_risks(audio, frames, still, video_mode: str) -> Optional[Dict[str, Optional[float]]]:
    det_path = DATA_ROOT / "results" / "detectors.pkl"
    if not det_path.exists():
        return None
    try:
        from src.crossmodal.riskshare import load_detectors
        dets = load_detectors(str(det_path), str(DATA_ROOT / "results" / "image_detector.pkl"))
        bits = np.random.default_rng(0).integers(0, 2, 128).astype(np.uint8)
        vid = VM if video_mode == "motion" else VS
        sa = A.embed(audio, bits, KEYS["audio"])
        sv = vid.embed(frames, bits, KEYS["video"])
        p_a = float(dets["audio"].score(np.asarray(audio_features(sa))[None, :])[0])
        p_v = float(dets["video"].score(np.asarray(video_features(sv))[None, :])[0])
        p_i = None
        if dets.get("image") is not None:
            from src.crossmodal.image_features import image_features
            si = I.embed(still, bits, KEYS["image"])
            p_i = float(dets["image"].score(np.asarray(image_features(si))[None, :])[0])
        return {"audio": round(p_a, 4), "video": round(p_v, 4), "image": round(p_i, 4) if p_i is not None else None}
    except Exception:
        return None


@router.get("/strategies")
def list_portfolio_strategies():
    """Return all 8 payload allocation paradigms with mathematical and risk metadata."""
    return {"strategies": STRATEGY_CATALOG}


@router.post("/analyze")
def analyze_clip_triad(req: AnalyzeClipRequest):
    """Profile a CREMA-D clip triad (Image, Audio, Video) and build regularized Sigma."""
    if req.video_mode not in ("standard", "motion"):
        raise HTTPException(400, "video_mode must be 'standard' or 'motion'")
    audio, frames, still = _load_clip_triad_arrays(req.clip_id)
    det_risks = _optional_detector_risks(audio, frames, still, req.video_mode) if req.use_detector_risks else None
    profile = profile_clip_triad(audio, frames, still, video_mode=req.video_mode, detector_risks=det_risks)

    sigma_raw = build_covariance_matrix(profile, use_detector_risks=req.use_detector_risks)
    val_res = validate_and_regularize_covariance(sigma_raw)
    return {
        "clip_id": req.clip_id,
        "video_mode": req.video_mode,
        "profile": profile.to_dict(),
        "covariance_matrix": [[round(float(val_res.matrix[i, j]), 4) for j in range(3)] for i in range(3)],
        "was_regularized": val_res.was_regularized,
        "original_min_eigenvalue": round(val_res.original_min_eigenvalue, 6),
        "covariance_notes": val_res.notes,
    }


@router.post("/compare")
def compare_strategies(req: CompareClipRequest):
    """Run all 8 allocation strategies plus Markowitz lambda sweep on identical inputs."""
    if req.video_mode not in ("standard", "motion"):
        raise HTTPException(400, "video_mode must be 'standard' or 'motion'")

    audio, frames, still = _load_clip_triad_arrays(req.clip_id)
    det_risks = _optional_detector_risks(audio, frames, still, req.video_mode) if req.use_detector_risks else None
    profile = profile_clip_triad(audio, frames, still, video_mode=req.video_mode, detector_risks=det_risks)

    if req.payload_bytes is not None:
        target_bytes = int(req.payload_bytes)
    elif req.secret is not None:
        target_bytes = len(req.secret.encode()) + NONCE_LEN + TAG_LEN
    else:
        target_bytes = 64 + NONCE_LEN + TAG_LEN  # default 92-byte AEAD frame

    net_caps = {
        "image": profile.image.max_usable_payload_bytes,
        "audio": profile.audio.max_usable_payload_bytes,
        "video": profile.video.max_usable_payload_bytes,
    }
    sigma = validate_and_regularize_covariance(
        build_covariance_matrix(profile, use_detector_risks=req.use_detector_risks)
    ).matrix
    v_min, v_max = compute_feasible_variance_bounds(net_caps, target_bytes, sigma)

    runs: List[Dict[str, Any]] = [
        {"key": "fixed", "label": "Fixed Baseline (1/3 Split)", "paradigm": "Uniform Water-Filling", "lambda_val": None, "is_novel": False, "concentration_warning": False},
        {"key": "capacity_proportional", "label": "Capacity-Proportional", "paradigm": "Linear Heuristic", "lambda_val": None, "is_novel": False, "concentration_warning": False},
        {"key": "adaptive", "label": "Adaptive Feature-Weighted", "paradigm": "Complexity x log2(C_i)", "lambda_val": None, "is_novel": False, "concentration_warning": False},
        {"key": "square_root_law", "label": "Square-Root-Law (Ker)", "paradigm": "sqrt(C_i) Asymptotic", "lambda_val": None, "is_novel": False, "concentration_warning": False},
        {"key": "random_key_seeded", "label": "Random Key-Seeded (seed=42)", "paradigm": "PRNG Allocation", "lambda_val": None, "is_novel": False, "concentration_warning": True},
        {"key": "max_complexity_greedy", "label": "Max-Complexity Greedy", "paradigm": "Greedy Saturation", "lambda_val": None, "is_novel": False, "concentration_warning": True},
        {"key": "minimax_risk", "label": "Minimax Risk", "paradigm": "Worst-Case SLSQP", "lambda_val": None, "is_novel": False, "concentration_warning": False},
        {"key": "portfolio", "label": "Portfolio (Markowitz λ=0.00)", "paradigm": "Mean-Variance QP", "lambda_val": 0.0, "is_novel": True, "concentration_warning": False},
        {"key": "portfolio", "label": "Portfolio (Markowitz λ=0.50)", "paradigm": "Mean-Variance QP", "lambda_val": 0.5, "is_novel": True, "concentration_warning": False},
        {"key": "portfolio", "label": "Portfolio (Markowitz λ=1.00)", "paradigm": "Mean-Variance QP", "lambda_val": 1.0, "is_novel": True, "concentration_warning": False},
    ]

    user_lam = round(float(req.lambda_risk), 2)
    if user_lam not in (0.0, 0.5, 1.0):
        runs.append({
            "key": "portfolio",
            "label": f"Portfolio (Selected λ={user_lam:.2f})",
            "paradigm": "Mean-Variance QP",
            "lambda_val": user_lam,
            "is_novel": True,
            "concentration_warning": False,
        })

    rows: List[Dict[str, Any]] = []
    for item in runs:
        try:
            kwargs: Dict[str, Any] = {}
            if item["key"] == "portfolio":
                kwargs = {
                    "risk_tolerance": item["lambda_val"],
                    "covariance_matrix": sigma,
                }
            elif item["key"] == "minimax_risk":
                kwargs = {"covariance_matrix": sigma}
            strat = get_allocation_strategy(item["key"], **kwargs)
            plan = strat.allocate(target_bytes, profile)
            b_list = plan.as_byte_lengths()
            metrics = evaluate_allocation_metrics(b_list, target_bytes, profile, sigma, v_min, v_max)
            rows.append({
                "strategy_key": item["key"],
                "strategy_name": item["label"],
                "paradigm": item["paradigm"],
                "lambda_param": item["lambda_val"],
                "is_novel": item["is_novel"],
                "operational_warning": item["concentration_warning"],
                "status": "success",
                "error": None,
                **metrics,
            })
        except Exception as exc:
            rows.append({
                "strategy_key": item["key"],
                "strategy_name": item["label"],
                "paradigm": item["paradigm"],
                "lambda_param": item["lambda_val"],
                "is_novel": item["is_novel"],
                "operational_warning": item["concentration_warning"],
                "status": "error",
                "error": str(exc),
                "image_bytes": None,
                "audio_bytes": None,
                "video_bytes": None,
                "share_image_pct": None,
                "share_audio_pct": None,
                "share_video_pct": None,
                "max_share_pct": None,
                "concentrated_over_90pct": False,
                "modeled_risk_proxy": None,
                "relative_risk_index": None,
                "image_bpp": None,
                "audio_bps": None,
                "video_bppf": None,
            })

    frontier = [pt.to_dict() for pt in compute_efficient_frontier(profile, num_points=14, sigma=sigma)]
    # Evaluate user's current operating point on the frontier plot
    active_port = RiskPortfolioStrategy(risk_tolerance=req.lambda_risk, covariance_matrix=sigma)
    active_plan = active_port.allocate(target_bytes, profile)

    return {
        "clip_id": req.clip_id,
        "video_mode": req.video_mode,
        "payload_bytes": target_bytes,
        "total_net_capacity_bytes": profile.total_usable_capacity_bytes,
        "net_capacities": net_caps,
        "complexity_scores": {
            "image": profile.image.complexity_score,
            "audio": profile.audio.complexity_score,
            "video": profile.video.complexity_score,
        },
        "v_min": round(v_min, 4),
        "v_max": round(v_max, 4),
        "covariance_matrix": [[round(float(sigma[i, j]), 4) for j in range(3)] for i in range(3)],
        "efficient_frontier": frontier,
        "active_portfolio": active_plan.to_dict(),
        "rows": rows,
        "limitation_note": (
            "Modeled Risk Proxy (b^T Sigma b) reflects the optimizer's internal complexity-derived objective "
            "and is not an empirical deep-learning steganalysis detection rate."
        ),
    }


@router.post("/profile_custom")
async def profile_custom_image(file: UploadFile = File(...)):
    """Profile spatial complexity of a user-uploaded still image for research inspection."""
    data = await file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise HTTPException(400, "Invalid image file.")
    from src.portfolio.profiler import profile_image_array
    prof = profile_image_array(img)
    return prof.to_dict()
