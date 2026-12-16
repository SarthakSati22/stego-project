"""Independent statistical detectability, physical embedding rates, and portfolio telemetry."""
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.stats import chi2

from src.portfolio.profiler import MultimodalTriadProfile


def compute_carrier_embedding_rates(
    b_I: int,
    b_A: int,
    b_V: int,
    image_shape: Tuple[int, int],
    audio_samples: int,
    video_shape: Tuple[int, int, int],
) -> Dict[str, float]:
    """Compute per-carrier payload density (bits per spatial/temporal element)."""
    h_img, w_img = image_shape[:2]
    n_frames, h_vid, w_vid = video_shape[:3]
    return {
        "image_bpp": round((b_I * 8.0) / max(1, h_img * w_img), 5),
        "audio_bps": round((b_A * 8.0) / max(1, audio_samples), 5),
        "video_bppf": round((b_V * 8.0) / max(1, n_frames * h_vid * w_vid), 6),
    }


def evaluate_allocation_metrics(
    b_list: Sequence[int],
    payload_bytes: int,
    profile: MultimodalTriadProfile,
    sigma: np.ndarray,
    v_min: float,
    v_max: float,
) -> Dict[str, Any]:
    """Evaluate share breakdown, concentration flags, embedding rates, and modeled risk proxy."""
    b_I, b_A, b_V = int(b_list[0]), int(b_list[1]), int(b_list[2])
    denom = max(1, payload_bytes)
    shares_pct = [
        round((b_I / denom) * 100.0, 2) if payload_bytes > 0 else 0.0,
        round((b_A / denom) * 100.0, 2) if payload_bytes > 0 else 0.0,
        round((b_V / denom) * 100.0, 2) if payload_bytes > 0 else 0.0,
    ]
    max_share_pct = max(shares_pct) if payload_bytes > 0 else 0.0

    b_vec = np.array([b_I, b_A, b_V], dtype=np.float64)
    raw_var = float(b_vec @ sigma @ b_vec)
    rel_risk = float(np.clip((raw_var - v_min) / (v_max - v_min), 0.0, 1.0)) if v_max > v_min else 0.0

    rates = compute_carrier_embedding_rates(
        b_I,
        b_A,
        b_V,
        (profile.image.height, profile.image.width),
        profile.audio.total_samples,
        (profile.video.num_frames, profile.video.height, profile.video.width),
    )

    return {
        "image_bytes": b_I,
        "audio_bytes": b_A,
        "video_bytes": b_V,
        "share_image_pct": shares_pct[0],
        "share_audio_pct": shares_pct[1],
        "share_video_pct": shares_pct[2],
        "max_share_pct": max_share_pct,
        "concentrated_over_90pct": bool(max_share_pct > 90.0),
        "modeled_risk_proxy": round(raw_var, 4),
        "relative_risk_index": round(rel_risk, 4),
        **rates,
    }


def analyze_image_chi_square(img: np.ndarray) -> Dict[str, float]:
    """Execute Westfeld's Chi-Square PoV test on uint8 grayscale or RGB image array."""
    flat = np.asarray(img, dtype=np.uint8).ravel()
    hist, _ = np.histogram(flat, bins=256, range=(0, 256))
    chi2_stat = 0.0
    valid_pairs = 0

    for k in range(128):
        pair_sum = int(hist[2 * k]) + int(hist[2 * k + 1])
        if pair_sum > 5:
            expected = pair_sum / 2.0
            chi2_stat += ((float(hist[2 * k]) - expected) ** 2) / expected
            valid_pairs += 1

    if valid_pairs > 1:
        df = valid_pairs - 1
        p_val = float(np.clip(1.0 - chi2.cdf(chi2_stat, df), 0.0, 1.0))
    else:
        df = 1
        p_val = 1.0

    return {
        "chi2_stat": round(float(chi2_stat), 3),
        "degrees_of_freedom": int(df),
        "p_value": round(p_val, 4),
        "stego_prob": round(1.0 - p_val, 4),
    }


def analyze_audio_sample_pairs(samples: np.ndarray) -> Dict[str, float]:
    """Sample-pair LSB parity and difference symmetry diagnostics on int16 audio."""
    arr = np.asarray(samples, dtype=np.int16)
    if len(arr) < 10:
        return {"lsb_one_ratio": 0.5, "sample_pair_diff_var": 0.0, "parity_bias": 0.0}
    lsb_ratio = float(np.mean(arr & 1))
    diffs = np.diff(arr.astype(np.float64))
    return {
        "lsb_one_ratio": round(lsb_ratio, 4),
        "sample_pair_diff_var": round(float(np.var(diffs)), 2),
        "parity_bias": round(abs(lsb_ratio - 0.5), 4),
    }
