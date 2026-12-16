"""Markowitz Mean-Variance Portfolio Optimization for cross-modal payload allocation.

Solves:
    minimize  (1 - lambda) * V_norm(x) + lambda * D_norm(x)
    subject to sum(x_i) = 1,  0 <= x_i <= C_i / B
where:
    x = b / B
    V_norm(x) = (x^T Sigma x) / Tr(Sigma)
    D_norm(x) = 0.5 * ||x - w_cap||_2^2
    lambda in [0.0, 1.0] controls the trade-off between variance minimization (0.0)
    and capacity proportionality (1.0).

Note: Minimizing b^T Sigma b optimizes the modeled covariance proxy derived from
carrier complexity scores (and optional detector risks). It does not guarantee
undetectability against arbitrary neural steganalyzers.
"""
from dataclasses import dataclass
import itertools
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from src.portfolio.profiler import MultimodalTriadProfile
from src.portfolio.strategies import (
    AllocationError,
    AllocationPlan,
    CARRIER_ORDER,
    MultimodalCapacityExceededError,
    build_plan_from_bytes,
    extract_profile_capacities_and_scores,
    normalize_capacities,
    normalize_complexity_scores,
    shared_clamp_and_redistribute,
)


@dataclass(frozen=True)
class CovarianceValidationResult:
    matrix: np.ndarray
    was_regularized: bool
    original_min_eigenvalue: float
    notes: str


@dataclass(frozen=True)
class EfficientFrontierPoint:
    payload_bytes: int
    unnormalized_variance: float
    allocations: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "payload_bytes": self.payload_bytes,
            "unnormalized_variance": round(self.unnormalized_variance, 6),
            "allocations": self.allocations,
        }


def validate_and_regularize_covariance(
    matrix: np.ndarray, epsilon: float = 1e-6
) -> CovarianceValidationResult:
    """Symmetrize and apply spectral eigenvalue flooring to enforce positive definiteness."""
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"Covariance matrix must be (3, 3), got {mat.shape}")

    asym_norm = float(np.linalg.norm(mat - mat.T, ord=np.inf))
    was_asymmetric = asym_norm > 1e-8
    mat_sym = 0.5 * (mat + mat.T)

    eigenvalues, eigenvectors = np.linalg.eigh(mat_sym)
    original_min_eig = float(np.min(eigenvalues))
    needs_floor = original_min_eig < epsilon

    if needs_floor or was_asymmetric:
        floored = np.maximum(eigenvalues, epsilon)
        mat_pd = eigenvectors @ np.diag(floored) @ eigenvectors.T
        mat_pd = 0.5 * (mat_pd + mat_pd.T)
        parts = []
        if was_asymmetric:
            parts.append(f"Symmetrized matrix (asym={asym_norm:.2e}).")
        if needs_floor:
            parts.append(f"Floored min eigenvalue {original_min_eig:.2e} -> {epsilon:.2e}.")
        notes = " ".join(parts)
        was_reg = True
    else:
        mat_pd = mat_sym
        was_reg = False
        notes = "Symmetric positive-definite covariance; no regularization needed."

    return CovarianceValidationResult(
        matrix=mat_pd,
        was_regularized=was_reg,
        original_min_eigenvalue=original_min_eig,
        notes=notes,
    )


def build_covariance_matrix(
    triad_profile: MultimodalTriadProfile,
    use_detector_risks: bool = False,
) -> np.ndarray:
    """Construct diagonal covariance Sigma from complexity scores (and optional detector risks).

    Baseline per-carrier variance proxy: 1 / CS_i^2.
    When use_detector_risks=True and detector scores p_i in [0, 1] are available,
    variance scales smoothly by (1 + 4 * p_i^2) so riskier carriers attract stronger penalty.
    """
    scores = {
        "image": max(0.05, float(triad_profile.image.complexity_score)),
        "audio": max(0.05, float(triad_profile.audio.complexity_score)),
        "video": max(0.05, float(triad_profile.video.complexity_score)),
    }
    det = triad_profile.detector_risks or {}
    variances = []
    for c in CARRIER_ORDER:
        v = 1.0 / (scores[c] ** 2)
        if use_detector_risks and det.get(c) is not None:
            p = float(np.clip(det[c], 0.0, 1.0))
            v *= (1.0 + 4.0 * (p ** 2))
        variances.append(v)
    return np.diag(variances)


def find_feasible_polytope_vertices(
    net_caps: Dict[str, int], payload_len: int
) -> List[np.ndarray]:
    caps = np.array([net_caps[c] for c in CARRIER_ORDER], dtype=np.float64)
    if payload_len == 0:
        return [np.zeros(3, dtype=np.float64)]

    vertices: List[np.ndarray] = []
    for perm in itertools.permutations([0, 1, 2]):
        v = np.zeros(3, dtype=np.float64)
        rem = float(payload_len)
        for idx in perm:
            take = min(rem, caps[idx])
            v[idx] = take
            rem -= take
        if rem == 0.0 and not any(np.allclose(v, ex, atol=1e-4) for ex in vertices):
            vertices.append(v)
    return vertices or [np.zeros(3, dtype=np.float64)]


def solve_portfolio_continuous(
    net_caps: Dict[str, int],
    payload_len: int,
    risk_tolerance: float,
    sigma: np.ndarray,
) -> Tuple[np.ndarray, bool, str]:
    if payload_len == 0:
        return np.zeros(3, dtype=np.float64), True, "Zero payload."

    total_cap = sum(net_caps.values())
    if payload_len > total_cap:
        raise MultimodalCapacityExceededError(
            f"Payload {payload_len} exceeds net capacity {total_cap}."
        )

    tr_sigma = float(np.trace(sigma)) or 1.0
    w_cap = (
        np.array([net_caps[c] / total_cap for c in CARRIER_ORDER], dtype=np.float64)
        if total_cap > 0
        else np.array([1.0 / 3.0] * 3)
    )
    b_float = float(payload_len)
    bounds = [(0.0, min(1.0, float(net_caps[c]) / b_float)) for c in CARRIER_ORDER]
    lam = float(np.clip(risk_tolerance, 0.0, 1.0))

    def obj(x: np.ndarray) -> float:
        return (1.0 - lam) * (float(x @ sigma @ x) / tr_sigma) + lam * 0.5 * float(np.sum((x - w_cap) ** 2))

    def obj_grad(x: np.ndarray) -> np.ndarray:
        return (1.0 - lam) * ((2.0 * (sigma @ x)) / tr_sigma) + lam * (x - w_cap)

    x0 = np.clip(w_cap, [b[0] for b in bounds], [b[1] for b in bounds])
    x0 = x0 / np.sum(x0) if np.sum(x0) > 0 else np.array([1.0 / 3.0] * 3)

    res = minimize(
        obj,
        x0,
        jac=obj_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda x: np.ones(3)}],
        options={"ftol": 1e-9, "maxiter": 100, "disp": False},
    )

    if res.success:
        x_opt = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
        if np.sum(x_opt) > 0:
            x_opt = x_opt / np.sum(x_opt)
        return x_opt * b_float, True, str(res.message)

    return np.array(shared_clamp_and_redistribute(w_cap.tolist(), payload_len, net_caps), dtype=float), False, str(res.message)


def compute_feasible_variance_bounds(
    net_caps: Dict[str, int],
    payload_len: int,
    sigma: np.ndarray,
    v_min: Optional[float] = None,
) -> Tuple[float, float]:
    if payload_len == 0:
        return (0.0, 0.0)
    vertices = find_feasible_polytope_vertices(net_caps, payload_len)
    v_max = float(max(v @ sigma @ v for v in vertices))
    if v_min is None:
        cont_b, _, _ = solve_portfolio_continuous(net_caps, payload_len, 0.0, sigma)
        v_min = float(cont_b @ sigma @ cont_b)
    return float(v_min), float(max(v_max, v_min))


def compute_efficient_frontier(
    triad_profile: MultimodalTriadProfile,
    num_points: int = 12,
    sigma: Optional[np.ndarray] = None,
) -> List[EfficientFrontierPoint]:
    caps, _ = extract_profile_capacities_and_scores(triad_profile)
    net_caps = dict(zip(CARRIER_ORDER, caps))
    total = sum(caps)
    if total <= 0:
        return []

    cov = sigma if sigma is not None else build_covariance_matrix(triad_profile)
    sigma_pd = validate_and_regularize_covariance(cov).matrix

    pts = [EfficientFrontierPoint(payload_bytes=0, unnormalized_variance=0.0, allocations={c: 0 for c in CARRIER_ORDER})]
    steps = max(2, min(40, num_points))
    step_sz = max(1, total // steps)
    levels = list(range(step_sz, total, step_sz))
    if not levels or levels[-1] != total:
        levels.append(total)

    for b_step in levels:
        cont_b, _, _ = solve_portfolio_continuous(net_caps, b_step, 0.0, sigma_pd)
        disc_list = shared_clamp_and_redistribute(cont_b.tolist(), b_step, net_caps)
        b_vec = np.array(disc_list, dtype=np.float64)
        pts.append(EfficientFrontierPoint(
            payload_bytes=b_step,
            unnormalized_variance=float(b_vec @ sigma_pd @ b_vec),
            allocations=dict(zip(CARRIER_ORDER, disc_list)),
        ))
    return pts


class RiskPortfolioStrategy:
    def __init__(
        self,
        risk_tolerance: float = 0.5,
        covariance_matrix: Optional[np.ndarray] = None,
        use_detector_risks: bool = False,
    ) -> None:
        self._risk_tolerance = float(np.clip(risk_tolerance, 0.0, 1.0))
        self._custom_covariance = covariance_matrix
        self._use_detector_risks = use_detector_risks
        self.last_validation_result: Optional[CovarianceValidationResult] = None
        self.last_relative_risk: Optional[float] = None
        self.last_raw_variance: Optional[float] = None

    @property
    def strategy_name(self) -> str:
        return "portfolio"

    @property
    def risk_tolerance(self) -> float:
        return self._risk_tolerance

    def allocate(self, *args: Any, **kwargs: Any) -> Union[AllocationPlan, List[int]]:
        is_profile = (len(args) >= 2 and isinstance(args[1], MultimodalTriadProfile)) or (
            "triad_profile" in kwargs
        )
        if not is_profile:
            B = int(args[0]) if args else int(kwargs.get("B", 0))
            if B < 0:
                raise AllocationError(f"Payload length B cannot be negative: {B}")
            capacities = args[1] if len(args) > 1 else kwargs.get("capacities", [0, 0, 0])
            features = args[2] if len(args) > 2 else kwargs.get("features", None)
            caps = normalize_capacities(capacities)
            dict_caps = dict(zip(CARRIER_ORDER, caps))

            if self._custom_covariance is not None:
                cov_raw = self._custom_covariance
            elif isinstance(features, dict) and "covariance_matrix" in features:
                cov_raw = np.asarray(features["covariance_matrix"], dtype=np.float64)
            else:
                cs = normalize_complexity_scores(features)
                cov_raw = np.diag([1.0 / (c ** 2) for c in cs])

            sigma = validate_and_regularize_covariance(cov_raw).matrix
            lam = self._risk_tolerance
            if isinstance(features, dict):
                if "risk_tolerance" in features:
                    lam = float(np.clip(features["risk_tolerance"], 0.0, 1.0))
                elif "lambda" in features:
                    lam = float(np.clip(features["lambda"], 0.0, 1.0))
            if "risk_tolerance" in kwargs:
                lam = float(np.clip(kwargs["risk_tolerance"], 0.0, 1.0))

            cont_b, _, _ = solve_portfolio_continuous(dict_caps, B, lam, sigma)
            return shared_clamp_and_redistribute(cont_b.tolist(), B, caps)

        payload_len = int(args[0]) if args else int(kwargs["payload_len"])
        profile: MultimodalTriadProfile = args[1] if len(args) > 1 else kwargs["triad_profile"]
        cfg = (args[2] if len(args) > 2 else kwargs.get("weights_config")) or {}
        lam = self._risk_tolerance
        if "risk_tolerance" in cfg:
            lam = float(np.clip(cfg["risk_tolerance"], 0.0, 1.0))
        elif "lambda" in cfg:
            lam = float(np.clip(cfg["lambda"], 0.0, 1.0))

        caps, _ = extract_profile_capacities_and_scores(profile)
        net_caps = dict(zip(CARRIER_ORDER, caps))
        cov_raw = self._custom_covariance if self._custom_covariance is not None else build_covariance_matrix(
            profile, use_detector_risks=self._use_detector_risks
        )
        val_res = validate_and_regularize_covariance(cov_raw)
        sigma = val_res.matrix

        cont_b, _, _ = solve_portfolio_continuous(net_caps, payload_len, lam, sigma)
        b_list = shared_clamp_and_redistribute(cont_b.tolist(), payload_len, caps)
        b_vec = np.array(b_list, dtype=np.float64)
        raw_var = float(b_vec @ sigma @ b_vec)

        v_min, v_max = compute_feasible_variance_bounds(net_caps, payload_len, sigma)
        rel_risk = float(np.clip((raw_var - v_min) / (v_max - v_min), 0.0, 1.0)) if v_max > v_min else 0.0

        self.last_validation_result = val_res
        self.last_relative_risk = rel_risk
        self.last_raw_variance = raw_var

        frontier_pts = compute_efficient_frontier(profile, num_points=12, sigma=sigma)
        meta: Dict[str, Any] = {
            "risk_tolerance": lam,
            "relative_risk": round(rel_risk, 4),
            "unnormalized_variance": round(raw_var, 4),
            "v_min": round(v_min, 4),
            "v_max": round(v_max, 4),
            "covariance_matrix": [[round(float(sigma[i, j]), 4) for j in range(3)] for i in range(3)],
            "carrier_names": list(CARRIER_ORDER),
            "was_regularized": val_res.was_regularized,
            "original_min_eigenvalue": round(val_res.original_min_eigenvalue, 6),
            "notes": val_res.notes,
            "efficient_frontier": [pt.to_dict() for pt in frontier_pts],
        }
        weights = {CARRIER_ORDER[i]: (b_list[i] / payload_len if payload_len > 0 else 0.0) for i in range(3)}
        return build_plan_from_bytes(
            self.strategy_name, b_list, payload_len, profile, weights, portfolio_metadata=meta
        )
