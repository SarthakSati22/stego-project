"""Unified 8-strategy multimodal payload allocation engine and integer conservation utilities.

Every strategy supports BOTH:
1. Raw common interface: `allocate(B, capacities, features=None) -> [b_I, b_A, b_V]`
2. Structured profile interface: `allocate(payload_len, triad_profile, weights_config=None) -> AllocationPlan`

All strategies route their continuous/weight allocations through `shared_clamp_and_redistribute`,
guaranteeing:
    - Exact conservation: sum(b_i) == B
    - Zero capacity overflow: 0 <= b_i <= C_i for all carriers
    - Deterministic Largest-Remainder (Hamilton) integer rounding
"""
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from src.portfolio.profiler import MultimodalTriadProfile

CARRIER_ORDER: Tuple[str, str, str] = ("image", "audio", "video")

STRATEGY_CATALOG: List[Dict[str, Any]] = [
    {
        "key": "fixed",
        "name": "Fixed Baseline",
        "paradigm": "Uniform Water-Filling",
        "description": "Equal 1/3 split with overflow redistribution across active carriers.",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": False,
    },
    {
        "key": "capacity_proportional",
        "name": "Capacity-Proportional",
        "paradigm": "Linear Heuristic",
        "description": "Allocates payload strictly proportional to net carrier capacities (b_i ~ C_i).",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": False,
    },
    {
        "key": "adaptive",
        "name": "Adaptive Feature-Weighted",
        "paradigm": "Signal & Capacity Heuristic",
        "description": "Weights carrier complexity scores against log2(1 + C_i) capacity.",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": False,
    },
    {
        "key": "square_root_law",
        "name": "Square-Root-Law (Ker)",
        "paradigm": "Asymptotic Scaling",
        "description": "Allocates proportional to sqrt(C_i) following Ker's square-root law.",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": False,
    },
    {
        "key": "random_key_seeded",
        "name": "Random Key-Seeded",
        "paradigm": "Cryptographic PRNG",
        "description": "Deterministic PRNG split seeded cleanly; respects capacity bounds.",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": True,
    },
    {
        "key": "max_complexity_greedy",
        "name": "Max-Complexity Greedy",
        "paradigm": "Greedy Saturation",
        "description": "Fills the highest-complexity carrier completely before moving to the next.",
        "is_qp": False,
        "is_novel": False,
        "concentration_warning": True,
    },
    {
        "key": "minimax_risk",
        "name": "Minimax Risk",
        "paradigm": "Worst-Case SLSQP",
        "description": "Minimizes the peak per-carrier risk term sigma_ii * x_i^2.",
        "is_qp": True,
        "is_novel": False,
        "concentration_warning": False,
    },
    {
        "key": "portfolio",
        "name": "Portfolio (Markowitz)",
        "paradigm": "Mean-Variance QP (SLSQP)",
        "description": "Solves convex risk-capacity trade-off with tunable lambda in [0, 1].",
        "is_qp": True,
        "is_novel": True,
        "concentration_warning": False,
    },
]


class AllocationError(Exception):
    """Base exception for payload allocation errors."""


class MultimodalCapacityExceededError(AllocationError):
    """Raised when payload size B exceeds total usable carrier capacity."""


class InvalidStrategyError(AllocationError):
    """Raised when an unknown strategy identifier is requested."""


@dataclass(frozen=True)
class CarrierAllocation:
    carrier_type: str
    payload_bytes: int
    carrier_net_capacity_bytes: int
    utilization_ratio: float
    complexity_score: float
    weight: float
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AllocationPlan:
    strategy_name: str
    total_payload_bytes: int
    total_net_capacity_bytes: int
    overall_utilization_ratio: float
    allocations: Dict[str, CarrierAllocation]
    slice_offsets: Dict[str, Tuple[int, int]]
    portfolio_metadata: Optional[Dict[str, Any]] = None

    def as_shares(self) -> Dict[str, float]:
        """Return fractional share dict keyed by ('audio', 'video', 'image') for pipeline3."""
        total = max(1, self.total_payload_bytes)
        return {c: self.allocations[c].payload_bytes / total for c in ("audio", "video", "image")}

    def as_byte_lengths(self) -> List[int]:
        """Return exact integer lengths ordered as CARRIER_ORDER [image, audio, video]."""
        return [self.allocations[c].payload_bytes for c in CARRIER_ORDER]

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "strategy_name": self.strategy_name,
            "total_payload_bytes": self.total_payload_bytes,
            "total_net_capacity_bytes": self.total_net_capacity_bytes,
            "overall_utilization_ratio": self.overall_utilization_ratio,
            "allocations": {k: v.to_dict() for k, v in self.allocations.items()},
            "slice_offsets": {k: list(v) for k, v in self.slice_offsets.items()},
        }
        if self.portfolio_metadata is not None:
            out["portfolio_metadata"] = self.portfolio_metadata
        return out


def normalize_capacities(capacities: Union[Sequence[int], Dict[str, int]]) -> List[int]:
    if isinstance(capacities, dict):
        return [
            int(capacities.get("image", 0)),
            int(capacities.get("audio", 0)),
            int(capacities.get("video", 0)),
        ]
    caps = [int(c) for c in capacities]
    if len(caps) < 3:
        caps = caps + [0] * (3 - len(caps))
    return caps[:3]


def normalize_complexity_scores(
    features: Optional[Union[Dict[str, Any], Sequence[float]]]
) -> List[float]:
    if features is None:
        return [0.5, 0.5, 0.5]
    if isinstance(features, (list, tuple)):
        scores = [float(x) for x in features[:3]]
        if len(scores) < 3:
            scores = scores + [0.5] * (3 - len(scores))
        return [max(0.05, min(1.0, s)) for s in scores]
    if isinstance(features, dict):
        if "complexity_scores" in features:
            cs = features["complexity_scores"]
            if isinstance(cs, dict):
                return [
                    max(0.05, min(1.0, float(cs.get(c, 0.5))))
                    for c in CARRIER_ORDER
                ]
            if isinstance(cs, (list, tuple)):
                return [max(0.05, min(1.0, float(x))) for x in cs[:3]]
        out = []
        for c in CARRIER_ORDER:
            val = features.get(c, 0.5)
            if isinstance(val, dict):
                val = val.get("complexity_score", 0.5)
            out.append(max(0.05, min(1.0, float(val))))
        return out
    return [0.5, 0.5, 0.5]


def shared_clamp_and_redistribute(
    raw_shares: Sequence[float],
    B: int,
    capacities: Union[Sequence[int], Dict[str, int]],
) -> List[int]:
    """Clamp shares to [0, C_i], water-fill overflow, and discretize via Hamilton rounding."""
    if B < 0:
        raise AllocationError(f"Payload length B cannot be negative: {B}")
    caps = normalize_capacities(capacities)
    for idx, c in enumerate(caps):
        if c < 0:
            raise AllocationError(f"Carrier capacity cannot be negative: index={idx}, val={c}")

    total_cap = sum(caps)
    if B > total_cap:
        raise MultimodalCapacityExceededError(
            f"Payload of {B} bytes exceeds combined capacity {total_cap} bytes {caps}."
        )
    if B == 0:
        return [0, 0, 0]

    n = len(caps)
    shares = [float(s) for s in raw_shares] if raw_shares else [1.0] * n
    if len(shares) < n:
        shares = shares + [1.0] * (n - len(shares))
    shares = shares[:n]

    if sum(max(0.0, s) for s in shares) <= 0.0:
        shares = [float(c) for c in caps]

    allocated = [0.0] * n
    unallocated = float(B)
    active = [i for i in range(n) if caps[i] > 0]
    weights = [max(0.0, shares[i]) for i in range(n)]

    while unallocated > 1e-9 and active:
        sum_w = sum(weights[i] for i in active)
        if sum_w <= 1e-12:
            eq = unallocated / len(active)
            props = {i: eq for i in active}
        else:
            props = {i: (weights[i] / sum_w) * unallocated for i in active}

        clamped_any = False
        for i in list(active):
            if allocated[i] + props[i] >= caps[i] - 1e-9:
                delta = caps[i] - allocated[i]
                allocated[i] = float(caps[i])
                unallocated -= delta
                active.remove(i)
                clamped_any = True

        if not clamped_any:
            for i in active:
                allocated[i] += props[i]
            unallocated = 0.0
            break

    floored = [min(caps[i], max(0, int(math.floor(allocated[i])))) for i in range(n)]
    deficit = B - sum(floored)

    if deficit > 0:
        residuals = sorted(
            ((allocated[i] - floored[i], -i, i) for i in range(n) if floored[i] < caps[i]),
            reverse=True,
        )
        for _, _, idx in residuals:
            if deficit == 0:
                break
            floored[idx] += 1
            deficit -= 1
        if deficit > 0:
            for idx in range(n):
                take = min(deficit, caps[idx] - floored[idx])
                floored[idx] += take
                deficit -= take
                if deficit == 0:
                    break
    elif deficit < 0:
        excess = -deficit
        residuals = sorted(
            ((allocated[i] - floored[i], i) for i in range(n) if floored[i] > 0)
        )
        for _, idx in residuals:
            if excess == 0:
                break
            take = min(excess, floored[idx])
            floored[idx] -= take
            excess -= take

    if sum(floored) != B or any(floored[i] > caps[i] or floored[i] < 0 for i in range(n)):
        raise AllocationError(f"Invariant violation in allocation discretization: {floored} for B={B}")
    return floored


def extract_profile_capacities_and_scores(
    triad_profile: MultimodalTriadProfile,
) -> Tuple[List[int], List[float]]:
    caps = [
        triad_profile.image.max_usable_payload_bytes,
        triad_profile.audio.max_usable_payload_bytes,
        triad_profile.video.max_usable_payload_bytes,
    ]
    scores = [
        triad_profile.image.complexity_score,
        triad_profile.audio.complexity_score,
        triad_profile.video.complexity_score,
    ]
    return caps, scores


def build_plan_from_bytes(
    strategy_name: str,
    bytes_list: List[int],
    payload_len: int,
    triad_profile: MultimodalTriadProfile,
    weights_dict: Optional[Dict[str, float]] = None,
    portfolio_metadata: Optional[Dict[str, Any]] = None,
) -> AllocationPlan:
    caps, scores = extract_profile_capacities_and_scores(triad_profile)
    total_cap = sum(caps)
    allocations: Dict[str, CarrierAllocation] = {}
    slice_offsets: Dict[str, Tuple[int, int]] = {}
    offset = 0

    for i, c in enumerate(CARRIER_ORDER):
        b = int(bytes_list[i])
        cap = int(caps[i])
        util = round(b / cap, 4) if cap > 0 else 0.0
        pct = round((b / payload_len) * 100.0, 1) if payload_len > 0 else 0.0
        w = round(weights_dict.get(c, b / max(1, payload_len)), 3) if weights_dict else (
            round(b / payload_len, 3) if payload_len > 0 else 0.0
        )
        slice_offsets[c] = (offset, offset + b)
        offset += b
        allocations[c] = CarrierAllocation(
            carrier_type=c,
            payload_bytes=b,
            carrier_net_capacity_bytes=cap,
            utilization_ratio=util,
            complexity_score=scores[i],
            weight=w,
            reason=f"Allocated {b} B ({pct}%) via {strategy_name}.",
        )

    overall_util = round(payload_len / total_cap, 4) if total_cap > 0 else 0.0
    return AllocationPlan(
        strategy_name=strategy_name,
        total_payload_bytes=payload_len,
        total_net_capacity_bytes=total_cap,
        overall_utilization_ratio=overall_util,
        allocations=allocations,
        slice_offsets=slice_offsets,
        portfolio_metadata=portfolio_metadata,
    )


class BaseAllocationStrategy(ABC):
    @property
    @abstractmethod
    def strategy_name(self) -> str: ...

    @abstractmethod
    def _compute_raw_shares(
        self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]
    ) -> List[float]: ...

    def allocate(self, *args: Any, **kwargs: Any) -> Union[AllocationPlan, List[int]]:
        """Dispatch cleanly to either full AllocationPlan or raw [b_I, b_A, b_V] list."""
        is_profile = (len(args) >= 2 and isinstance(args[1], MultimodalTriadProfile)) or (
            "triad_profile" in kwargs
        )
        if is_profile:
            payload_len = int(args[0]) if args else int(kwargs["payload_len"])
            profile: MultimodalTriadProfile = args[1] if len(args) > 1 else kwargs["triad_profile"]
            cfg = (args[2] if len(args) > 2 else kwargs.get("weights_config")) or {}
            caps, scores = extract_profile_capacities_and_scores(profile)
            raw = self._compute_raw_shares(payload_len, caps, scores, cfg)
            b_list = shared_clamp_and_redistribute(raw, payload_len, caps)
            s_sum = sum(max(0.0, r) for r in raw)
            weights = {
                CARRIER_ORDER[i]: (max(0.0, raw[i]) / s_sum if s_sum > 0 else 0.0)
                for i in range(3)
            }
            return build_plan_from_bytes(self.strategy_name, b_list, payload_len, profile, weights)

        B = int(args[0]) if args else int(kwargs.get("B", 0))
        capacities = args[1] if len(args) > 1 else kwargs.get("capacities", [0, 0, 0])
        features = args[2] if len(args) > 2 else kwargs.get("features", None)
        cfg = features if isinstance(features, dict) else {}
        if "seed" in kwargs:
            cfg = {**cfg, "seed": kwargs["seed"]}
        caps = normalize_capacities(capacities)
        scores = normalize_complexity_scores(features)
        raw = self._compute_raw_shares(B, caps, scores, cfg)
        return shared_clamp_and_redistribute(raw, B, caps)


class FixedBaselineStrategy(BaseAllocationStrategy):
    @property
    def strategy_name(self) -> str:
        return "fixed"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        return [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]


class CapacityProportionalStrategy(BaseAllocationStrategy):
    @property
    def strategy_name(self) -> str:
        return "capacity_proportional"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        return [float(c) for c in caps]


class AdaptiveFeatureStrategy(BaseAllocationStrategy):
    @property
    def strategy_name(self) -> str:
        return "adaptive"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        alphas = [max(0.1, float(config.get(c, 1.0))) for c in CARRIER_ORDER]
        return [
            alphas[i] * scores[i] * math.log2(1.0 + caps[i]) if caps[i] > 0 else 0.0
            for i in range(3)
        ]


class SquareRootLawStrategy(BaseAllocationStrategy):
    @property
    def strategy_name(self) -> str:
        return "square_root_law"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        return [math.sqrt(max(0, c)) for c in caps]


class RandomKeySeededStrategy(BaseAllocationStrategy):
    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    @property
    def strategy_name(self) -> str:
        return "random_key_seeded"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        seed = int(config.get("seed", self.seed))
        rng = np.random.default_rng(seed)
        return rng.uniform(0.1, 1.0, size=3).tolist()


class MaxComplexityGreedyStrategy(BaseAllocationStrategy):
    @property
    def strategy_name(self) -> str:
        return "max_complexity_greedy"

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        if B <= 0:
            return [0.0, 0.0, 0.0]
        if B > sum(caps):
            return [float(c) for c in caps]
        order = sorted(range(3), key=lambda i: (scores[i], caps[i]), reverse=True)
        raw = [0.0, 0.0, 0.0]
        rem = B
        for idx in order:
            take = min(rem, caps[idx])
            raw[idx] = float(take)
            rem -= take
        return raw


class MinimaxRiskStrategy(BaseAllocationStrategy):
    """Minimizes worst-case per-carrier quadratic risk: min_x max_i (sigma_ii * x_i^2)."""

    def __init__(self, covariance_matrix: Optional[np.ndarray] = None) -> None:
        self.custom_covariance = covariance_matrix

    @property
    def strategy_name(self) -> str:
        return "minimax_risk"

    def _extract_sigma(self, scores: List[float], config: Dict[str, Any]) -> np.ndarray:
        if self.custom_covariance is not None:
            return np.asarray(self.custom_covariance, dtype=np.float64)
        if "covariance_matrix" in config:
            cov = np.asarray(config["covariance_matrix"], dtype=np.float64)
            if cov.shape == (3, 3):
                return cov
        return np.diag([1.0 / (max(0.05, c) ** 2) for c in scores])

    def _compute_raw_shares(self, B: int, caps: List[int], scores: List[float], config: Dict[str, Any]) -> List[float]:
        if B <= 0:
            return [0.0, 0.0, 0.0]
        if B > sum(caps):
            raise MultimodalCapacityExceededError(f"Payload {B} exceeds total capacity {sum(caps)}.")

        sigma = self._extract_sigma(scores, config)
        sig_diag = np.array([max(1e-6, float(sigma[i, i])) for i in range(3)], dtype=np.float64)
        w_analytic = (1.0 / np.sqrt(sig_diag))
        w_analytic /= np.sum(w_analytic)

        b_float = float(B)
        bounds = [(0.0, min(1.0, float(caps[i]) / b_float)) for i in range(3)] + [(0.0, None)]

        eq_cons = {
            "type": "eq",
            "fun": lambda z: np.sum(z[:3]) - 1.0,
            "jac": lambda z: np.array([1.0, 1.0, 1.0, 0.0]),
        }
        ineq_cons = [
            {
                "type": "ineq",
                "fun": lambda z, i=i: z[3] - sig_diag[i] * (z[i] ** 2),
                "jac": lambda z, i=i: np.array([
                    -2.0 * sig_diag[i] * z[i] if k == i else (1.0 if k == 3 else 0.0)
                    for k in range(4)
                ]),
            }
            for i in range(3)
        ]

        x0 = np.clip(w_analytic, [b[0] for b in bounds[:3]], [b[1] for b in bounds[:3]])
        x0 = x0 / np.sum(x0) if np.sum(x0) > 0 else np.array([1.0 / 3.0] * 3)
        z0 = np.array([x0[0], x0[1], x0[2], float(np.max(sig_diag * (x0 ** 2)))])

        res = minimize(
            lambda z: float(z[3]),
            z0,
            jac=lambda z: np.array([0.0, 0.0, 0.0, 1.0]),
            method="SLSQP",
            bounds=bounds,
            constraints=[eq_cons] + ineq_cons,
            options={"ftol": 1e-9, "maxiter": 100, "disp": False},
        )
        if res.success:
            x_opt = np.clip(res.x[:3], [b[0] for b in bounds[:3]], [b[1] for b in bounds[:3]])
            if np.sum(x_opt) > 0:
                x_opt = x_opt / np.sum(x_opt)
            return (x_opt * b_float).tolist()
        return (x0 * b_float).tolist()


def get_allocation_strategy(strategy_name: str, **kwargs: Any) -> Any:
    """Resolve strategy key to its implementation instance."""
    key = str(strategy_name).strip().lower()
    if key == "fixed":
        return FixedBaselineStrategy()
    if key == "capacity_proportional":
        return CapacityProportionalStrategy()
    if key == "adaptive":
        return AdaptiveFeatureStrategy()
    if key in ("square_root_law", "square_root", "sqrt"):
        return SquareRootLawStrategy()
    if key in ("random_key_seeded", "random_key", "random"):
        return RandomKeySeededStrategy(seed=kwargs.get("seed", 42))
    if key in ("max_complexity_greedy", "greedy", "max_cs"):
        return MaxComplexityGreedyStrategy()
    if key in ("minimax_risk", "minimax"):
        return MinimaxRiskStrategy(covariance_matrix=kwargs.get("covariance_matrix"))
    if key in ("portfolio", "risk_portfolio", "markowitz"):
        from src.portfolio.risk_portfolio import RiskPortfolioStrategy
        return RiskPortfolioStrategy(
            risk_tolerance=kwargs.get("risk_tolerance", 0.5),
            covariance_matrix=kwargs.get("covariance_matrix"),
        )
    raise InvalidStrategyError(f"Unknown allocation strategy: '{strategy_name}'")
