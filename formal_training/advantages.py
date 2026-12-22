from __future__ import annotations

import os

import numpy as np

from .protocol import EXPERIMENT


def group_relative_advantage(costs, epsilon: float = EXPERIMENT.advantage_epsilon) -> np.ndarray:
    values = np.asarray(costs, dtype=np.float64)
    if values.shape != (EXPERIMENT.candidates_per_condition,) or not np.isfinite(values).all():
        raise ValueError("a conditioning group requires exactly eight finite costs")
    if values.var() <= EXPERIMENT.min_cost_variance:
        return np.zeros_like(values)
    return (values.mean() - values) / (values.std(ddof=0) + float(epsilon))


def token_advantages(token_costs, scalar_costs,
                     epsilon: float = EXPERIMENT.advantage_epsilon,
                     *, return_diagnostics: bool = False):
    q = np.asarray(token_costs, dtype=np.float64)
    d = np.asarray(scalar_costs, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != 8 or d.shape != (8,):
        raise ValueError("token attribution requires one K=8 group")
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite token costs")
    skipped = d.var() <= EXPERIMENT.min_cost_variance
    if skipped:
        result = np.zeros_like(q)
    else:
        result = (q.mean(axis=0, keepdims=True) - q) / (d.std(ddof=0) + float(epsilon))
    expected = group_relative_advantage(d, epsilon)
    if os.environ.get("TOPOFT_DEBUG_COST_INVARIANTS", "0").strip().lower() in {
        "1", "true", "yes", "on",
    } and not np.allclose(result.sum(axis=1), expected, atol=1e-5, rtol=1e-5):
        raise AssertionError("TopoFT token advantages do not sum to group advantages")
    if not return_diagnostics:
        return result
    absolute = np.abs(result)
    cost_mean = float(d.mean())
    cost_std = float(d.std(ddof=0))
    diagnostics = {
        "low_variance_skipped": bool(skipped),
        "scalar_costs": d.tolist(),
        "cost_mean": cost_mean,
        "cost_std": cost_std,
        "cost_variance": float(d.var(ddof=0)),
        "cost_range": float(np.ptp(d)),
        # CV uses this same group's eight sampled costs, without an epsilon
        # or a dataset/reference mean in its denominator. At zero mean it is
        # undefined; JSON null preserves that distinction from a zero CV.
        "cost_cv": cost_std / cost_mean if cost_mean != 0.0 else None,
        "group_advantages": expected.tolist(),
        "group_advantage_std": float(expected.std(ddof=0)),
        "token_count_per_candidate": int(q.shape[1]),
        "token_advantage_min": float(result.min()),
        "token_advantage_max": float(result.max()),
        "token_advantage_mean": float(result.mean()),
        "token_advantage_std": float(result.std(ddof=0)),
        "token_advantage_abs_max": float(absolute.max()),
        "token_advantage_abs_p50": float(np.quantile(absolute, 0.50)),
        "token_advantage_abs_p95": float(np.quantile(absolute, 0.95)),
        "token_advantage_abs_p99": float(np.quantile(absolute, 0.99)),
    }
    return result, diagnostics


def mesh_level_advantages(costs, token_counts) -> list[np.ndarray]:
    advantages = group_relative_advantage(costs)
    result = []
    for advantage, count in zip(advantages, token_counts, strict=True):
        if int(count) <= 0:
            raise ValueError("mesh-level attribution requires active tokens")
        result.append(np.full(int(count), advantage / int(count), dtype=np.float64))
    return result
