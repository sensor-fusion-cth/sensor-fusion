"""Error and consistency measures (provided)."""

from __future__ import annotations

import numpy as np

from bayes_filter.gaussian import GaussianSequence
from bayes_filter.utils import as_sequence


def rmse(estimates, truth, dims=None) -> float:
    """Root mean squared error  sqrt( mean_k ||x̂_k − x_k||² ), over the components ``dims`` (default all).

    Args:
        estimates: Estimated states (K, n), or a GaussianSequence / result (its means are used)
        truth: True states (K, n)
        dims: Optional list of state components, e.g. [0, 1] for the position
    """
    est = _means(estimates)
    err = est - as_sequence(truth, "truth")
    if dims is not None:
        err = err[:, dims]
    return float(np.sqrt(np.mean(np.sum(err**2, axis=1))))


def nees(estimates, truth) -> np.ndarray:
    """Normalized estimation error squared  (x_k − x̂_k)ᵀ P_k⁻¹ (x_k − x̂_k), shape (K,).

    For a consistent filter it is χ²-distributed with n degrees of freedom (mean n).
    """
    seq = _sequence(estimates)
    err = as_sequence(truth, "truth") - seq.mean
    return np.einsum("ki,ki->k", err, np.linalg.solve(seq.cov, err[..., None])[..., 0])


def nis(result) -> np.ndarray:
    """Normalized innovation squared  v_kᵀ S_k⁻¹ v_k for a FilterResult, shape (K,).

    For a consistent filter it is χ²-distributed with m degrees of freedom. Rows with missing
    measurement components use the observed components only (NaN if nothing was measured).
    """
    V = result.innovations
    S = result.predicted_measurement.cov
    out = np.full(V.shape[0], np.nan)
    for k, (v, Sk) in enumerate(zip(V, S)):
        obs = ~np.isnan(v)
        if obs.any():
            out[k] = v[obs] @ np.linalg.solve(Sk[np.ix_(obs, obs)], v[obs])
    return out


def autocorrelation(v, max_lag: int = 40) -> np.ndarray:
    """Normalized sample autocorrelation r(0), ..., r(max_lag) of a scalar sequence (NaNs are skipped).

    r(l) = Σ_k (v_k − v̄)(v_{k+l} − v̄) / Σ_k (v_k − v̄)²,  so r(0) = 1. For white noise of length N,
    r(l), l ≥ 1, lies within ±1.96/√N with probability about 95 %.
    """
    v = np.asarray(v, dtype=float)
    if v.ndim != 1:
        raise ValueError(f"autocorrelation needs a 1-D sequence, got shape {v.shape}; pick one component")
    v = v[~np.isnan(v)]
    v = v - v.mean()
    denom = np.sum(v * v)
    return np.array([np.sum(v[: len(v) - lag] * v[lag:]) / denom for lag in range(max_lag + 1)])


def innovation_log_likelihood(result) -> float:
    """Σ_k log N(v_k; 0, S_k) for a FilterResult: how probable the measurements are under the model.

    Rows with missing measurement components use the observed components only.
    """
    total = 0.0
    for v, S in zip(result.innovations, result.predicted_measurement.cov):
        obs = ~np.isnan(v)
        if obs.any():
            v_o, S_o = v[obs], S[np.ix_(obs, obs)]
            _, logdet = np.linalg.slogdet(2 * np.pi * S_o)
            total -= 0.5 * (logdet + v_o @ np.linalg.solve(S_o, v_o))
    return float(total)


def _sequence(obj) -> GaussianSequence:
    if isinstance(obj, GaussianSequence):
        return obj
    if hasattr(obj, "estimates"):
        return obj.estimates
    raise TypeError(f"Expected a GaussianSequence or a filter result, got {type(obj).__name__}")


def _means(obj) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return as_sequence(obj, "estimates")
    return _sequence(obj).mean
