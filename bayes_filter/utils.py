"""Numerical helpers and input validation used throughout the toolbox (provided)."""

from __future__ import annotations

from typing import Callable

import numpy as np


def symmetrize(P: np.ndarray) -> np.ndarray:
    """Returns (P + Pᵀ) / 2, removing round-off asymmetry from a covariance matrix."""
    P = np.asarray(P, dtype=float)
    return 0.5 * (P + np.swapaxes(P, -1, -2))


def sqrtm_psd(P: np.ndarray) -> np.ndarray:
    """Symmetric square root S of a positive semi-definite matrix, S @ S = P (MATLAB's ``sqrtm``).

    This is the matrix square root used in the course for sigma ellipses and sigma points. It is
    computed from an eigendecomposition, so it also works for singular covariances (tiny negative
    eigenvalues caused by round-off are clipped to zero).
    """
    vals, vecs = np.linalg.eigh(symmetrize(P))
    return symmetrize((vecs * np.sqrt(np.clip(vals, 0.0, None))) @ vecs.T)


def safe_cholesky(P: np.ndarray, jitter: float = 1e-9, max_attempts: int = 5) -> np.ndarray:
    """Lower Cholesky factor L, L @ Lᵀ = P, adding a little diagonal jitter if P is borderline PSD."""
    P = symmetrize(P)
    eps = 0.0
    for _ in range(max_attempts):
        try:
            return np.linalg.cholesky(P + eps * np.eye(P.shape[0]))
        except np.linalg.LinAlgError:
            eps = jitter if eps == 0.0 else 10.0 * eps
    raise np.linalg.LinAlgError(f"Matrix is not positive definite (eigenvalues {np.linalg.eigvalsh(P)})")


def numerical_jacobian(fn: Callable[[np.ndarray], np.ndarray], x, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference Jacobian of ``fn`` at ``x``; useful for checking analytical Jacobians.

    Returns:
        J: Array of shape (m, n) with J[i, j] = d fn_i / d x_j
    """
    x = as_vector(x, "x")
    f0 = np.atleast_1d(np.asarray(fn(x), dtype=float))
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx[j] = eps
        J[:, j] = (np.atleast_1d(fn(x + dx)) - np.atleast_1d(fn(x - dx))) / (2 * eps)
    return J


# ---------------------------------------------------------------------------------------------------
# Input validation (used by the public functions; gives students clear shape error messages)
# ---------------------------------------------------------------------------------------------------

def as_vector(x, name: str = "x", dim: int | None = None) -> np.ndarray:
    """Converts ``x`` to a 1-D float array of shape (n,). Scalars become shape (1,)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D array of shape (n,), got shape {arr.shape}. "
            "In this toolbox vectors are 1-D (shape (n,)), not columns (n, 1) or rows (1, n); "
            "use x.ravel() or x[:, 0] to convert."
        )
    if dim is not None and arr.size != dim:
        raise ValueError(f"{name} must have shape ({dim},), got shape {arr.shape}")
    return arr


def as_matrix(M, name: str = "M", shape: tuple[int, int] | None = None) -> np.ndarray:
    """Converts ``M`` to a 2-D float array. Scalars become shape (1, 1)."""
    arr = np.asarray(M, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}")
    if shape is not None and arr.shape != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got shape {arr.shape}")
    return arr


def as_covariance(P, name: str = "cov", dim: int | None = None) -> np.ndarray:
    """Converts ``P`` to a square 2-D float array of shape (n, n)."""
    arr = as_matrix(P, name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} must be square (n, n), got shape {arr.shape}")
    if dim is not None and arr.shape[0] != dim:
        raise ValueError(f"{name} must have shape ({dim}, {dim}), got shape {arr.shape}")
    return arr


def as_sequence(Y, name: str = "Y") -> np.ndarray:
    """Converts a measurement or state sequence to shape (K, m): one row per time step.

    A 1-D array of length K is interpreted as K scalar measurements, shape (K, 1).
    """
    arr = np.asarray(Y, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim != 2:
        raise ValueError(f"{name} must have shape (K, m) (one row per time step), got shape {arr.shape}")
    return arr


def model_at(spec, k: int):
    """The model to use at time step (row) ``k``.

    ``spec`` is a single model (time-invariant), a sequence of models (``spec[k]``) or a function
    ``k -> model``. Models themselves never take a time index.
    """
    if isinstance(spec, (list, tuple)):
        return spec[k]
    if callable(spec) and not _looks_like_model(spec):
        return spec(k)
    return spec


def _looks_like_model(obj) -> bool:
    return hasattr(obj, "f") or hasattr(obj, "h")
