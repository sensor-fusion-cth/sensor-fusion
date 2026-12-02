"""Moment approximations for nonlinear transformations, and the nonlinear Kalman filter steps (HA3).

All nonlinear Kalman filters approximate the density of z = g(x), x ~ N(x̂, P), by a Gaussian and
compute the cross covariance Cov[x, z]. They differ only in how:

* EKF: first-order Taylor expansion around x̂            -> ``linearized_transform``
* UKF / CKF: weighted sigma points propagated through g  -> ``sigma_point_transform``

Prediction and measurement prediction are then built from these:

    predict:              x_k|k-1 ≈ N(E[f(x)], Cov[f(x)] + Q)
    predict_measurement:  y_k     ≈ N(E[h(x)], Cov[h(x)] + R),  P_xy = Cov[x, h(x)]

and the update is condition_gaussian (HA1). Implemented in HA3: ``sigma_points``,
``linearized_transform``, ``sigma_point_transform``, ``nonlinear_predict`` and
``nonlinear_predict_measurement``.
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from bayes_filter.gaussian import Gaussian
from bayes_filter.utils import safe_cholesky, sqrtm_psd, symmetrize

Rule = Literal["ukf", "ckf"]
Method = Literal["kf", "ekf", "ukf", "ckf"]


def sigma_points(dist: Gaussian, rule: Rule = "ukf", sqrt: Literal["sqrtm", "chol"] = "sqrtm"
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Sigma points and weights for the unscented (UKF) or cubature (CKF) rule.

    With the matrix square root √P (columns √P_i):

    * UKF, 2n + 1 points:  𝒳_0 = x̂,  𝒳_i = x̂ ± √(n / (1 − W_0)) √P_i,
      W_0 = 1 − n/3,  W_i = (1 − W_0) / (2n)
    * CKF, 2n points:      𝒳_i = x̂ ± √n √P_i,  W_i = 1 / (2n)

    Order of the points: 𝒳_0 (UKF only), then x̂ + ... for i = 1 ... n, then x̂ − ... for i = 1 ... n.

    Args:
        dist: The Gaussian N(x̂, P), dimension n
        rule: "ukf" or "ckf"
        sqrt: "sqrtm" (symmetric square root, the course convention) or "chol" (Cholesky factor)

    Returns:
        X: Sigma points, shape (2n + 1, n) or (2n, n), one point per row
        W: Weights, shape (2n + 1,) or (2n,)
    """
    rule = rule.lower()
    if rule not in ("ukf", "ckf"):
        raise ValueError(f"rule must be 'ukf' or 'ckf', got {rule!r}")
    if sqrt == "sqrtm":
        sqrtP = sqrtm_psd(dist.cov)
    elif sqrt == "chol":
        sqrtP = safe_cholesky(dist.cov)
    else:
        raise ValueError(f"sqrt must be 'sqrtm' or 'chol', got {sqrt!r}")
    n, x = dist.dim, dist.mean
    # TODO: build the points and weights for the chosen rule (sqrtP[:, i] is column i of √P)
    raise NotImplementedError("Implement sigma_points (HA3)")


def linearized_transform(dist: Gaussian, g: Callable, jacobian: Callable) -> tuple[Gaussian, np.ndarray]:
    """First-order Taylor approximation (EKF) of the density of z = g(x), x ~ N(x̂, P).

        E[z] ≈ g(x̂),    Cov[z] ≈ J P Jᵀ,    Cov[x, z] ≈ P Jᵀ,    J = dg/dx at x̂

    Args:
        dist: Density of x
        g: The function, x (n,) -> z (m,)
        jacobian: Function x -> dg/dx, shape (m, n)

    Returns:
        z_dist: Gaussian approximation of the density of z
        P_xz: Cross covariance Cov[x, z], shape (n, m)
    """
    # TODO: evaluate g and its Jacobian at the mean and compute the three moments
    raise NotImplementedError("Implement linearized_transform (HA3)")


def sigma_point_transform(dist: Gaussian, g: Callable, rule: Rule = "ukf",
                          sqrt: Literal["sqrtm", "chol"] = "sqrtm") -> tuple[Gaussian, np.ndarray]:
    """Sigma-point approximation (UKF/CKF) of the density of z = g(x), x ~ N(x̂, P).

        E[z] ≈ ẑ = Σ W_i g(𝒳_i)
        Cov[z] ≈ Σ W_i (g(𝒳_i) − ẑ)(g(𝒳_i) − ẑ)ᵀ
        Cov[x, z] ≈ Σ W_i (𝒳_i − x̂)(g(𝒳_i) − ẑ)ᵀ

    Args:
        dist: Density of x
        g: The function; must accept all sigma points at once as a batch (N, n) -> (N, m)
        rule: "ukf" or "ckf"
        sqrt: Matrix square root for the sigma points, see ``sigma_points``

    Returns:
        z_dist: Gaussian approximation of the density of z
        P_xz: Cross covariance Cov[x, z], shape (n, m)
    """
    X, W = sigma_points(dist, rule, sqrt)
    # TODO: propagate the sigma points through g (all at once) and compute the weighted moments
    # Hint: for weights W (N,) and deviations D (N, m), Σ W_i d_i d_iᵀ = D.T @ (W[:, None] * D)
    raise NotImplementedError("Implement sigma_point_transform (HA3)")


def transform(dist: Gaussian, g: Callable, jacobian: Callable | None = None, method: Method = "ukf",
              sqrt: Literal["sqrtm", "chol"] = "sqrtm") -> tuple[Gaussian, np.ndarray]:
    """Approximates the density of z = g(x) and Cov[x, z] with the given method (provided).

    "kf" and "ekf" use ``linearized_transform`` (exact for linear g), "ukf" and "ckf" use
    ``sigma_point_transform``.
    """
    method = method.lower()
    if method in ("kf", "ekf"):
        if jacobian is None:
            raise ValueError(f"method={method!r} needs the Jacobian of g")
        return linearized_transform(dist, g, jacobian)
    if method in ("ukf", "ckf"):
        return sigma_point_transform(dist, g, method, sqrt)
    raise ValueError(f"method must be 'kf', 'ekf', 'ukf' or 'ckf', got {method!r}")


def nonlinear_predict(prior: Gaussian, model, method: Method = "ukf") -> Gaussian:
    """Prediction p(x_k | y_1:k-1) for x_k = f(x_{k-1}) + q, q ~ N(0, Q), with EKF/UKF/CKF.

    Args:
        prior: Density of x_{k-1}
        model: Motion model (attributes f, jacobian, Q)
        method: "ekf", "ukf" or "ckf"

    Returns:
        Predicted density of x_k
    """
    # TODO: approximate the density of f(x) with transform() and add the process noise
    raise NotImplementedError("Implement nonlinear_predict (HA3)")


def nonlinear_predict_measurement(prior: Gaussian, model, method: Method = "ukf") -> tuple[Gaussian, np.ndarray]:
    """Predicted measurement for y = h(x) + r, r ~ N(0, R), with EKF/UKF/CKF.

    Args:
        prior: Density of x (the predicted density in a filter)
        model: Measurement model (attributes h, jacobian, R)
        method: "ekf", "ukf" or "ckf"

    Returns:
        y_pred: N(ŷ, S), the predicted measurement and the innovation covariance S
        P_xy: Cross covariance Cov[x, y], shape (n, m)
    """
    # TODO: approximate the density of h(x) with transform() and add the measurement noise
    raise NotImplementedError("Implement nonlinear_predict_measurement (HA3)")
