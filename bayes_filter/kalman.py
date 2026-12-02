"""The Kalman filter (HA2), and the filter steps for all methods.

Every Kalman-type filter alternates two steps:

    prediction:  p(x_k | y_1:k-1) from p(x_k-1 | y_1:k-1) and the motion model
    update:      p(x_k | y_1:k)   = condition_gaussian(prediction, y_k, y_pred, P_xy),
                 where y_pred = N(ŷ, S) and P_xy come from the measurement model

The methods ("kf", "ekf", "ukf", "ckf") only differ in how the prediction and y_pred, P_xy are
computed. ``predict``, ``predict_measurement`` and ``update`` select the method (provided).

Implemented in HA2: ``kf_predict``, ``kf_predict_measurement``, ``kf_update`` and ``kalman_filter``.
"""

from __future__ import annotations

import numpy as np

from bayes_filter.gaussian import Gaussian, GaussianSequence, affine_transform, condition_gaussian
from bayes_filter.nonlinear import Method, nonlinear_predict, nonlinear_predict_measurement
from bayes_filter.results import FilterResult
from bayes_filter.utils import as_sequence, model_at, symmetrize

METHODS = ("kf", "ekf", "ukf", "ckf")


def _require_linear(model, attr: str):
    if not hasattr(model, attr):
        raise TypeError(f"method='kf' needs a linear model with attribute {attr!r}; got {type(model).__name__}. "
                        "Use method='ekf', 'ukf' or 'ckf' for nonlinear models.")


# ===================================================================================================
# HA2
# ===================================================================================================

def kf_predict(prior: Gaussian, model) -> Gaussian:
    """Kalman filter prediction for x_k = A x_{k-1} + q, q ~ N(0, Q).

        x̂_k|k-1 = A x̂_k-1|k-1,    P_k|k-1 = A P_k-1|k-1 Aᵀ + Q

    Args:
        prior: p(x_{k-1} | y_1:k-1)
        model: Linear motion model (attributes A, Q)

    Returns:
        p(x_k | y_1:k-1)
    """
    _require_linear(model, "A")
    # TODO: use affine_transform (HA1) and add the process noise
    raise NotImplementedError("Implement kf_predict (HA2)")


def kf_predict_measurement(prior: Gaussian, model) -> tuple[Gaussian, np.ndarray]:
    """Predicted measurement for y = H x + r, r ~ N(0, R).

        ŷ = H x̂,    S = H P Hᵀ + R,    P_xy = P Hᵀ

    Args:
        prior: Density of x (the predicted density p(x_k | y_1:k-1) in the filter)
        model: Linear measurement model (attributes H, R)

    Returns:
        y_pred: N(ŷ, S)
        P_xy: Cross covariance Cov[x, y], shape (n, m)
    """
    _require_linear(model, "H")
    # TODO: compute ŷ, S and P_xy
    raise NotImplementedError("Implement kf_predict_measurement (HA2)")


def kf_update(prior: Gaussian, y, model) -> Gaussian:
    """Kalman filter update for y = H x + r, r ~ N(0, R).

    Missing measurement components are NaN; they are ignored (condition_gaussian handles this).

    Args:
        prior: p(x_k | y_1:k-1)
        y: Measurement y_k, shape (m,)
        model: Linear measurement model (attributes H, R)

    Returns:
        p(x_k | y_1:k)
    """
    # TODO: combine kf_predict_measurement and condition_gaussian (HA1)
    raise NotImplementedError("Implement kf_update (HA2)")


def kalman_filter(Y, prior: Gaussian, motion, meas, method: Method = "kf") -> FilterResult:
    """Filters the measurements Y; works for all methods ("kf", "ekf", "ukf", "ckf").

    For k = 1 ... K: predict with the motion model, predict the measurement, and condition on y_k.

    Args:
        Y: Measurements y_1 ... y_K, shape (K, m) (one row per time step; NaN = not measured)
        prior: p(x_0)
        motion: Motion model, or a list of K models / a function k -> model (time-varying)
        meas: Measurement model, or a list of K models / a function k -> model
        method: "kf" (linear models), "ekf", "ukf" or "ckf"

    Returns:
        FilterResult with the filtered and predicted densities and the predicted measurements
    """
    Y = as_sequence(Y, "Y")
    method = method.lower()
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    filtered, predicted, y_preds = [], [], []
    # TODO: for each row k of Y:
    #   1. pred = predict(previous density, model_at(motion, k), method)
    #   2. y_pred, P_xy = predict_measurement(pred, model_at(meas, k), method)
    #   3. filtered density = condition_gaussian(pred, Y[k], y_pred, P_xy)
    #   Append the three densities to the lists.
    raise NotImplementedError("Implement kalman_filter (HA2)")
    return FilterResult(
        filtered=GaussianSequence.from_list(filtered),
        predicted=GaussianSequence.from_list(predicted),
        predicted_measurement=GaussianSequence.from_list(y_preds),
        Y=Y,
        method=method,
    )


# ===================================================================================================
# Method selection (provided)
# ===================================================================================================

def predict(prior: Gaussian, model, method: Method = "kf") -> Gaussian:
    """Prediction step with the chosen method: kf_predict for "kf", nonlinear_predict otherwise."""
    method = method.lower()
    if method == "kf":
        return kf_predict(prior, model)
    return nonlinear_predict(prior, model, method)


def predict_measurement(prior: Gaussian, model, method: Method = "kf") -> tuple[Gaussian, np.ndarray]:
    """Predicted measurement N(ŷ, S) and P_xy with the chosen method."""
    method = method.lower()
    if method == "kf":
        return kf_predict_measurement(prior, model)
    return nonlinear_predict_measurement(prior, model, method)


def update(prior: Gaussian, y, model, method: Method = "kf") -> Gaussian:
    """Update step with the chosen method: condition_gaussian(prior, y, *predict_measurement(...))."""
    return condition_gaussian(prior, y, *predict_measurement(prior, model, method))
