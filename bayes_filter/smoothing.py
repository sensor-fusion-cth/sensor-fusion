"""Rauch-Tung-Striebel (RTS) smoothing for all Kalman filter methods (HA4).

Backward recursion, k = K−1 ... 1, starting from p(x_K | y_1:K) = the last filtered density:

    G_k     = P_k,k+1|k  P_k+1|k⁻¹
    x̂_k|K  = x̂_k|k + G_k (x̂_k+1|K − x̂_k+1|k)
    P_k|K   = P_k|k − G_k (P_k+1|k − P_k+1|K) G_kᵀ

where x̂_k+1|k, P_k+1|k and the cross covariance P_k,k+1|k = Cov[x_k, x_k+1 | y_1:k] come from
predicting the filtered density one step with the motion model (``transform``, HA3).

Implemented in HA4: ``rts_step`` and ``rts_smoother``.
"""

from __future__ import annotations

import numpy as np

from bayes_filter.gaussian import Gaussian, GaussianSequence
from bayes_filter.nonlinear import Method, transform
from bayes_filter.results import FilterResult, SmootherResult
from bayes_filter.utils import model_at, symmetrize


def rts_step(smoothed_next: Gaussian, filtered: Gaussian, motion, method: Method = "ukf") -> Gaussian:
    """One backward step of the RTS smoother: p(x_k | y_1:K).

    Args:
        smoothed_next: p(x_k+1 | y_1:K)
        filtered: p(x_k | y_1:k)
        motion: Motion model from time k to k + 1 (attributes f, jacobian, Q)
        method: "kf", "ekf", "ukf" or "ckf" (the method of the forward filter)

    Returns:
        p(x_k | y_1:K)
    """
    # TODO:
    #   1. predict `filtered` with transform() to get x̂_k+1|k, P_k+1|k (add Q!) and P_k,k+1|k
    #   2. compute the smoother gain G_k and the smoothed mean and covariance
    raise NotImplementedError("Implement rts_step (HA4)")


def rts_smoother(result: FilterResult, motion) -> SmootherResult:
    """RTS smoother for a filter result from ``kalman_filter`` (any method; result.method is used).

    Args:
        result: Output of the forward filter
        motion: The motion model used by the filter (or a list of models / function k -> model, as
            in kalman_filter: the model at row k + 1 takes x_k to x_k+1)

    Returns:
        SmootherResult with the smoothed densities p(x_k | y_1:K), k = 1 ... K
    """
    K = len(result.filtered)
    # TODO: start from the last filtered density and run rts_step backwards over k = K−2 ... 0
    raise NotImplementedError("Implement rts_smoother (HA4)")
    return SmootherResult(smoothed=GaussianSequence.from_list(smoothed), filter=result)
