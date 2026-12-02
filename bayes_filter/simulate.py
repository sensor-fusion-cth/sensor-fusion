"""Simulation of state and measurement sequences from a model (HA2; works for all models).

Implemented in HA2: ``simulate_states`` and ``simulate_measurements``.
"""

from __future__ import annotations

import numpy as np

from bayes_filter.gaussian import Gaussian
from bayes_filter.particles import sample_noise
from bayes_filter.utils import as_sequence, model_at


def simulate_states(prior: Gaussian, motion, K: int, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulates x_0 ... x_K with x_0 ~ prior and x_k = f(x_k-1) + q_k-1, q ~ N(0, Q).

    Args:
        prior: Density of the initial state x_0
        motion: Motion model (attributes f, Q), or a list of K models / a function k -> model
            (model_at(motion, k − 1) takes x_k-1 to x_k)
        K: Number of time steps
        rng: Random number generator

    Returns:
        X: States, shape (K + 1, n); row 0 is x_0
    """
    rng = np.random.default_rng() if rng is None else rng
    # TODO: sample x_0 from the prior, then apply the motion model and add process noise K times
    # Hint: sample_noise(Q, 1, rng)[0] draws one sample from N(0, Q)
    raise NotImplementedError("Implement simulate_states (HA2)")


def simulate_measurements(X, meas, *, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulates one measurement y = h(x) + r, r ~ N(0, R), for every row of X.

    Typical use: ``Y = simulate_measurements(X[1:], meas, rng=rng)`` (no measurement of x_0).

    Args:
        X: States, shape (K, n)
        meas: Measurement model (attributes h, R), or a list of K models / a function k -> model
        rng: Random number generator

    Returns:
        Y: Measurements, shape (K, m)
    """
    rng = np.random.default_rng() if rng is None else rng
    X = as_sequence(X, "X")
    # TODO: for every row k of X, apply model_at(meas, k) and add measurement noise
    raise NotImplementedError("Implement simulate_measurements (HA2)")
