"""Particle filters: sequential importance sampling (SIS) and resampling (SIR) (HA4).

The posterior p(x_k | y_1:k) is represented by particles x_k^(i) with weights w_k^(i). Each step

    1. propagates every particle through the motion model:  x_k^(i) ~ p(x_k | x_k-1^(i))
    2. reweights with the likelihood:  w_k^(i) ∝ w_k-1^(i) p(y_k | x_k^(i))
    3. (SIR) resamples: draws N particles with probabilities w_k^(i), and sets all weights to 1/N

Likelihoods are evaluated in log space (``meas.log_likelihood``) to avoid underflow.

Implemented in HA4: ``resample``, ``pf_step`` and ``particle_filter``.
"""

from __future__ import annotations

import warnings
from typing import Callable, Literal

import numpy as np

from bayes_filter.gaussian import Gaussian
from bayes_filter.results import ParticleFilterResult, ParticleStep
from bayes_filter.utils import as_sequence, as_vector, model_at, sqrtm_psd, symmetrize

ResampleMethod = Literal["multinomial", "systematic", "stratified"]


def effective_sample_size(weights) -> float:
    """N_eff = 1 / Σ w_i²: N for uniform weights, 1 when one particle has all the weight."""
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w**2))


def sample_noise(cov, size: int, rng: np.random.Generator) -> np.ndarray:
    """Samples from N(0, cov), shape (size, n); works for singular covariances (provided)."""
    L = sqrtm_psd(np.atleast_2d(cov))
    return rng.standard_normal((size, L.shape[0])) @ L.T


def systematic_indices(weights, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling: one uniform offset, N equally spaced points (provided)."""
    N = len(weights)
    u = (rng.uniform() + np.arange(N)) / N
    return np.minimum(np.searchsorted(np.cumsum(weights), u, side="right"), N - 1)


def stratified_indices(weights, rng: np.random.Generator) -> np.ndarray:
    """Stratified resampling: one uniform point in each interval [i/N, (i+1)/N) (provided)."""
    N = len(weights)
    u = (rng.uniform(size=N) + np.arange(N)) / N
    return np.minimum(np.searchsorted(np.cumsum(weights), u, side="right"), N - 1)


def resample(particles, weights, *, rng: np.random.Generator | None = None,
             method: ResampleMethod = "multinomial") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resamples the particles according to their weights.

    Multinomial resampling (the course default) draws N indices independently, index i with
    probability w_i. "systematic" and "stratified" use the provided index functions.

    Args:
        particles: Particles, shape (N, n)
        weights: Normalized weights, shape (N,)
        rng: Random number generator
        method: "multinomial", "systematic" or "stratified"

    Returns:
        particles: The resampled particles, shape (N, n)
        weights: Uniform weights 1/N, shape (N,)
        ancestors: Index of the particle each new particle is a copy of, shape (N,)
    """
    rng = np.random.default_rng() if rng is None else rng
    particles = np.atleast_2d(np.asarray(particles, dtype=float))
    weights = as_vector(weights, "weights", dim=particles.shape[0])
    N = len(weights)
    if method == "systematic":
        idx = systematic_indices(weights, rng)
    elif method == "stratified":
        idx = stratified_indices(weights, rng)
    elif method == "multinomial":
        # TODO: draw N indices with probabilities `weights` (multinomial resampling)
        # Hint: rng.choice
        raise NotImplementedError("Implement multinomial resampling (HA4)")
    else:
        raise ValueError(f"method must be 'multinomial', 'systematic' or 'stratified', got {method!r}")
    # TODO: return the selected particles, uniform weights and the indices
    raise NotImplementedError("Implement resample (HA4)")


def pf_step(particles, weights, y, motion, meas, *, rng: np.random.Generator | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """One step of sequential importance sampling: propagate and reweight.

    Args:
        particles: Particles at time k − 1, shape (N, n)
        weights: Their normalized weights, shape (N,)
        y: Measurement y_k, shape (m,); if it is all NaN, the particles are only propagated
        motion: Motion model (attributes f, Q); f is applied to all particles at once
        meas: Measurement model with log_likelihood(y, X) -> (N,)
        rng: Random number generator

    Returns:
        particles: Propagated particles at time k, shape (N, n)
        weights: Updated normalized weights, shape (N,)
    """
    rng = np.random.default_rng() if rng is None else rng
    particles = np.atleast_2d(np.asarray(particles, dtype=float))
    N = particles.shape[0]
    y = np.atleast_1d(np.asarray(y, dtype=float))
    # TODO:
    #   1. propagate: X = f(particles) + noise, noise ~ N(0, Q) (use sample_noise)
    #   2. if y is all NaN, return X and the old weights
    #   3. log weights: log w + meas.log_likelihood(y, X); subtract the maximum before exponentiating
    #      (avoids underflow), then normalize so that the weights sum to one
    raise NotImplementedError("Implement pf_step (HA4)")


def particle_filter(
    Y,
    prior: Gaussian,
    motion,
    meas,
    n_particles: int,
    *,
    resample: bool = True,
    resample_method: ResampleMethod = "multinomial",
    initial_particles=None,
    store_particles: bool = False,
    callback: Callable[[ParticleStep], None] | None = None,
    rng: np.random.Generator | None = None,
) -> ParticleFilterResult:
    """Particle filter over the measurements Y: SIR (``resample=True``, every step) or SIS.

    Args:
        Y: Measurements y_1 ... y_K, shape (K, m) (NaN = not measured)
        prior: p(x_0); the initial particles are drawn from it
        motion: Motion model, or a list of K models / a function k -> model
        meas: Measurement model, or a list of K models / a function k -> model
        n_particles: Number of particles N
        resample: True: resample after every update (SIR); False: never (SIS)
        resample_method: "multinomial" (course default), "systematic" or "stratified"
        initial_particles: Optional initial particles (N, n), used instead of sampling the prior
        store_particles: Also return particles, weights and ancestors of every time step
        callback: Called after every time step with a ParticleStep (e.g. for plotting)
        rng: Random number generator

    Returns:
        ParticleFilterResult with posterior means, covariances and effective sample sizes
        (estimates are computed from the weighted particles before resampling)
    """
    rng = np.random.default_rng() if rng is None else rng
    Y = as_sequence(Y, "Y")
    K, N = Y.shape[0], n_particles
    if initial_particles is None:
        X = prior.sample(N, rng=rng)
    else:
        X = np.array(initial_particles, dtype=float)
        if X.shape != (N, prior.dim):
            raise ValueError(f"initial_particles must have shape ({N}, {prior.dim}), got {X.shape}")
    n = X.shape[1]
    W = np.full(N, 1.0 / N)
    mean, cov, ess = np.zeros((K, n)), np.zeros((K, n, n)), np.zeros(K)
    if store_particles:
        all_X, all_W, all_A = np.zeros((K, N, n)), np.zeros((K, N)), np.zeros((K, N), dtype=int)
    ancestors = np.arange(N)
    # TODO: for each row k of Y:
    #   1. X, W = pf_step(...) with model_at(motion, k) and model_at(meas, k)
    #   2. store the weighted mean, the weighted covariance and the ESS
    #   3. store particles if requested; call callback(ParticleStep(k + 1, X, W, X_prev, ancestors)),
    #      where X_prev are the particles of the previous step before resampling
    #   4. X_prev = X; if resample: X, W, ancestors = resample(...); else ancestors = 0 ... N−1
    # Note: the argument `resample` hides the function resample(); use _resample() instead.
    raise NotImplementedError("Implement particle_filter (HA4)")
    if store_particles:
        return ParticleFilterResult(mean, cov, ess, all_X, all_W, all_A)
    return ParticleFilterResult(mean, cov, ess)


_resample = resample
