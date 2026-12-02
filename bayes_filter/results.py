"""Result containers returned by the filters and smoothers (provided)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from bayes_filter.gaussian import GaussianSequence


@dataclass(frozen=True)
class FilterResult:
    """Output of ``kalman_filter``. Row k of every field refers to time k + 1 (the time of Y[k]).

    Attributes:
        filtered: p(x_k | y_1:k)
        predicted: p(x_k | y_1:k-1)
        predicted_measurement: p(y_k | y_1:k-1) = N(ŷ_k, S_k); S_k is the innovation covariance
        Y: The measurements, shape (K, m)
        method: "kf", "ekf", "ukf" or "ckf"
    """

    filtered: GaussianSequence
    predicted: GaussianSequence
    predicted_measurement: GaussianSequence
    Y: np.ndarray
    method: str

    def __len__(self) -> int:
        return len(self.filtered)

    @property
    def estimates(self) -> GaussianSequence:
        """The state estimates (here: the filtered densities). Every result type has this attribute."""
        return self.filtered

    @property
    def innovations(self) -> np.ndarray:
        """Innovations v_k = y_k − ŷ_k, shape (K, m) (NaN where nothing was measured)."""
        return self.Y - self.predicted_measurement.mean


@dataclass(frozen=True)
class SmootherResult:
    """Output of ``rts_smoother``.

    Attributes:
        smoothed: p(x_k | y_1:K)
        filter: The forward filter result the smoother was computed from
    """

    smoothed: GaussianSequence
    filter: FilterResult

    def __len__(self) -> int:
        return len(self.smoothed)

    @property
    def estimates(self) -> GaussianSequence:
        """The state estimates (here: the smoothed densities). Every result type has this attribute."""
        return self.smoothed


class ParticleStep(NamedTuple):
    """What a particle filter ``callback`` receives after each time step.

    Attributes:
        k: Time index 1 ... K (row k − 1 of Y)
        particles: Particles at time k (after propagation and weighting, before resampling), (N, n)
        weights: Their normalized weights, (N,)
        previous_particles: Particles at time k − 1 (before resampling at k − 1), (N, n)
        ancestors: particles[i] descends from previous_particles[ancestors[i]], (N,)
    """

    k: int
    particles: np.ndarray
    weights: np.ndarray
    previous_particles: np.ndarray
    ancestors: np.ndarray


@dataclass(frozen=True)
class ParticleFilterResult:
    """Output of ``particle_filter``. Row k refers to time k + 1 (the time of Y[k]).

    Attributes:
        mean: Posterior mean estimates, (K, n)
        cov: Weighted sample covariances, (K, n, n)
        ess: Effective sample size before resampling, (K,)
        particles, weights, ancestors: All particles (K, N, n), weights (K, N) and ancestor indices
            (K, N) (before resampling), only stored with ``store_particles=True``
    """

    mean: np.ndarray
    cov: np.ndarray
    ess: np.ndarray
    particles: np.ndarray | None = field(default=None, repr=False)
    weights: np.ndarray | None = field(default=None, repr=False)
    ancestors: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return self.mean.shape[0]

    @property
    def estimates(self) -> GaussianSequence:
        """The mean and covariance estimates as a GaussianSequence. Every result type has this attribute."""
        return GaussianSequence(self.mean, self.cov)
