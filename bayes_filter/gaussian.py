"""Gaussian densities and the basic operations on them (HA1).

Provided: the classes ``Gaussian``, ``GaussianMixture`` and ``GaussianSequence``.
Implemented in HA1: ``affine_transform``, ``monte_carlo_transform``, ``joint_gaussian``,
``condition_gaussian``, ``posterior`` and ``mixture_mean``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Sequence

import numpy as np

from bayes_filter.utils import as_covariance, as_vector, symmetrize

if TYPE_CHECKING:
    from bayes_filter.models import LinearMeasurement


# ===================================================================================================
# Provided classes
# ===================================================================================================

@dataclass(frozen=True)
class Gaussian:
    """A Gaussian density N(mean, cov).

    Args:
        mean: Mean vector, shape (n,). A scalar gives a 1-D Gaussian.
        cov: Covariance matrix, shape (n, n). A scalar is a variance.

    Example:
        >>> prior = Gaussian([0.0, 1.0], np.diag([2.0, 0.5]))
        >>> prior.mean, prior.cov, prior.dim
    """

    mean: np.ndarray
    cov: np.ndarray

    def __post_init__(self):
        mean = as_vector(self.mean, "Gaussian mean")
        cov = as_covariance(self.cov, "Gaussian cov", dim=mean.size)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "cov", cov)

    @property
    def dim(self) -> int:
        """Dimension n of the random vector."""
        return self.mean.size

    def sample(self, size: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draws ``size`` samples, returned as an array of shape (size, n)."""
        rng = np.random.default_rng() if rng is None else rng
        return rng.multivariate_normal(self.mean, self.cov, size=size)

    def logpdf(self, x) -> np.ndarray | float:
        """Log density at x of shape (n,) (returns a float) or (N, n) (returns shape (N,))."""
        x = np.asarray(x, dtype=float)
        d = x - self.mean
        L = np.linalg.cholesky(self.cov)
        z = np.linalg.solve(L, np.moveaxis(np.atleast_2d(d), -1, 0))
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        out = -0.5 * (np.sum(z**2, axis=0) + logdet + self.dim * np.log(2 * np.pi))
        return float(out[0]) if x.ndim == 1 else out

    def marginal(self, idx) -> "Gaussian":
        """Marginal density of the components ``idx`` (an index list or a slice)."""
        idx = np.arange(self.dim)[idx]
        return Gaussian(self.mean[idx], self.cov[np.ix_(idx, idx)])


@dataclass(frozen=True)
class GaussianMixture:
    """A Gaussian mixture  sum_i w_i N(means[i], covs[i]).

    Args:
        weights: Mixture weights, shape (M,). They are normalized to sum to one.
        means: Component means, shape (M, n). Shape (M,) means scalar components.
        covs: Component covariances, shape (M, n, n). Shape (M,) means scalar variances.
    """

    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray

    def __post_init__(self):
        w = as_vector(self.weights, "weights")
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Mixture weights must be non-negative and not all zero")
        means = np.asarray(self.means, dtype=float)
        means = means[:, None] if means.ndim == 1 else means
        covs = np.asarray(self.covs, dtype=float)
        covs = covs[:, None, None] if covs.ndim == 1 else covs
        M, n = means.shape
        if w.size != M or covs.shape != (M, n, n):
            raise ValueError(
                f"Expected weights ({M},), means ({M}, n) and covs ({M}, n, n); got "
                f"{w.shape}, {means.shape} and {covs.shape}"
            )
        object.__setattr__(self, "weights", w / w.sum())
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "covs", covs)

    def __len__(self) -> int:
        return self.weights.size

    def __getitem__(self, i: int) -> Gaussian:
        """Component i as a Gaussian."""
        return Gaussian(self.means[i], self.covs[i])


@dataclass(frozen=True)
class GaussianSequence:
    """A sequence of Gaussians over time, e.g. the filtered densities p(x_k | y_1:k), k = 1 ... K.

    Args:
        mean: Means, shape (K, n), one row per time step
        cov: Covariances, shape (K, n, n)

    ``seq[k]`` is the Gaussian at row k, ``seq[a:b]`` a shorter GaussianSequence.
    """

    mean: np.ndarray
    cov: np.ndarray

    def __post_init__(self):
        mean = np.asarray(self.mean, dtype=float)
        cov = np.asarray(self.cov, dtype=float)
        if mean.ndim != 2 or cov.shape != (*mean.shape, mean.shape[1]):
            raise ValueError(f"Expected mean (K, n) and cov (K, n, n), got {mean.shape} and {cov.shape}")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "cov", cov)

    @classmethod
    def from_list(cls, dists: Sequence[Gaussian]) -> "GaussianSequence":
        """Stacks a list of Gaussians (all of the same dimension) into a sequence."""
        return cls(np.array([d.mean for d in dists]), np.array([d.cov for d in dists]))

    def __len__(self) -> int:
        return self.mean.shape[0]

    def __getitem__(self, k):
        if isinstance(k, slice):
            return GaussianSequence(self.mean[k], self.cov[k])
        return Gaussian(self.mean[k], self.cov[k])

    def __iter__(self):
        return (self[k] for k in range(len(self)))

    @property
    def std(self) -> np.ndarray:
        """Marginal standard deviations, shape (K, n)."""
        return np.sqrt(np.diagonal(self.cov, axis1=1, axis2=2))


# ===================================================================================================
# HA1
# ===================================================================================================

def affine_transform(dist: Gaussian, A, b=None) -> Gaussian:
    """Exact density of y = A x + b when x ~ N(μ, P).

        E[y] = A μ + b,    Cov[y] = A P Aᵀ

    Args:
        dist: Density of x, dimension n
        A: Matrix of shape (m, n)
        b: Optional vector of shape (m,) (default zero)

    Returns:
        Density of y, dimension m
    """
    A = np.atleast_2d(np.asarray(A, dtype=float))
    b = np.zeros(A.shape[0]) if b is None else as_vector(b, "b", dim=A.shape[0])
    if A.shape[1] != dist.dim:
        raise ValueError(f"A must have shape (m, {dist.dim}), got {A.shape}")
    # TODO: compute the mean and covariance of y (use symmetrize() on the covariance)
    raise NotImplementedError("Implement affine_transform (HA1)")


def monte_carlo_transform(
    dist: Gaussian,
    f: Callable[[np.ndarray], np.ndarray],
    n_samples: int = 5000,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[Gaussian, np.ndarray]:
    """Approximates the density of y = f(x), x ~ N(μ, P), by a Gaussian fitted to samples.

    Draws ``n_samples`` samples of x, propagates them through f and returns the sample mean and the
    (unbiased, divided by N - 1) sample covariance.

    Args:
        dist: Density of x
        f: Function that maps a batch of states (N, n) to (N, m) (or (N,) for scalar y)
        n_samples: Number of samples N
        rng: Random number generator (for reproducible results)

    Returns:
        y_dist: Gaussian approximation of the density of y
        y_samples: The transformed samples, shape (N, m)
    """
    rng = np.random.default_rng() if rng is None else rng
    # TODO: sample x (dist.sample), propagate through f, compute sample mean and covariance
    # Hint: np.cov(Y, rowvar=False) treats each row of Y as one sample
    raise NotImplementedError("Implement monte_carlo_transform (HA1)")


def joint_gaussian(prior: Gaussian, model: "LinearMeasurement") -> Gaussian:
    """Joint density of [x; y] when x ~ N(μ, P) and y = H x + r, r ~ N(0, R) independent of x.

    Hint: [x; y] = [[I, 0], [H, I]] [x; r] is an affine transformation of [x; r].

    Args:
        prior: Density of x, dimension n
        model: Linear measurement model with attributes H (m, n) and R (m, m)

    Returns:
        Density of [x; y], dimension n + m. Its blocks are
        mean [μ; ŷ] and cov [[P, P_xy], [P_xyᵀ, S]].
    """
    # TODO: build the density of [x; r] and the matrix [[I, 0], [H, I]], then use affine_transform
    raise NotImplementedError("Implement joint_gaussian (HA1)")


def condition_gaussian(prior: Gaussian, y, y_pred: Gaussian, P_xy) -> Gaussian:
    """Density of x given the observation y, when x and y are jointly Gaussian.

    This is the measurement update of every Kalman filter in the course. With the predicted
    measurement y_pred = N(ŷ, S) and the cross covariance P_xy = Cov[x, y]:

        v = y − ŷ             (innovation)
        K = P_xy S⁻¹          (Kalman gain; S is the innovation covariance)
        mean = x̂ + K v
        cov  = P − K S Kᵀ

    Components of y that are NaN (not measured) are ignored: only the observed rows of ŷ, S and
    the observed columns of P_xy are used. If no component is observed, the prior is returned.

    Args:
        prior: Density of x before observing y, N(x̂, P), dimension n
        y: The observed value, shape (m,)
        y_pred: Density of y before it is observed, N(ŷ, S), dimension m
        P_xy: Cross covariance Cov[x, y], shape (n, m)

    Returns:
        Density of x given y
    """
    y = as_vector(y, "y", dim=y_pred.dim)
    P_xy = np.asarray(P_xy, dtype=float).reshape(prior.dim, y_pred.dim)
    observed = ~np.isnan(y)
    if not observed.any():
        return prior
    y_hat, S, P_xy = y_pred.mean[observed], y_pred.cov[np.ix_(observed, observed)], P_xy[:, observed]
    y = y[observed]
    # TODO: compute the innovation v, the Kalman gain K and the conditional mean and covariance
    # Hint: K = P_xy S⁻¹ can be computed as np.linalg.solve(S, P_xy.T).T (more accurate than inv)
    raise NotImplementedError("Implement condition_gaussian (HA1)")


def posterior(prior: Gaussian, y, model: "LinearMeasurement") -> Gaussian:
    """Posterior p(x | y) for the linear Gaussian model y = H x + r, r ~ N(0, R).

    Use joint_gaussian to get ŷ, S and P_xy as blocks of the joint density, then condition_gaussian.

    Args:
        prior: Prior density p(x)
        y: Observed measurement, shape (m,)
        model: Linear measurement model with attributes H and R

    Returns:
        Posterior density p(x | y)
    """
    # TODO: extract y_pred = N(ŷ, S) and P_xy from the joint density, then condition on y
    # Hint: Gaussian.marginal(idx) gives the density of some components
    raise NotImplementedError("Implement posterior (HA1)")


def mixture_mean(mix: GaussianMixture) -> np.ndarray:
    """Mean of a Gaussian mixture, which is the MMSE estimate when the mixture is a posterior.

        E[x] = sum_i w_i μ_i

    Returns:
        Mean vector, shape (n,)
    """
    # TODO: weighted sum of the component means
    raise NotImplementedError("Implement mixture_mean (HA1)")
