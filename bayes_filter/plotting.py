"""Plotting helpers. ``sigma_ellipse`` is implemented in HA1; the rest is provided."""

from __future__ import annotations

from typing import Callable

import numpy as np

from bayes_filter.gaussian import Gaussian, GaussianSequence
from bayes_filter.utils import sqrtm_psd


def sigma_ellipse(dist: Gaussian, level: float = 3.0, n_points: int = 100) -> np.ndarray:
    """Points on the level-sigma ellipse {x : (x − μ)ᵀ P⁻¹ (x − μ) = level²} of a 2-D Gaussian.

    Parametrization (course convention, √P is the symmetric square root, MATLAB's sqrtm):

        x(φ) = μ + level √P [cos φ, sin φ]ᵀ,    φ = 0 ... 2π (closed curve: first point = last point)

    Args:
        dist: 2-D Gaussian (use dist.marginal([i, j]) for two components of a larger state)
        level: Number of standard deviations
        n_points: Number of points

    Returns:
        Points of shape (n_points, 2)
    """
    if dist.dim != 2:
        raise ValueError(f"sigma_ellipse needs a 2-D Gaussian, got dimension {dist.dim}; use dist.marginal([i, j])")
    # TODO: compute the points (use sqrtm_psd for √P and np.linspace for φ)
    raise NotImplementedError("Implement sigma_ellipse (HA1)")


def plot_gaussian(ax, dist: Gaussian, level: float = 3.0, n_points: int = 100, mean_marker: str | None = "+",
                  **kwargs):
    """Draws the level-sigma ellipse (and the mean) of a 2-D Gaussian. kwargs go to ax.plot."""
    xy = sigma_ellipse(dist, level, n_points)
    (line,) = ax.plot(xy[:, 0], xy[:, 1], **kwargs)
    if mean_marker:
        ax.plot(*dist.mean, mean_marker, color=line.get_color())
    return line


def plot_filter_result(ax, estimates, truth=None, every: int = 10, dims=(0, 1), level: float = 3.0,
                       label: str = "estimate", color: str | None = None):
    """Plots an estimated 2-D track with level-sigma ellipses every ``every`` steps.

    Args:
        estimates: A GaussianSequence or any result (its .estimates are plotted)
        truth: Optional true states (K, n), plotted as a black line
        dims: The two state components to plot (default: px, py)
    """
    seq = _as_sequence(estimates)
    i, j = dims
    if truth is not None:
        truth = np.asarray(truth)
        ax.plot(truth[:, i], truth[:, j], "k-", lw=1.5, label="true")
    (line,) = ax.plot(seq.mean[:, i], seq.mean[:, j], "-", color=color, label=label)
    for k in range(0, len(seq), every):
        plot_gaussian(ax, seq[k].marginal([i, j]), level, mean_marker=None, color=line.get_color(), lw=0.8)
    ax.set_aspect("equal", adjustable="datalim")
    return line


def plot_band(ax, t, mean, std, n_sigma: float = 3.0, label: str | None = None, color: str | None = None,
              alpha: float = 0.2, **kwargs):
    """Plots a scalar estimate over time with a shaded ±n_sigma·std band.

    Args:
        t: Times, (K,)
        mean, std: Estimate and its standard deviation, (K,) each (e.g. res.filtered.mean[:, 0] and
            np.sqrt(res.filtered.cov[:, 0, 0]))
        label: Legend label of the line; the band is labelled "± n_sigma σ"
        kwargs: Passed on to ax.plot for the line
    """
    t, mean, std = (np.asarray(a, dtype=float) for a in (t, mean, std))
    (line,) = ax.plot(t, mean, color=color, label=label, **kwargs)
    band_label = f"{label} ± {n_sigma:g}σ" if label else f"± {n_sigma:g}σ"
    ax.fill_between(t, mean - n_sigma * std, mean + n_sigma * std, color=line.get_color(), alpha=alpha,
                    lw=0, label=band_label)
    return line


def plot_autocorrelation(ax, v, max_lag: int = 40, label: str | None = None, color: str = "C0"):
    """Stem plot of the sample autocorrelation of v (see metrics.autocorrelation) with the 95 % band
    ±1.96/√N in which the values for lags ≥ 1 of a white sequence fall."""
    from bayes_filter.metrics import autocorrelation

    r = autocorrelation(v, max_lag)
    n = int(np.sum(~np.isnan(np.asarray(v, dtype=float))))
    ax.stem(np.arange(max_lag + 1), r, linefmt=color, markerfmt=color + "o", basefmt=" ", label=label)
    ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color="grey", alpha=0.2, label="95 % band for white noise")
    ax.set_xlabel("lag")
    ax.set_ylabel("autocorrelation")


def particle_trajectory_plotter(ax, dim: int = 0, color: str = "C0", **kwargs) -> Callable:
    """Callback for particle_filter that draws each particle's path over time (component ``dim``).

    For every particle i it draws a line from its ancestor at time k − 1 to itself at time k, which
    shows how resampling makes the particle paths merge (path degeneracy).

    Example:
        particle_filter(Y, prior, motion, meas, 10, callback=particle_trajectory_plotter(ax))
    """
    style = dict(lw=0.8, alpha=0.6, color=color) | kwargs

    def callback(step):
        x_prev = step.previous_particles[step.ancestors, dim]
        x_now = step.particles[:, dim]
        ax.plot(np.vstack([np.full_like(x_now, step.k - 1), np.full_like(x_now, step.k)]),
                np.vstack([x_prev, x_now]), "-", **style)

    return callback


def _as_sequence(obj) -> GaussianSequence:
    if isinstance(obj, GaussianSequence):
        return obj
    if hasattr(obj, "estimates"):
        return obj.estimates
    raise TypeError(f"Cannot plot {type(obj).__name__}; expected a GaussianSequence or a filter result")
