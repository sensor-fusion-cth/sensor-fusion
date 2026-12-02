"""Provided analysis tools (metrics and plotting helpers). These pass without any student code."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from bayes_filter import GaussianSequence
from bayes_filter.metrics import autocorrelation, innovation_log_likelihood, nees, rmse
from bayes_filter.plotting import plot_autocorrelation, plot_band
from bayes_filter.results import FilterResult


def test_autocorrelation_white_and_ar1():
    rng = np.random.default_rng(0)
    r = autocorrelation(rng.standard_normal(20_000), 5)
    assert r[0] == 1.0 and np.all(np.abs(r[1:]) < 0.03)
    e = rng.standard_normal(20_000)
    x = np.zeros_like(e)
    for k in range(1, len(e)):
        x[k] = 0.8 * x[k - 1] + e[k]
    assert np.allclose(autocorrelation(x, 3)[1:], [0.8, 0.64, 0.512], atol=0.03)


def test_autocorrelation_skips_nan():
    v = np.array([1.0, np.nan, -1.0, 1.0, np.nan, -1.0])
    assert np.allclose(autocorrelation(v, 1), autocorrelation([1.0, -1.0, 1.0, -1.0], 1))


def test_innovation_log_likelihood_matches_scipy():
    rng = np.random.default_rng(1)
    S = np.array([[[2.0, 0.3], [0.3, 1.0]]] * 4)
    Y = rng.standard_normal((4, 2))
    Y[1, 0] = np.nan
    pm = GaussianSequence(np.zeros((4, 2)), S)
    res = FilterResult(pm, pm, pm, Y, "kf")
    expected = sum(stats.multivariate_normal.logpdf(Y[k], cov=S[k]) for k in (0, 2, 3))
    expected += stats.norm.logpdf(Y[1, 1], scale=1.0)
    assert np.isclose(innovation_log_likelihood(res), expected)


def test_rmse_and_nees():
    seq = GaussianSequence(np.zeros((3, 2)), np.array([np.eye(2)] * 3))
    X = np.ones((3, 2))
    assert np.isclose(rmse(seq, X), np.sqrt(2))
    assert np.allclose(nees(seq, X), 2.0)


def test_plot_helpers_run():
    fig, ax = plt.subplots()
    t = np.arange(5.0)
    line = plot_band(ax, t, t, np.ones(5), label="x")
    assert line.get_label() == "x"
    plot_autocorrelation(ax, np.random.default_rng(0).standard_normal(100), 10)
    plt.close(fig)
