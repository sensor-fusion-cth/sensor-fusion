"""bayes_filter: the SSY345 toolbox for Bayesian filtering and smoothing.

Modules (and the assignment where they are implemented):

    gaussian     Gaussian densities, transformations, conditioning           (HA1)
    plotting     sigma ellipses and plotting helpers                          (HA1)
    simulate     simulation of state and measurement sequences               (HA2)
    kalman       Kalman filter, filter steps for all methods                 (HA2)
    models       motion and measurement models                               (HA2, HA3)
    nonlinear    EKF/UKF/CKF moment approximations                           (HA3)
    smoothing    RTS smoother                                                (HA4)
    particles    particle filters                                            (HA4)
    results      result containers;  metrics: RMSE, NEES, NIS;  datasets: course data
"""

from bayes_filter.gaussian import Gaussian, GaussianMixture, GaussianSequence

__version__ = "2.0.0"

__all__ = ["Gaussian", "GaussianMixture", "GaussianSequence"]
