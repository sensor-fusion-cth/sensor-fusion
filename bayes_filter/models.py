"""Motion and measurement models.

A **motion model** describes one time step x_k = f(x_{k-1}) + q_{k-1}, q ~ N(0, Q), and has

    f(x)          state(s) after one step; x of shape (n,) or a batch (N, n)
    jacobian(x)   df/dx at a single state x of shape (n,), shape (n, n)
    Q             process noise covariance, shape (n, n)

A **measurement model** describes y_k = h(x_k) + r_k, r ~ N(0, R), and has

    h(x)                    predicted measurement(s); x of shape (n,) or a batch (N, n)
    jacobian(x)             dh/dx at a single state, shape (m, n)
    R                       measurement noise covariance, shape (m, m)
    log_likelihood(y, X)    log p(y | x) for a batch of states X (N, n), shape (N,)

``f`` and ``h`` must accept a batch of states: write ``x[..., 0]`` instead of ``x[0]`` and the same code
works for both shapes (the particle filter and the sigma-point methods rely on this).

Models never take a time index. For time-varying models, the sequence functions (kalman_filter,
particle_filter, ...) accept a list of models or a function k -> model instead of a single model.

Implemented in HA3: ``CoordinatedTurn`` (f and jacobian) and ``DualBearing`` (h and jacobian).
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

import numpy as np

from bayes_filter.utils import as_covariance, as_matrix, as_vector


@runtime_checkable
class MotionModel(Protocol):
    Q: np.ndarray

    def f(self, x: np.ndarray) -> np.ndarray: ...

    def jacobian(self, x: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class MeasurementModel(Protocol):
    R: np.ndarray

    def h(self, x: np.ndarray) -> np.ndarray: ...

    def jacobian(self, x: np.ndarray) -> np.ndarray: ...

    def log_likelihood(self, y: np.ndarray, X: np.ndarray) -> np.ndarray: ...


class GaussianNoise:
    """Mixin giving a measurement model the Gaussian likelihood log N(y; h(x), R).

    NaN components of y (not measured) are ignored.
    """

    R: np.ndarray

    def log_likelihood(self, y, X) -> np.ndarray:
        y = as_vector(y, "y")
        X = np.atleast_2d(np.asarray(X, dtype=float))
        observed = ~np.isnan(y)
        if not observed.any():
            return np.zeros(X.shape[0])
        hX = np.asarray(self.h(X), dtype=float).reshape(X.shape[0], -1)
        V = y[observed] - hX[:, observed]                     # innovations, (N, m_obs)
        R = self.R[np.ix_(observed, observed)]
        L = np.linalg.cholesky(R)
        Z = np.linalg.solve(L, V.T)                           # (m_obs, N)
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        return -0.5 * (np.sum(Z**2, axis=0) + logdet + observed.sum() * np.log(2 * np.pi))


# ===================================================================================================
# Linear models
# ===================================================================================================

class LinearMotion:
    """Linear motion model x_k = A x_{k-1} + q,  q ~ N(0, Q)."""

    def __init__(self, A, Q):
        self.A = as_matrix(A, "A")
        self.Q = as_covariance(Q, "Q", dim=self.A.shape[0])
        if self.A.shape[0] != self.A.shape[1]:
            raise ValueError(f"A must be square, got shape {self.A.shape}")

    def f(self, x):
        return np.asarray(x, dtype=float) @ self.A.T

    def jacobian(self, x):
        return self.A

    def __repr__(self):
        return f"{type(self).__name__}(A={self.A.tolist()}, Q={self.Q.tolist()})"


class LinearMeasurement(GaussianNoise):
    """Linear measurement model y = H x + r,  r ~ N(0, R)."""

    def __init__(self, H, R):
        self.H = as_matrix(H, "H")
        self.R = as_covariance(R, "R", dim=self.H.shape[0])

    def h(self, x):
        return np.asarray(x, dtype=float) @ self.H.T

    def jacobian(self, x):
        return self.H

    def __repr__(self):
        return f"LinearMeasurement(H={self.H.tolist()}, R={self.R.tolist()})"


class ConstantVelocity(LinearMotion):
    """Constant velocity (CV) model, sampling time T, white acceleration noise with spectral density q_c.

    Exact discretization (Lecture 5), per dimension with state [p, v]:

        A = [[1, T],     Q = q_c [[T³/3, T²/2],
             [0, 1]]              [T²/2, T   ]]

    With ``dims=2`` the state is [px, vx, py, vy] (two independent 1-D models).
    """

    def __init__(self, T: float, q_c: float = 1.0, dims: int = 1):
        T = float(T)
        A1 = np.array([[1.0, T], [0.0, 1.0]])
        Q1 = float(q_c) * np.array([[T**3 / 3, T**2 / 2], [T**2 / 2, T]])
        super().__init__(np.kron(np.eye(dims), A1), np.kron(np.eye(dims), Q1))
        self.T, self.q_c, self.dims = T, float(q_c), dims


class ConstantAcceleration(LinearMotion):
    """Constant acceleration (CA) model, state [p, v, a], white jerk noise with spectral density q_c.

        A = [[1, T, T²/2],     Q = q_c [[T⁵/20, T⁴/8, T³/6],
             [0, 1, T   ],              [T⁴/8,  T³/3, T²/2],
             [0, 0, 1   ]]              [T³/6,  T²/2, T   ]]
    """

    def __init__(self, T: float, q_c: float = 1.0):
        T = float(T)
        A = np.array([[1.0, T, T**2 / 2], [0.0, 1.0, T], [0.0, 0.0, 1.0]])
        Q = float(q_c) * np.array([[T**5 / 20, T**4 / 8, T**3 / 6],
                                   [T**4 / 8, T**3 / 3, T**2 / 2],
                                   [T**3 / 6, T**2 / 2, T]])
        super().__init__(A, Q)
        self.T, self.q_c = T, float(q_c)


# ===================================================================================================
# Nonlinear models
# ===================================================================================================

class CoordinatedTurn:
    """Coordinated turn (CT) motion model, state x = [px, py, v, φ, ω] (HA3).

        f(x) = [px + T v cos φ,
                py + T v sin φ,
                v,
                φ + T ω,
                ω]

    The speed and the turn rate are driven by white noise (Lecture 5, Q = T Q̃):

        Q = T diag(0, 0, σ_v², 0, σ_ω²)

    Args:
        T: Sampling time [s]
        sigma_v: Speed noise standard deviation [m/s per √s]
        sigma_omega: Turn-rate noise standard deviation [rad/s per √s]
    """

    def __init__(self, T: float, sigma_v: float, sigma_omega: float):
        self.T = float(T)
        self.sigma_v, self.sigma_omega = float(sigma_v), float(sigma_omega)
        self.Q = self.T * np.diag([0.0, 0.0, self.sigma_v**2, 0.0, self.sigma_omega**2])

    def f(self, x):
        """State after one time step; x of shape (5,) or (N, 5)."""
        x = np.asarray(x, dtype=float)
        T = self.T
        # TODO: compute f(x). Use x[..., i] for component i so that batches (N, 5) work too.
        # Hint: np.stack([...], axis=-1) assembles the components
        raise NotImplementedError("Implement CoordinatedTurn.f (HA3)")

    def jacobian(self, x):
        """Jacobian df/dx at a single state x of shape (5,); shape (5, 5)."""
        x = as_vector(x, "x", dim=5)
        T = self.T
        # TODO: derive and compute the Jacobian
        raise NotImplementedError("Implement CoordinatedTurn.jacobian (HA3)")

    def __repr__(self):
        return f"CoordinatedTurn(T={self.T}, sigma_v={self.sigma_v}, sigma_omega={self.sigma_omega})"


class Bearing(GaussianNoise):
    """Bearing from a sensor at ``sensor`` = [sx, sy] to the position [x[0], x[1]]:  atan2(py − sy, px − sx)."""

    def __init__(self, sensor, R):
        self.sensor = as_vector(sensor, "sensor", dim=2)
        self.R = as_covariance(R, "R", dim=1)

    def h(self, x):
        x = np.asarray(x, dtype=float)
        s = self.sensor
        return np.arctan2(x[..., 1] - s[1], x[..., 0] - s[0])[..., None]

    def jacobian(self, x):
        x = as_vector(x, "x")
        dx, dy = x[0] - self.sensor[0], x[1] - self.sensor[1]
        H = np.zeros((1, x.size))
        H[0, :2] = [-dy, dx]
        return H / (dx**2 + dy**2)


class RangeBearing(GaussianNoise):
    """Range and bearing from a sensor at ``sensor`` = [sx, sy] to the position [x[0], x[1]]."""

    def __init__(self, sensor, R):
        self.sensor = as_vector(sensor, "sensor", dim=2)
        self.R = as_covariance(R, "R", dim=2)

    def h(self, x):
        x = np.asarray(x, dtype=float)
        dx, dy = x[..., 0] - self.sensor[0], x[..., 1] - self.sensor[1]
        return np.stack([np.hypot(dx, dy), np.arctan2(dy, dx)], axis=-1)

    def jacobian(self, x):
        x = as_vector(x, "x")
        dx, dy = x[0] - self.sensor[0], x[1] - self.sensor[1]
        r2 = dx**2 + dy**2
        r = np.sqrt(r2)
        H = np.zeros((2, x.size))
        H[0, :2] = [dx / r, dy / r]
        H[1, :2] = [-dy / r2, dx / r2]
        return H


class DualBearing(GaussianNoise):
    """Bearings from two sensors at s1 and s2 to the position [x[0], x[1]] (HA3).

        h(x) = [atan2(py − s1y, px − s1x),
                atan2(py − s2y, px − s2x)]

    Args:
        s1, s2: Sensor positions, shape (2,)
        R: Measurement noise covariance, shape (2, 2)
    """

    def __init__(self, s1, s2, R):
        self.s1 = as_vector(s1, "s1", dim=2)
        self.s2 = as_vector(s2, "s2", dim=2)
        self.R = as_covariance(R, "R", dim=2)

    def h(self, x):
        """Both bearings for x of shape (n,) -> (2,) or a batch (N, n) -> (N, 2)."""
        x = np.asarray(x, dtype=float)
        # TODO: compute both bearings; use x[..., 0] and x[..., 1] so that batches work
        raise NotImplementedError("Implement DualBearing.h (HA3)")

    def jacobian(self, x):
        """Jacobian dh/dx at a single state x of shape (n,); shape (2, n)."""
        x = as_vector(x, "x")
        # TODO: derive and compute the Jacobian (only the columns for px and py are non-zero)
        raise NotImplementedError("Implement DualBearing.jacobian (HA3)")


class NonlinearMotion:
    """Motion model from plain functions: x_k = f(x_{k-1}) + q, q ~ N(0, Q).

    Args:
        f: Function of a state (n,) or batch (N, n)
        Q: Process noise covariance (n, n) (a scalar for 1-D states)
        jacobian: Optional function x -> df/dx (n, n); needed by the EKF
    """

    def __init__(self, f: Callable, Q, jacobian: Callable | None = None):
        self._f, self._jacobian = f, jacobian
        self.Q = as_covariance(Q, "Q")

    def f(self, x):
        return np.asarray(self._f(np.asarray(x, dtype=float)), dtype=float)

    def jacobian(self, x):
        if self._jacobian is None:
            raise NotImplementedError("This NonlinearMotion has no jacobian; pass jacobian=... to use the EKF")
        return np.atleast_2d(np.asarray(self._jacobian(as_vector(x)), dtype=float))


class NonlinearMeasurement(GaussianNoise):
    """Measurement model from plain functions: y = h(x) + r, r ~ N(0, R).

    Args:
        h: Function of a state (n,) -> (m,) or batch (N, n) -> (N, m)
        R: Measurement noise covariance (m, m) (a scalar for scalar measurements)
        jacobian: Optional function x -> dh/dx (m, n); needed by the EKF
    """

    def __init__(self, h: Callable, R, jacobian: Callable | None = None):
        self._h, self._jacobian = h, jacobian
        self.R = as_covariance(R, "R")

    def h(self, x):
        x = np.asarray(x, dtype=float)
        out = np.asarray(self._h(x), dtype=float)
        m = self.R.shape[0]
        return out.reshape(x.shape[:-1] + (m,)) if x.ndim > 1 else out.reshape(m)

    def jacobian(self, x):
        if self._jacobian is None:
            raise NotImplementedError("This NonlinearMeasurement has no jacobian; pass jacobian=... to use the EKF")
        return np.atleast_2d(np.asarray(self._jacobian(as_vector(x)), dtype=float))


class MapConstraint:
    """Measurement model that adds map information to another measurement model (HA4).

    The likelihood is the base model's likelihood where ``is_allowed(X)`` holds and zero (log: −∞)
    elsewhere, so particles in forbidden areas (e.g. inside houses) get weight zero.

    Args:
        base: The measurement model of the actual sensor
        is_allowed: Function mapping a batch of states (N, n) to a boolean array (N,)
    """

    def __init__(self, base, is_allowed: Callable[[np.ndarray], np.ndarray]):
        self.base, self.is_allowed = base, is_allowed
        self.R = base.R

    def h(self, x):
        return self.base.h(x)

    def jacobian(self, x):
        return self.base.jacobian(x)

    def log_likelihood(self, y, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        allowed = np.asarray(self.is_allowed(X), dtype=bool).reshape(X.shape[0])
        return np.where(allowed, self.base.log_likelihood(y, X), -np.inf)
