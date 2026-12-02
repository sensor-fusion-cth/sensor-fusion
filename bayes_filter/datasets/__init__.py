"""Course datasets.

HA2 Scenario 2 (train tracking):

* ``load_ha2_speed_calibration()`` - calibration data for the speed sensor (MATLAB: SensorMeasurements.mat).
* ``load_ha2_train_measurements(realization)`` - position/speed measurement sequences of the train
  (MATLAB: output of ``Generate_y_seq()``). Several independent realizations are available.

HA3 task 3 / HA4 task 1:

* ``generate_turn_track(T, K)`` - the true coordinated-turn trajectory given in the assignment
  ("Generate true track" table): straight line, two 90-degree turns, straight line.

HA4 task 3 (bicycle in a village): see ``bayes_filter.datasets.village``.
"""

from pathlib import Path
from typing import Dict

import numpy as np

_DIR = Path(__file__).resolve().parent

#: Sampling time of the HA2 train measurement sequences [s] (speed sensor rate, 10 Hz)
HA2_SAMPLING_TIME = 0.1


def load_ha2_speed_calibration() -> Dict[str, np.ndarray]:
    """Speed-sensor calibration measurements, recorded at known constant speeds.

    Returns:
        Dictionary {true speed in m/s: measurements of shape (2000,)} with keys 0, 10 and 20.
    """
    with np.load(_DIR / "ha2_speed_calibration.npz") as d:
        return {0: d["v0"].copy(), 10: d["v10"].copy(), 20: d["v20"].copy()}


def ha2_num_realizations() -> int:
    """Number of available train measurement realizations."""
    with np.load(_DIR / "ha2_train_measurements.npz") as d:
        return d["Y"].shape[0]


def load_ha2_train_measurements(realization: int = 0) -> np.ndarray:
    """Measurement sequence of the train (HA2 Scenario 2), sampled every HA2_SAMPLING_TIME seconds.

    Column 0 is the position measurement [m] (5 Hz: NaN at every other time step, when only the speed
    sensor reports), column 1 the speed measurement [m/s] (10 Hz).

    Args:
        realization: Which independent noise realization to load (0 ... ha2_num_realizations() - 1)

    Returns:
        Y: Array of shape (2000, 2)
    """
    with np.load(_DIR / "ha2_train_measurements.npz") as d:
        Y = d["Y"]
        if not 0 <= realization < Y.shape[0]:
            raise ValueError(f"realization must be in 0 ... {Y.shape[0] - 1}, got {realization}")
        return Y[realization].copy()


def generate_turn_track(T: float = 0.1, K: int = 800) -> np.ndarray:
    """True trajectory of HA3 task 3 / HA4 task 1 (Python version of the "Generate true track" table).

    Starts at [0, 0, 20, -pi/2, 0] and follows the coordinated turn model without noise; the turn rate is
    set to pi/301/T during two intervals, giving a straight line, two 90-degree turns and a straight line.

    Returns:
        X: States x_0 ... x_K of shape (K + 1, 5), state [px, py, v, phi, omega]
    """
    from bayes_filter.models import CoordinatedTurn
    ct = CoordinatedTurn(T, 0.0, 0.0)
    omega = np.zeros(K + 1)
    omega[199:350] = np.pi / 301 / T     # MATLAB omega(200:350), 1-based
    omega[449:600] = np.pi / 301 / T     # MATLAB omega(450:600)
    X = np.zeros((K + 1, 5))
    X[0] = [0.0, 0.0, 20.0, -np.pi / 2, 0.0]
    for k in range(1, K + 1):
        X[k] = ct.f(X[k - 1])
        X[k, 4] = omega[k]
    return X


__all__ = [
    "HA2_SAMPLING_TIME",
    "load_ha2_speed_calibration",
    "load_ha2_train_measurements",
    "ha2_num_realizations",
    "generate_turn_track",
]
