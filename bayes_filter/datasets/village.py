"""The village map of HA4 (bicycle tracking) - Python port of isOnRoad.m and MapProblemGetPoint.m.

The village occupies 1 < x < 11, 1 < y < 9. The bicycle is always on the road, i.e. inside the village and
outside the nine rectangular buildings below.
"""

from pathlib import Path
from typing import Optional

import numpy as np

_DIR = Path(__file__).resolve().parent

#: Village boundary (x_min, x_max, y_min, y_max)
VILLAGE_BOUNDS = (1.0, 11.0, 1.0, 9.0)

#: Buildings as (x_min, x_max, y_min, y_max)
VILLAGE_HOUSES = np.array([
    [2.0, 4.0, 5.2, 8.3],   # house 1
    [2.0, 4.0, 3.7, 4.4],   # house 2
    [2.0, 4.0, 2.0, 3.2],   # house 3
    [5.0, 7.0, 1.0, 2.2],   # house 4
    [5.0, 7.0, 2.8, 5.5],   # house 5
    [5.0, 7.0, 6.2, 9.0],   # house 6
    [8.0, 10.0, 4.6, 8.4],  # house 7
    [8.0, 10.0, 2.4, 4.0],  # house 8
    [8.0, 10.0, 1.7, 1.8],  # house 9
])


def is_on_road(x, y) -> np.ndarray:
    """Which points are on the road (inside the village and not inside a building).

    Equivalent to isOnRoad.m: building borders count as inside the building, the village border as outside.

    Args:
        x, y: Arrays (or scalars) of equal size with x and y coordinates

    Returns:
        Boolean array of the same shape as x
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xmin, xmax, ymin, ymax = VILLAGE_BOUNDS
    inside_village = (x > xmin) & (x < xmax) & (y > ymin) & (y < ymax)
    xs, ys = x[..., None], y[..., None]
    H = VILLAGE_HOUSES
    in_house = ((xs >= H[:, 0]) & (xs <= H[:, 1]) & (ys >= H[:, 2]) & (ys <= H[:, 3])).any(axis=-1)
    return inside_village & ~in_house


def plot_village(ax, color: str = "k", house_color: str = "0.85"):
    """Draws the village (boundary and buildings) on a Matplotlib Axes."""
    from matplotlib.patches import Rectangle
    xmin, xmax, ymin, ymax = VILLAGE_BOUNDS
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, ec=color, lw=1.5))
    for x0, x1, y0, y1 in VILLAGE_HOUSES:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=house_color, ec=color, lw=1))
    ax.set_xlim(xmin - 0.2, xmax + 0.2)
    ax.set_ylim(ymin - 0.2, ymax + 0.2)
    ax.set_aspect("equal")
    return ax


def load_village_trajectory(name: str = "long") -> np.ndarray:
    """Example bicycle trajectories clicked in MapProblemGetPoint.m (MATLAB course material).

    Args:
        name: 'long' (140 positions, 2021 material) or 'short' (51 positions, 2026 solution)

    Returns:
        Xp: Positions of shape (K, 2)
    """
    with np.load(_DIR / "ha4_village_trajectories.npz") as d:
        if name not in d:
            raise ValueError(f"Unknown trajectory '{name}'. Available: {list(d.keys())}")
        return d[name].copy()


def record_village_trajectory(ax=None) -> np.ndarray:
    """Click a bicycle trajectory in the village (like MapProblemGetPoint.m).

    Left-click to add points, press Enter (or right-click) to finish. Requires an interactive Matplotlib
    backend (e.g. ``%matplotlib widget`` or ``%matplotlib qt`` in Jupyter, or a plain Python script).

    Returns:
        Xp: Clicked positions of shape (K, 2)
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 7))
    plot_village(ax)
    ax.set_title("Click a trajectory, press Enter to finish")
    pts = plt.ginput(n=-1, timeout=0)
    Xp = np.array(pts, dtype=float).reshape(-1, 2)
    ax.plot(Xp[:, 0], Xp[:, 1], "-*")
    return Xp
