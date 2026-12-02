# SSY345: Sensor Fusion and Non-Linear Filtering
## Student Starter Toolbox (`bayes_filter`)

Welcome to **SSY345: Sensor Fusion and Non-Linear Filtering**! Throughout this course, you will build your own Bayesian filtering toolbox in Python.

By the end of the course, your toolbox will support:
1. **HA1:** Gaussian densities: affine transformations, Monte Carlo moment approximation, joint densities and conditioning, Gaussian mixtures, and sigma ellipses.
2. **HA2:** Simulation of state and measurement sequences, and the Kalman filter (including missing and multirate measurements).
3. **HA3:** The coordinated turn and dual-bearing models, sigma points, and the EKF, UKF and CKF.
4. **HA4:** The Rauch-Tung-Striebel smoother and particle filters (including map information).

**Project:** orientation estimation with your phone (package `orientation/`, notebook `notebooks/Project.ipynb`). You implement the filter in `orientation/ekf.py`, run it live with `python -m orientation.run_filter`, and analyse your saved runs in the notebook; see the notebook for the set-up (phyphox and the phone's hotspot).

---

## 0. Getting the repository, and keeping it up to date

**Do not fork this repository.** Forks of a public repository are always public, and you are not allowed to
make your solutions publicly available.

* **Simplest:** clone it and work in your local copy: `git clone <this repository's URL>`.
* **If you want your own remote** (to work on several computers, or with your project partner): create a new
  **private** repository on GitHub (or another service), and add this repository as a second remote called
  `course`:
  ```bash
  git clone <your private repository's URL> ssy345
  cd ssy345
  git remote add course <this repository's URL>
  git pull course main            # the first time: git pull course main --allow-unrelated-histories
  git push origin main
  ```
* **New material is released during the course** (the next assignment, the project, practice-session notebooks).
  Get it with `git pull` (or `git pull course main` with your own remote). Commit your own work first. New
  releases add files and rarely change files you have edited; if git reports a conflict, keep your own code.
* Material in this repository may still change until the assignment is handed out on Canvas, so do not start
  before that.

---

## 1. Quickstart & Setup

You need conda, for example [Miniforge](https://github.com/conda-forge/miniforge) (Windows, macOS, Linux).
From the root of this repository, create the course environment once:
```bash
conda env create -f environment.yml
conda activate ssy345
```
This installs Python 3.11, NumPy, SciPy, Matplotlib, pytest and JupyterLab, and the course packages
(`bayes_filter` and `orientation`) in editable mode: any changes you make in `bayes_filter/` or `orientation/` are
used directly when you run the tests or import them in a notebook. Activate the environment
(`conda activate ssy345`) every time you open a new terminal.

Check the set-up with `pytest tests/test_tools.py`, and start Jupyter with `jupyter lab`.

If `environment.yml` changes during the course: `conda env update -f environment.yml --prune`.

---

## 2. Recommended Workflow for Each Assignment

### Step 1: Read the assignment
Open the assignment notebook `notebooks/HA<n>.ipynb` and read the background and the tasks.

### Step 2: Implement functions in `bayes_filter/`
Open the files listed below and find the functions that raise `NotImplementedError`. Each has a docstring with the equations, the argument shapes and hints (`# TODO`).

### Step 3: Run the tests
```bash
pytest -v tests/test_ha1.py     # Home Assignment 1
pytest -v tests/test_ha2.py     # Home Assignment 2
pytest -v tests/test_ha3.py     # Home Assignment 3
pytest -v tests/test_ha4.py     # Home Assignment 4
```

The test messages explain what is expected when something is wrong.

### Step 4: Solve the analysis tasks in the notebook
Each assignment is described in `notebooks/HA<n>.ipynb`: background, tasks, and cells for your code and
answers. Start Jupyter from the repository root (`jupyter lab`) and work through the tasks; the notebook
uses the functions you implemented in Step 2.

### Step 5: Hand in the executed notebook
Run *Kernel → Restart Kernel and Run All Cells*, check that all figures and answers are there, and save.
Export it with *File → Save and Export Notebook As → HTML*, and upload both `notebooks/HA<n>.ipynb` and the
`.html` file. Derivations can be typed with LaTeX or added as scanned notes (drag the image into the answer
cell, so that it is stored inside the notebook).

---

## 3. Assignment Map

| Assignment | What you implement | Test file |
| :--- | :--- | :--- |
| **HA1** | `gaussian.py`: `affine_transform`, `monte_carlo_transform`, `joint_gaussian`, `condition_gaussian`, `posterior`, `mixture_mean`<br>`plotting.py`: `sigma_ellipse` | `tests/test_ha1.py` |
| **HA2** | `simulate.py`: `simulate_states`, `simulate_measurements`<br>`kalman.py`: `kf_predict`, `kf_predict_measurement`, `kf_update`, `kalman_filter` | `tests/test_ha2.py` |
| **HA3** | `models.py`: `CoordinatedTurn` (`f`, `jacobian`), `DualBearing` (`h`, `jacobian`)<br>`nonlinear.py`: `sigma_points`, `linearized_transform`, `sigma_point_transform`, `nonlinear_predict`, `nonlinear_predict_measurement` | `tests/test_ha3.py` |
| **HA4** | `smoothing.py`: `rts_step`, `rts_smoother`<br>`particles.py`: `resample`, `pf_step`, `particle_filter` | `tests/test_ha4.py` |

Later assignments reuse your earlier functions: the Kalman filter (HA2) uses `affine_transform` and
`condition_gaussian` (HA1), and the `kalman_filter` loop you write in HA2 runs the EKF, UKF and CKF
once the HA3 functions are done.

---

## 4. The toolbox in a nutshell

```python
import numpy as np
from bayes_filter import Gaussian
from bayes_filter.models import ConstantVelocity, LinearMeasurement
from bayes_filter.simulate import simulate_states, simulate_measurements
from bayes_filter.kalman import kalman_filter

prior = Gaussian([0.0, 1.0], np.diag([1.0, 0.5]))      # p(x_0) = N(mean, cov)
motion = ConstantVelocity(T=0.1, q_c=1.0)               # has f, jacobian and Q
sensor = LinearMeasurement([[1.0, 0.0]], [[0.5]])       # has h, jacobian and R

rng = np.random.default_rng(1)
X = simulate_states(prior, motion, K=100, rng=rng)       # (101, 2): x_0 ... x_100
Y = simulate_measurements(X[1:], sensor, rng=rng)        # (100, 1): y_1 ... y_100

res = kalman_filter(Y, prior, motion, sensor)            # method="kf", "ekf", "ukf" or "ckf"
res.filtered.mean, res.filtered.cov                      # (100, 2), (100, 2, 2)
res.filtered[10]                                         # the Gaussian p(x_11 | y_1:11)
```

## 5. Key Python & NumPy Guidelines

1. **Vector shapes:** vectors are 1-D arrays of shape `(n,)`, not `(n, 1)` or `(1, n)`. A 5-D state is `np.array([px, py, v, phi, omega])` with `x.shape == (5,)`.
2. **Sequences:** one row per time step: states `(K, n)`, covariances `(K, n, n)`, measurements `(K, m)`. Missing measurements are `NaN`.
3. **Matrix multiplication:** use `@` (`A @ x`, `H @ P @ H.T + R`); `*` is element-wise.
4. **Batches of states:** model functions `f` and `h` must also work for many states at once, shape `(N, n)` (sigma points, particles). Write `x[..., 0]` instead of `x[0]`.
5. **Randomness:** every random function takes `rng=np.random.default_rng(seed)`, so results are reproducible.
6. **Covariance symmetry:** round-off can make `A @ P @ A.T` slightly asymmetric; use `symmetrize(P)` from `bayes_filter.utils`.
