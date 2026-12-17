# Satellite Constellation Visibility Simulator

A modular Python simulation and 3D visualization toolkit for modeling $N$ Earth-orbiting satellites, evaluating directed inter-satellite line-of-sight (LOS) visibility under Earth occlusion, range, and conical gimbal field-of-view (FOV) constraints, and exporting time-series binary visibility matrices $M(t) \in \{0, 1\}^{N \times N}$.

## Quick Start

Requires Python 3.10+ (verified on Python 3.12). Create `venv`, install dependencies, and launch:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install numpy matplotlib

# Interactive 3D viewer + live N×N matrix heatmap
.\venv\Scripts\python.exe main.py --mode view

# Headless batch export (saves .npy and .csv to outputs/)
.\venv\Scripts\python.exe main.py --mode export --n 12 --steps 60 --dt 10

# Run unit tests
.\venv\Scripts\python.exe test_visibility.py
```

## Features

- **Walker-Style Circular Orbit Propagator (`orbits.py`)**: Pure NumPy Keplerian propagation returning `(T, N, 3)` ECI positions (km) and velocities (km/s).
- **Swappable Propagator Interface**: `OrbitPropagator` protocol lets you drop in Skyfield / SGP4 TLE data without touching visibility or plotting code.
- **Vectorized Visibility Kernel (`visibility.py`)**: Computes directed `uint8` binary matrices `M` and diagnostic `status` matrices across all pairs $(i, j)$ in one vectorized pass.
- **Interactive 3D & Matrix Dashboard (`visualize.py`)**: Side-by-side 3D Earth, orbital rings, focus satellite gimbal cone, color-coded LOS links, and live $N \times N$ heatmap with **Play/Pause**, **Time Step**, and **Focus Sat** sliders.
- **Headless Batch CLI (`main.py`)**: Exports full `(T, N, N)` `uint8` visibility tensors (`visibility_matrices.npy`) and `t = 0` CSV snapshots (`matrix_t000.csv`).

## Project Layout

```text
├── config.py           # Simulation constants and validated SimulationConfig dataclass
├── orbits.py           # OrbitPropagator protocol and WalkerCircularPropagator
├── visibility.py       # Vectorized boresight, Earth occlusion, range, and FOV kernels
├── visualize.py        # ConstellationVisualizer (3D scene + N×N heatmap + widgets)
├── main.py             # CLI entry point (--mode view | export)
├── test_visibility.py  # Deterministic geometry and batch propagation/visibility tests
└── outputs/            # Generated exports (visibility_matrices.npy, matrix_t000.csv)
```

## Usage & Controls

### Interactive Viewer (`--mode view`)

```powershell
.\venv\Scripts\python.exe main.py --mode view --gimbal-mode along_track --focus-sat 0
```

- **Controls**: **Play/Pause** button, **Time Step** slider (`0..T-1`), and **Focus Sat** slider (`0..N-1`). Drag the 3D viewport to rotate.
- **3D Link Colors**:
  - **Green solid**: Visible (`status = 1`, `M[focus, j] = 1`)
  - **Red dashed**: Blocked by Earth + atmosphere (`status = 2`)
  - **Gray dotted**: Out of range (`status = 3`) or outside gimbal FOV (`status = 4`)

### Headless Export (`--mode export`)

```powershell
.\venv\Scripts\python.exe main.py --mode export --n 12 --steps 60 --dt 10
```

Outputs written to `--output-dir` (default `outputs/`):
- `visibility_matrices.npy`: `uint8` array of shape `(T, N, N)`
- `matrix_t000.csv`: Integer CSV snapshot of $M(0)$

## CLI & Configuration Reference

All defaults are centralized in `config.py` (`SimulationConfig`).

| CLI Flag | Config Name | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode` | — | `view` | `view` (interactive GUI) or `export` (headless batch) |
| `--n` | `N` | `12` | Number of satellites |
| `--steps` | `T` | `360` | Total simulation time steps |
| `--dt` | `dt` | `10.0` | Time step size (s) |
| `--altitude` | `altitude` | `800.0` | Circular orbital altitude (km) |
| `--r-max` | `R_MAX` | `6000.0` | Max inter-satellite link range (km) |
| `--theta-max` | `theta_max` | `45.0` | Conical gimbal half-angle (deg) |
| `--gimbal-mode` | `gimbal_mode` | `along_track` | `along_track`, `nadir`, or `cross_track` |
| `--focus-sat` | `focus_sat` | `0` | Initial focus satellite index |
| `--output-dir` | — | `outputs` | Output directory for exported files |

Fixed orbital/Earth defaults in `config.py`: `NUM_PLANES = 3`, `INCLINATION_DEG = 55.0`, `WALKER_F = 1`, `R_E = 6371.0` km, `h_atm = 100.0` km, `MU_EARTH = 398600.4418` $\text{km}^3/\text{s}^2$.

## Visibility Model

Diagonal entries are fixed to `M[i, i] = 0` (`status = 0`). For each ordered pair $i \neq j$ with $\mathbf{v} = \mathbf{p}_j - \mathbf{p}_i$ and $d = \|\mathbf{v}\|$:

1. **Range**: $d \le R_{\max}$
2. **Earth + Atmosphere Occlusion (finite segment)**:
   $$u = \operatorname{clip}\!\left(-\frac{\mathbf{p}_i \cdot \mathbf{v}}{\mathbf{v} \cdot \mathbf{v}},\, 0,\, 1\right), \quad \|\mathbf{p}_i + u\mathbf{v}\|^2 > (R_E + h_{\text{atm}})^2$$
3. **Conical Gimbal FOV**:
   $$\hat{\mathbf{b}}_i \cdot \frac{\mathbf{v}}{d} \ge \cos(\theta_{\max})$$

Pointing vector $\hat{\mathbf{b}}_i$ is derived from `gimbal_mode`: `along_track` ($\hat{\mathbf{v}}_i$), `nadir` ($-\hat{\mathbf{p}}_i$), or `cross_track` ($\widehat{\mathbf{p}_i \times \mathbf{v}_i}$). Because $\hat{\mathbf{b}}_i$ and $\hat{\mathbf{b}}_j$ are independent, $M(t)$ is generally asymmetric.

| `status` Code | Constant | Meaning |
| :---: | :--- | :--- |
| `0` | `STATUS_SELF` | Self-link ($i = j$) |
| `1` | `STATUS_VISIBLE` | All checks pass (`M[i, j] = 1`) |
| `2` | `STATUS_EARTH_BLOCKED` | Blocked by Earth + atmosphere (prioritized when hidden) |
| `3` | `STATUS_OUT_OF_RANGE` | Clear LOS, $d > R_{\max}$ |
| `4` | `STATUS_OUT_OF_FOV` | Clear LOS and in range, outside gimbal cone |

## Extending with Skyfield / TLEs

Implement `OrbitPropagator` from `orbits.py` and pass it to `propagate_constellation`:

```python
from config import SimulationConfig
from orbits import propagate_constellation

class TLEPropagator:
    def propagate(self, times_s):
        # Return (positions, velocities) of shape (T, N, 3) in km and km/s
        ...

    def orbit_rings(self, num_points=240):
        # Return reference orbit paths of shape (K, num_points, 3) in km
        ...

times_s, pos, vel = propagate_constellation(SimulationConfig(), propagator=TLEPropagator())
```

## Verification

```powershell
.\venv\Scripts\python.exe test_visibility.py
```

Covers opposite-side Earth occlusion, clear LOS visibility, directed asymmetry, out-of-range detection, finite-segment vs. infinite-line occlusion, orbital ring geometry, boresight modes, `uint8` dtypes, `(N, N)` / `(T, N, N)` shapes, and zero diagonals.
