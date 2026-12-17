"""CLI entry point for satellite visibility simulation and export."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import config as cfg
from config import SimulationConfig, VALID_GIMBAL_MODES
from orbits import WalkerCircularPropagator, propagate_constellation
from visibility import compute_boresights, compute_visibility_batch


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for view and headless export modes."""
    parser = argparse.ArgumentParser(
        description="Simulate N satellites orbiting Earth and compute directed visibility matrices M(t)."
    )
    parser.add_argument(
        "--mode",
        choices=["view", "export"],
        default="view",
        help="Run mode: 'view' for interactive 3D visualization, 'export' for headless batch output.",
    )
    parser.add_argument("--n", type=int, default=cfg.N, help="Number of satellites (default: %(default)s).")
    parser.add_argument(
        "--steps", type=int, default=cfg.T, help="Number of simulation time steps (default: %(default)s)."
    )
    parser.add_argument("--dt", type=float, default=cfg.dt, help="Time step in seconds (default: %(default)s).")
    parser.add_argument(
        "--altitude",
        type=float,
        default=cfg.altitude,
        help="Orbital altitude in km (default: %(default)s).",
    )
    parser.add_argument(
        "--r-max",
        type=float,
        default=cfg.R_MAX,
        help="Max communication range in km (default: %(default)s).",
    )
    parser.add_argument(
        "--theta-max",
        type=float,
        default=cfg.theta_max,
        help="Gimbal half-angle in degrees (default: %(default)s).",
    )
    parser.add_argument(
        "--gimbal-mode",
        choices=VALID_GIMBAL_MODES,
        default=cfg.gimbal_mode,
        help="Gimbal pointing mode (default: %(default)s).",
    )
    parser.add_argument(
        "--focus-sat",
        type=int,
        default=cfg.focus_sat,
        help="Initial focus satellite index for visualization (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for exported files (default: %(default)s).",
    )
    return parser.parse_args(argv)


def run_export(
    matrices: np.ndarray,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save visibility tensor `(T, N, N)` as `.npy` and step 0 as `.csv`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / "visibility_matrices.npy"
    csv_path = output_dir / "matrix_t000.csv"

    np.save(npy_path, matrices)
    np.savetxt(csv_path, matrices[0], fmt="%d", delimiter=",")
    return npy_path, csv_path


def main(argv: list[str] | None = None) -> None:
    """Execute simulation in either headless export mode or interactive view mode."""
    args = parse_args(argv)
    focus_sat = min(max(args.focus_sat, 0), args.n - 1)
    sim_config = SimulationConfig(
        N=args.n,
        T=args.steps,
        dt=args.dt,
        altitude=args.altitude,
        R_MAX=args.r_max,
        theta_max=args.theta_max,
        gimbal_mode=args.gimbal_mode,
        focus_sat=focus_sat,
    )

    propagator = WalkerCircularPropagator(sim_config)
    _, positions, velocities = propagate_constellation(sim_config, propagator=propagator)
    boresights = compute_boresights(positions, velocities, mode=sim_config.gimbal_mode)
    matrices, statuses = compute_visibility_batch(
        positions=positions,
        boresights=boresights,
        config=sim_config,
    )

    if args.mode == "export":
        npy_path, csv_path = run_export(matrices, args.output_dir)
        print(
            f"Exported visibility matrices with shape {matrices.shape} and dtype {matrices.dtype}.\n"
            f"  NPY: {npy_path}\n"
            f"  CSV: {csv_path}\n"
            f"  Total directed links across all steps: {int(matrices.sum())}"
        )
        return

    from visualize import launch_visualizer

    orbit_rings = propagator.orbit_rings()
    launch_visualizer(
        positions=positions,
        boresights=boresights,
        matrices=matrices,
        statuses=statuses,
        orbit_rings=orbit_rings,
        config=sim_config,
    )


if __name__ == "__main__":
    main()
