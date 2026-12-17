"""Deterministic verification suite for orbit propagation and visibility checks."""

from __future__ import annotations

import unittest

import numpy as np

from config import SimulationConfig
from orbits import WalkerCircularPropagator, propagate_constellation
from visibility import (
    STATUS_EARTH_BLOCKED,
    STATUS_OUT_OF_FOV,
    STATUS_OUT_OF_RANGE,
    STATUS_SELF,
    STATUS_VISIBLE,
    compute_boresights,
    compute_visibility,
    compute_visibility_batch,
)


class TestVisibilityGeometry(unittest.TestCase):
    """Sanity checks using deterministic satellite geometry."""

    def setUp(self) -> None:
        self.r_e = 6371.0
        self.h_atm = 100.0
        self.r_max = 6000.0
        self.theta_max = 45.0

    def _assert_matrix_invariants(self, M: np.ndarray, status: np.ndarray, n_sats: int) -> None:
        self.assertEqual(M.shape, (n_sats, n_sats))
        self.assertEqual(status.shape, (n_sats, n_sats))
        self.assertEqual(M.dtype, np.uint8)
        self.assertEqual(status.dtype, np.uint8)
        np.testing.assert_array_equal(np.diag(M), np.zeros(n_sats, dtype=np.uint8))
        np.testing.assert_array_equal(np.diag(status), np.full(n_sats, STATUS_SELF, dtype=np.uint8))

    def test_opposite_sides_of_earth_blocked(self) -> None:
        """Two satellites on opposite sides of Earth must be blocked by Earth."""
        positions = np.array(
            [
                [7171.0, 0.0, 0.0],
                [-7171.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        boresights = np.array(
            [
                [-1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Use a large r_max so occlusion is isolated, and also verify Earth priority with default r_max.
        for r_max in (20000.0, self.r_max):
            M, status = compute_visibility(
                positions, boresights, r_e=self.r_e, h_atm=self.h_atm, r_max=r_max, theta_max_deg=self.theta_max
            )
            self._assert_matrix_invariants(M, status, 2)
            self.assertEqual(int(M[0, 1]), 0)
            self.assertEqual(int(M[1, 0]), 0)
            self.assertEqual(int(status[0, 1]), STATUS_EARTH_BLOCKED)
            self.assertEqual(int(status[1, 0]), STATUS_EARTH_BLOCKED)

    def test_clear_los_within_range_and_cone(self) -> None:
        """Two satellites within range and gimbal cone with clear LOS must be visible."""
        positions = np.array(
            [
                [7171.0, 0.0, 0.0],
                [7171.0, 2000.0, 0.0],
            ],
            dtype=np.float64,
        )
        boresights = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        M, status = compute_visibility(
            positions, boresights, r_e=self.r_e, h_atm=self.h_atm, r_max=self.r_max, theta_max_deg=self.theta_max
        )
        self._assert_matrix_invariants(M, status, 2)
        self.assertEqual(int(M[0, 1]), 1)
        self.assertEqual(int(M[1, 0]), 1)
        self.assertEqual(int(status[0, 1]), STATUS_VISIBLE)

    def test_directed_asymmetry(self) -> None:
        """Sat 0 pointing toward sat 1 while sat 1 points away produces asymmetric M."""
        positions = np.array(
            [
                [7171.0, 0.0, 0.0],
                [7171.0, 2000.0, 0.0],
            ],
            dtype=np.float64,
        )
        boresights = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],  # Points away from sat 0
            ],
            dtype=np.float64,
        )
        M, status = compute_visibility(
            positions, boresights, r_e=self.r_e, h_atm=self.h_atm, r_max=self.r_max, theta_max_deg=self.theta_max
        )
        self._assert_matrix_invariants(M, status, 2)
        self.assertEqual(int(M[0, 1]), 1)
        self.assertEqual(int(M[1, 0]), 0)
        self.assertEqual(int(status[0, 1]), STATUS_VISIBLE)
        self.assertEqual(int(status[1, 0]), STATUS_OUT_OF_FOV)

    def test_out_of_range(self) -> None:
        """Satellites with clear LOS and aligned FOV beyond R_MAX get status == 3."""
        positions = np.array(
            [
                [7171.0, 0.0, 0.0],
                [7171.0, 7500.0, 0.0],  # Distance 7500 > 6000; closest point to origin is 7171 > 6471
            ],
            dtype=np.float64,
        )
        boresights = np.array(
            [
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        M, status = compute_visibility(
            positions, boresights, r_e=self.r_e, h_atm=self.h_atm, r_max=self.r_max, theta_max_deg=self.theta_max
        )
        self._assert_matrix_invariants(M, status, 2)
        self.assertEqual(int(M[0, 1]), 0)
        self.assertEqual(int(M[1, 0]), 0)
        self.assertEqual(int(status[0, 1]), STATUS_OUT_OF_RANGE)
        self.assertEqual(int(status[1, 0]), STATUS_OUT_OF_RANGE)

    def test_segment_not_infinite_line(self) -> None:
        """Two nearby satellites whose infinite line crosses Earth must still have clear LOS."""
        positions = np.array(
            [
                [7171.0, 0.0, 0.0],
                [8000.0, 0.0, 0.0],  # Infinite line passes through origin, but segment [7171, 8000] does not
            ],
            dtype=np.float64,
        )
        boresights = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        M, status = compute_visibility(
            positions, boresights, r_e=self.r_e, h_atm=self.h_atm, r_max=self.r_max, theta_max_deg=self.theta_max
        )
        self._assert_matrix_invariants(M, status, 2)
        self.assertEqual(int(M[0, 1]), 1)
        self.assertEqual(int(status[0, 1]), STATUS_VISIBLE)

    def test_batch_propagation_and_boresight_modes(self) -> None:
        """Propagator and batch visibility produce valid shapes, dtypes, and orbital radii."""
        cfg = SimulationConfig(N=12, T=15, dt=10.0)
        propagator = WalkerCircularPropagator(cfg)
        _, positions, velocities = propagate_constellation(cfg, propagator=propagator)

        self.assertEqual(positions.shape, (15, 12, 3))
        self.assertEqual(velocities.shape, (15, 12, 3))
        radii = np.linalg.norm(positions, axis=-1)
        np.testing.assert_allclose(radii, cfg.orbital_radius, rtol=1e-12)

        rings = propagator.orbit_rings(num_points=64)
        self.assertEqual(rings.shape, (cfg.num_planes, 64, 3))
        np.testing.assert_allclose(np.linalg.norm(rings, axis=-1), cfg.orbital_radius, rtol=1e-12)

        for mode in ("along_track", "nadir", "cross_track"):
            mode_cfg = SimulationConfig(N=12, T=15, dt=10.0, gimbal_mode=mode)
            bor = compute_boresights(positions, velocities, mode=mode)
            self.assertEqual(bor.shape, (15, 12, 3))
            np.testing.assert_allclose(np.linalg.norm(bor, axis=-1), 1.0, rtol=1e-12)

            M_batch, st_batch = compute_visibility_batch(positions, velocities=velocities, config=mode_cfg)
            self.assertEqual(M_batch.shape, (15, 12, 12))
            self.assertEqual(st_batch.shape, (15, 12, 12))
            self.assertEqual(M_batch.dtype, np.uint8)
            self.assertEqual(st_batch.dtype, np.uint8)
            for t_idx in range(15):
                self._assert_matrix_invariants(M_batch[t_idx], st_batch[t_idx], 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
