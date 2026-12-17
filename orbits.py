"""Pure NumPy Keplerian circular orbit propagator.

Designed around the `OrbitPropagator` protocol so the analytical Walker
propagator can be swapped for Skyfield / TLE propagation without changing
downstream visibility or visualization code.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from config import DEFAULT_CONFIG, SimulationConfig


@runtime_checkable
class OrbitPropagator(Protocol):
    """Interface for satellite orbit propagators returning ECI states in km and km/s."""

    def propagate(self, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(positions, velocities)` of shape `(T, N, 3)` for timestamps in seconds."""
        ...

    def orbit_rings(self, num_points: int = 240) -> np.ndarray:
        """Return closed reference orbit paths of shape `(K, num_points, 3)` in km."""
        ...


def _circular_eci_state(
    radius_km: float,
    speed_km_s: float,
    inclination_rad: float,
    raan_rad: np.ndarray,
    arg_lat_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert circular orbital angles `(RAAN, argument of latitude)` to ECI state vectors."""
    raan, arg_lat = np.broadcast_arrays(raan_rad, arg_lat_rad)
    cos_o, sin_o = np.cos(raan), np.sin(raan)
    cos_u, sin_u = np.cos(arg_lat), np.sin(arg_lat)
    cos_i, sin_i = np.cos(inclination_rad), np.sin(inclination_rad)

    x = radius_km * (cos_o * cos_u - sin_o * sin_u * cos_i)
    y = radius_km * (sin_o * cos_u + cos_o * sin_u * cos_i)
    z = radius_km * (sin_u * sin_i)

    vx = speed_km_s * (-cos_o * sin_u - sin_o * cos_u * cos_i)
    vy = speed_km_s * (-sin_o * sin_u + cos_o * cos_u * cos_i)
    vz = speed_km_s * (cos_u * sin_i)

    return np.stack((x, y, z), axis=-1), np.stack((vx, vy, vz), axis=-1)


class WalkerCircularPropagator:
    """Analytical Keplerian propagator for an evenly spaced Walker-style constellation."""

    def __init__(self, config: SimulationConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.radius_km = config.orbital_radius
        self.speed_km_s = float(np.sqrt(config.mu_earth / self.radius_km))
        self.mean_motion_rad_s = float(np.sqrt(config.mu_earth / (self.radius_km**3)))
        self.inclination_rad = float(np.deg2rad(config.inclination_deg))

        self.active_planes = min(config.num_planes, config.N)
        self.plane_raans_rad = np.linspace(0.0, 2.0 * np.pi, self.active_planes, endpoint=False)

        # Distribute N satellites as evenly as possible across orbital planes.
        base_count, remainder = divmod(config.N, self.active_planes)
        raans: list[float] = []
        u0s: list[float] = []
        plane_ids: list[int] = []

        for plane_idx, omega in enumerate(self.plane_raans_rad):
            sats_in_plane = base_count + (1 if plane_idx < remainder else 0)
            phase_offset = 2.0 * np.pi * config.walker_f * plane_idx / config.N
            u_plane = (
                np.linspace(0.0, 2.0 * np.pi, sats_in_plane, endpoint=False) + phase_offset
            ) % (2.0 * np.pi)
            raans.extend([float(omega)] * sats_in_plane)
            u0s.extend(u_plane.tolist())
            plane_ids.extend([plane_idx] * sats_in_plane)

        self.raan_rad = np.asarray(raans, dtype=np.float64)
        self.u0_rad = np.asarray(u0s, dtype=np.float64)
        self.plane_ids = np.asarray(plane_ids, dtype=np.int64)

    def propagate(self, times_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Propagate all `N` satellites over 1D `times_s` (seconds) to `(T, N, 3)` states."""
        t = np.asarray(times_s, dtype=np.float64)
        if t.ndim != 1:
            raise ValueError(f"times_s must be 1D, got shape {t.shape}")

        arg_lat = self.u0_rad[None, :] + self.mean_motion_rad_s * t[:, None]
        return _circular_eci_state(
            radius_km=self.radius_km,
            speed_km_s=self.speed_km_s,
            inclination_rad=self.inclination_rad,
            raan_rad=self.raan_rad[None, :],
            arg_lat_rad=arg_lat,
        )

    def orbit_rings(self, num_points: int = 240) -> np.ndarray:
        """Return closed orbital rings for each plane with shape `(P, num_points, 3)`."""
        u = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=True)[None, :]
        positions, _ = _circular_eci_state(
            radius_km=self.radius_km,
            speed_km_s=self.speed_km_s,
            inclination_rad=self.inclination_rad,
            raan_rad=self.plane_raans_rad[:, None],
            arg_lat_rad=u,
        )
        return positions


def propagate_constellation(
    config: SimulationConfig = DEFAULT_CONFIG,
    propagator: OrbitPropagator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate time grid and propagate constellation states.

    Returns `(times_s, positions, velocities)` with shapes `(T,)`, `(T, N, 3)`, `(T, N, 3)`.
    """
    times_s = np.arange(config.T, dtype=np.float64) * config.dt
    active_propagator = propagator if propagator is not None else WalkerCircularPropagator(config)
    positions, velocities = active_propagator.propagate(times_s)
    return times_s, positions, velocities
