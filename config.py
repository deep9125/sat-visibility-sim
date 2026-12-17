"""Centralized configuration parameters for the satellite visibility simulation."""

from dataclasses import dataclass
from typing import Literal

GimbalMode = Literal["along_track", "nadir", "cross_track"]

VALID_GIMBAL_MODES: tuple[GimbalMode, ...] = ("along_track", "nadir", "cross_track")

# Default constellation and orbital constants
N: int = 12
NUM_PLANES: int = 3
INCLINATION_DEG: float = 55.0
WALKER_F: int = 1
MU_EARTH: float = 398600.4418  # km^3 / s^2

# Earth and atmospheric occlusion parameters
R_E: float = 6371.0  # km
h_atm: float = 100.0  # km

# Orbit and link constraints
altitude: float = 800.0  # km
R_MAX: float = 6000.0  # km
theta_max: float = 45.0  # deg
gimbal_mode: GimbalMode = "along_track"

# Simulation timing and visualization defaults
dt: float = 10.0  # s
T: int = 360
focus_sat: int = 0


@dataclass(frozen=True)
class SimulationConfig:
    """Immutable configuration bundle for constellation propagation and visibility."""

    N: int = N
    num_planes: int = NUM_PLANES
    inclination_deg: float = INCLINATION_DEG
    walker_f: int = WALKER_F
    mu_earth: float = MU_EARTH
    R_E: float = R_E
    h_atm: float = h_atm
    altitude: float = altitude
    R_MAX: float = R_MAX
    theta_max: float = theta_max
    gimbal_mode: GimbalMode = gimbal_mode
    dt: float = dt
    T: int = T
    focus_sat: int = focus_sat

    def __post_init__(self) -> None:
        if self.N < 1:
            raise ValueError(f"N must be >= 1, got {self.N}")
        if self.num_planes < 1:
            raise ValueError(f"num_planes must be >= 1, got {self.num_planes}")
        if self.T < 1:
            raise ValueError(f"T must be >= 1, got {self.T}")
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if self.R_E <= 0.0:
            raise ValueError(f"R_E must be > 0, got {self.R_E}")
        if self.h_atm < 0.0:
            raise ValueError(f"h_atm must be >= 0, got {self.h_atm}")
        if self.altitude <= 0.0:
            raise ValueError(f"altitude must be > 0, got {self.altitude}")
        if self.R_MAX <= 0.0:
            raise ValueError(f"R_MAX must be > 0, got {self.R_MAX}")
        if not (0.0 <= self.theta_max <= 180.0):
            raise ValueError(f"theta_max must be in [0, 180] deg, got {self.theta_max}")
        if self.gimbal_mode not in VALID_GIMBAL_MODES:
            raise ValueError(
                f"gimbal_mode must be one of {VALID_GIMBAL_MODES}, got {self.gimbal_mode!r}"
            )
        if not (0 <= self.focus_sat < self.N):
            raise ValueError(f"focus_sat must be in [0, {self.N - 1}], got {self.focus_sat}")

    @property
    def orbital_radius(self) -> float:
        """Circular orbit radius from Earth center in km."""
        return self.R_E + self.altitude

    @property
    def occlusion_radius(self) -> float:
        """Effective Earth + atmosphere occlusion radius in km."""
        return self.R_E + self.h_atm


DEFAULT_CONFIG = SimulationConfig()
