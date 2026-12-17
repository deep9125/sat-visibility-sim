"""Vectorized inter-satellite visibility and Earth occlusion computations."""

from __future__ import annotations

import numpy as np

from config import DEFAULT_CONFIG, GimbalMode, SimulationConfig, VALID_GIMBAL_MODES

# Diagnostic status codes for visibility matrix entries (dtype=uint8)
STATUS_SELF: int = 0
STATUS_VISIBLE: int = 1
STATUS_EARTH_BLOCKED: int = 2
STATUS_OUT_OF_RANGE: int = 3
STATUS_OUT_OF_FOV: int = 4

STATUS_LABELS: dict[int, str] = {
    STATUS_SELF: "Self",
    STATUS_VISIBLE: "Visible",
    STATUS_EARTH_BLOCKED: "Blocked by Earth",
    STATUS_OUT_OF_RANGE: "Out of range",
    STATUS_OUT_OF_FOV: "Outside gimbal FOV",
}


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return unit vectors along the last axis; zero vectors remain zero."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, norms, out=np.zeros_like(vectors, dtype=np.float64), where=norms > 0.0)


def compute_boresights(
    positions: np.ndarray,
    velocities: np.ndarray,
    mode: GimbalMode = "along_track",
) -> np.ndarray:
    """Compute unit boresight vectors for `(N, 3)` or `(T, N, 3)` satellite states."""
    if mode not in VALID_GIMBAL_MODES:
        raise ValueError(f"Invalid gimbal_mode {mode!r}; expected one of {VALID_GIMBAL_MODES}")

    pos = np.asarray(positions, dtype=np.float64)
    vel = np.asarray(velocities, dtype=np.float64)
    if pos.shape != vel.shape or pos.shape[-1] != 3:
        raise ValueError(f"positions {pos.shape} and velocities {vel.shape} must match (..., 3)")

    if mode == "along_track":
        raw = vel
    elif mode == "nadir":
        raw = -pos
    else:  # "cross_track": orbit normal (p x v)
        raw = np.cross(pos, vel)

    return _normalize_vectors(raw)


def _compute_visibility_core(
    positions: np.ndarray,
    boresights: np.ndarray,
    r_e: float,
    h_atm: float,
    r_max: float,
    theta_max_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate pairwise directed visibility over `(B, N, 3)` batches.

    Avoids allocating a `(B, N, N, 3)` closest-point array by expanding
    `||p_i + u * v||^2 = ||p_i||^2 + u * (2 * (p_i · v) + u * ||v||^2)`.
    """
    batch_size, n_sats, _ = positions.shape
    b_hat = _normalize_vectors(boresights)

    # Pairwise displacement v[b, i, j] = p_j - p_i and squared distance ||v||^2
    v = positions[:, None, :, :] - positions[:, :, None, :]
    v_sq = np.sum(v * v, axis=-1)
    d = np.sqrt(v_sq)
    safe_v_sq = np.where(v_sq > 0.0, v_sq, 1.0)
    safe_d = np.where(d > 0.0, d, 1.0)

    # 1. Communication range check
    in_range = d <= r_max

    # 2. Finite-segment Earth + atmosphere occlusion check
    p_sq = np.sum(positions * positions, axis=-1)
    p_dot_v = np.sum(positions[:, :, None, :] * v, axis=-1)
    u = np.clip(-p_dot_v / safe_v_sq, 0.0, 1.0)
    closest_sq = p_sq[:, :, None] + u * (2.0 * p_dot_v + u * v_sq)
    clear_los = closest_sq > (r_e + h_atm) ** 2

    # 3. Conical gimbal FOV check: dot(b_i, v / d) >= cos(theta_max)
    cos_limit = float(np.cos(np.deg2rad(theta_max_deg)))
    b_dot_v = np.sum(b_hat[:, :, None, :] * v, axis=-1)
    in_fov = (d > 0.0) & ((b_dot_v / safe_d) >= cos_limit)

    diag_mask = np.eye(n_sats, dtype=bool)[None, :, :]
    visible = (~diag_mask) & clear_los & in_range & in_fov
    M = visible.astype(np.uint8)

    # Diagnostic priority when hidden: Earth occlusion > out of range > outside FOV
    status = np.full((batch_size, n_sats, n_sats), STATUS_OUT_OF_FOV, dtype=np.uint8)
    status[~in_range] = STATUS_OUT_OF_RANGE
    status[~clear_los] = STATUS_EARTH_BLOCKED
    status[visible] = STATUS_VISIBLE
    status[:, np.arange(n_sats), np.arange(n_sats)] = STATUS_SELF

    return M, status


def compute_visibility(
    positions: np.ndarray,
    boresights: np.ndarray,
    r_e: float = DEFAULT_CONFIG.R_E,
    h_atm: float = DEFAULT_CONFIG.h_atm,
    r_max: float = DEFAULT_CONFIG.R_MAX,
    theta_max_deg: float = DEFAULT_CONFIG.theta_max,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-step `(N, N)` binary visibility matrix `M` and `status` (`uint8`)."""
    pos = np.asarray(positions, dtype=np.float64)
    bor = np.asarray(boresights, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or bor.shape != pos.shape:
        raise ValueError(
            f"Expected positions and boresights of shape (N, 3), got {pos.shape}, {bor.shape}"
        )

    M_batch, status_batch = _compute_visibility_core(
        pos[None, :, :],
        bor[None, :, :],
        r_e=r_e,
        h_atm=h_atm,
        r_max=r_max,
        theta_max_deg=theta_max_deg,
    )
    return M_batch[0], status_batch[0]


def compute_visibility_from_state(
    positions: np.ndarray,
    velocities: np.ndarray,
    config: SimulationConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-step `(N, N)` visibility from positions and velocities using `config`."""
    boresights = compute_boresights(positions, velocities, mode=config.gimbal_mode)
    return compute_visibility(
        positions=positions,
        boresights=boresights,
        r_e=config.R_E,
        h_atm=config.h_atm,
        r_max=config.R_MAX,
        theta_max_deg=config.theta_max,
    )


def compute_visibility_batch(
    positions: np.ndarray,
    velocities: np.ndarray | None = None,
    boresights: np.ndarray | None = None,
    config: SimulationConfig = DEFAULT_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(T, N, N)` binary visibility and diagnostic status matrices (`uint8`).

    Provide either `boresights` directly or `velocities` (from which boresights are
    derived using `config.gimbal_mode`).
    """
    pos = np.asarray(positions, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[2] != 3:
        raise ValueError(f"Expected positions of shape (T, N, 3), got {pos.shape}")

    if boresights is None:
        if velocities is None:
            raise ValueError("Either velocities or boresights must be provided.")
        bor = compute_boresights(pos, velocities, mode=config.gimbal_mode)
    else:
        bor = np.asarray(boresights, dtype=np.float64)
        if bor.shape != pos.shape:
            raise ValueError(f"boresights shape {bor.shape} must match positions {pos.shape}")

    return _compute_visibility_core(
        pos,
        bor,
        r_e=config.R_E,
        h_atm=config.h_atm,
        r_max=config.R_MAX,
        theta_max_deg=config.theta_max,
    )
