"""Interactive 3D constellation visibility and matrix heatmap visualizer."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.widgets import Button, Slider
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from config import DEFAULT_CONFIG, SimulationConfig
from visibility import (
    STATUS_EARTH_BLOCKED,
    STATUS_OUT_OF_FOV,
    STATUS_OUT_OF_RANGE,
    STATUS_VISIBLE,
)

# Uniform line styling keyed by visibility diagnostic status
_LINK_STYLES: dict[int, dict[str, object]] = {
    STATUS_VISIBLE: {"color": "#16a34a", "ls": "-", "lw": 2.0, "alpha": 0.95},
    STATUS_EARTH_BLOCKED: {"color": "#dc2626", "ls": "--", "lw": 1.5, "alpha": 0.85},
    STATUS_OUT_OF_RANGE: {"color": "#6b7280", "ls": ":", "lw": 1.25, "alpha": 0.75},
    STATUS_OUT_OF_FOV: {"color": "#6b7280", "ls": ":", "lw": 1.25, "alpha": 0.75},
}


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit `b_hat` and two orthogonal unit vectors `(u, w)` spanning its normal plane."""
    norm = np.linalg.norm(axis)
    b_hat = axis / norm if norm > 0.0 else np.array([1.0, 0.0, 0.0])
    ref = np.array([1.0, 0.0, 0.0]) if abs(b_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(b_hat, ref)
    u /= np.linalg.norm(u)
    w = np.cross(b_hat, u)
    return b_hat, u, w


def _build_cone_geometry(
    apex: np.ndarray,
    boresight: np.ndarray,
    half_angle_deg: float,
    length_km: float,
    num_segments: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(triangle_faces, rim_points, axis_tip)` for fast in-place 3D cone updates."""
    b_hat, u, w = _orthonormal_basis(boresight)
    theta = np.deg2rad(half_angle_deg)

    phi = np.linspace(0.0, 2.0 * np.pi, num_segments + 1, endpoint=True)
    ring_offsets = (
        np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * w
    ) * (length_km * np.sin(theta))
    rim = apex + (length_km * np.cos(theta)) * b_hat + ring_offsets

    # Build triangular faces [apex, rim[k], rim[k+1]] so Poly3DCollection.set_verts updates in place
    apex_rep = np.broadcast_to(apex, (num_segments, 3))
    faces = np.stack((apex_rep, rim[:-1], rim[1:]), axis=1)
    axis_tip = apex + b_hat * length_km
    return faces, rim, axis_tip


def _draw_earth(ax3d: plt.Axes, radius_km: float) -> None:
    """Draw a translucent Earth sphere and latitude/longitude wireframe."""
    u = np.linspace(0.0, 2.0 * np.pi, 36)
    v = np.linspace(0.0, np.pi, 20)
    x = radius_km * np.outer(np.cos(u), np.sin(v))
    y = radius_km * np.outer(np.sin(u), np.sin(v))
    z = radius_km * np.outer(np.ones_like(u), np.cos(v))

    ax3d.plot_surface(x, y, z, color="#2563eb", alpha=0.28, linewidth=0.0, shade=True, zorder=1)
    ax3d.plot_wireframe(
        x, y, z, color="#1d4ed8", alpha=0.18, linewidth=0.45, rstride=3, cstride=3
    )


class ConstellationVisualizer:
    """Interactive two-panel Matplotlib viewer for 3D visibility and M(t) heatmaps."""

    def __init__(
        self,
        positions: np.ndarray,
        boresights: np.ndarray,
        matrices: np.ndarray,
        statuses: np.ndarray,
        orbit_rings: np.ndarray | None = None,
        config: SimulationConfig = DEFAULT_CONFIG,
    ) -> None:
        self.positions = positions
        self.boresights = boresights
        self.matrices = matrices
        self.statuses = statuses
        self.config = config

        self.num_steps, self.num_sats, _ = positions.shape
        self.cone_length = min(config.R_MAX * 0.45, 2800.0)
        self.t = 0
        self.focus = int(np.clip(config.focus_sat, 0, self.num_sats - 1))
        self.playing = False
        self._syncing_widget = False

        self.fig = plt.figure(figsize=(14.5, 7.6), facecolor="#ffffff")
        self.fig.canvas.manager.set_window_title("Satellite Constellation Visibility Simulator")
        self.fig.subplots_adjust(left=0.03, right=0.97, top=0.89, bottom=0.19, wspace=0.18)
        self.title_text = self.fig.suptitle("", fontsize=12.5, fontweight="bold", y=0.96)

        self.ax3d = self.fig.add_subplot(1, 2, 1, projection="3d")
        self.ax_mat = self.fig.add_subplot(1, 2, 2)

        self._setup_3d_panel(orbit_rings)
        self._setup_matrix_panel()
        self._setup_widgets()

        self.timer = self.fig.canvas.new_timer(interval=80)
        self.timer.add_callback(self._on_timer_tick)
        self.timer.start()

        self._update_scene()

    def _setup_3d_panel(self, orbit_rings: np.ndarray | None) -> None:
        _draw_earth(self.ax3d, self.config.R_E)
        if orbit_rings is not None:
            for ring in orbit_rings:
                self.ax3d.plot(
                    ring[:, 0], ring[:, 1], ring[:, 2], color="#64748b", lw=0.9, alpha=0.45
                )

        limit = self.config.orbital_radius * 1.15
        self.ax3d.set_xlim(-limit, limit)
        self.ax3d.set_ylim(-limit, limit)
        self.ax3d.set_zlim(-limit, limit)
        self.ax3d.set_box_aspect([1.0, 1.0, 1.0])
        self.ax3d.set_xlabel("X (km)", labelpad=6)
        self.ax3d.set_ylabel("Y (km)", labelpad=6)
        self.ax3d.set_zlabel("Z (km)", labelpad=6)

        legend_handles = [
            Line2D([0], [0], color="#16a34a", lw=2.0, ls="-", label="Visible"),
            Line2D([0], [0], color="#dc2626", lw=1.6, ls="--", label="Blocked by Earth"),
            Line2D([0], [0], color="#6b7280", lw=1.3, ls=":", label="Outside gimbal / range"),
            Patch(facecolor="#f97316", alpha=0.30, edgecolor="#ea580c", label="Focus gimbal FOV"),
        ]
        self.ax3d.legend(handles=legend_handles, loc="upper left", fontsize=8.5, framealpha=0.9)

        pos0 = self.positions[0]
        self.sat_scatter = self.ax3d.scatter(
            pos0[:, 0], pos0[:, 1], pos0[:, 2], c="#1d4ed8", s=44, depthshade=False, zorder=5
        )
        self.focus_marker = self.ax3d.scatter(
            [pos0[self.focus, 0]],
            [pos0[self.focus, 1]],
            [pos0[self.focus, 2]],
            c="#f97316",
            edgecolors="#111827",
            linewidths=1.2,
            s=115,
            depthshade=False,
            zorder=6,
        )
        self.sat_labels = [
            self.ax3d.text(pos0[i, 0], pos0[i, 1], pos0[i, 2], f" {i}", fontsize=8)
            for i in range(self.num_sats)
        ]
        self.link_lines = [
            self.ax3d.plot([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], lw=1.4)[0]
            for _ in range(self.num_sats)
        ]

        faces, rim, axis_tip = _build_cone_geometry(
            pos0[self.focus],
            self.boresights[0, self.focus],
            self.config.theta_max,
            self.cone_length,
        )
        self.cone_poly = Poly3DCollection(faces, facecolors="#f97316", edgecolors="none", alpha=0.22)
        self.ax3d.add_collection3d(self.cone_poly)
        (self.cone_rim,) = self.ax3d.plot(
            rim[:, 0], rim[:, 1], rim[:, 2], color="#ea580c", lw=1.1, alpha=0.75
        )
        (self.cone_axis,) = self.ax3d.plot(
            [pos0[self.focus, 0], axis_tip[0]],
            [pos0[self.focus, 1], axis_tip[1]],
            [pos0[self.focus, 2], axis_tip[2]],
            color="#ea580c",
            lw=1.4,
            ls="-.",
            alpha=0.85,
        )

    def _setup_matrix_panel(self) -> None:
        cmap = ListedColormap(["#f1f5f9", "#16a34a"])
        self.heatmap = self.ax_mat.imshow(
            self.matrices[0], cmap=cmap, vmin=0, vmax=1, interpolation="nearest", aspect="equal"
        )
        ticks = np.arange(self.num_sats)
        labels = [str(i) for i in range(self.num_sats)]
        self.ax_mat.set_xticks(ticks, labels=labels, fontsize=9)
        self.ax_mat.set_yticks(ticks, labels=labels, fontsize=9)
        self.ax_mat.set_xticks(np.arange(-0.5, self.num_sats, 1), minor=True)
        self.ax_mat.set_yticks(np.arange(-0.5, self.num_sats, 1), minor=True)
        self.ax_mat.grid(which="minor", color="#cbd5e1", linestyle="-", linewidth=1.0)
        self.ax_mat.tick_params(which="minor", bottom=False, left=False)
        self.ax_mat.set_xlabel("Target Satellite j", fontsize=10)
        self.ax_mat.set_ylabel("Source Satellite i", fontsize=10)

        self.focus_rect = Rectangle(
            (-0.5, self.focus - 0.5),
            self.num_sats,
            1.0,
            fill=False,
            edgecolor="#f97316",
            linewidth=2.5,
            zorder=5,
        )
        self.ax_mat.add_patch(self.focus_rect)

        mat_legend = [
            Patch(facecolor="#f1f5f9", edgecolor="#cbd5e1", label="0 = Not visible"),
            Patch(facecolor="#16a34a", edgecolor="#15803d", label="1 = Visible"),
            Patch(facecolor="none", edgecolor="#f97316", linewidth=2.0, label="Focus sat row"),
        ]
        self.ax_mat.legend(
            handles=mat_legend,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=3,
            fontsize=8.5,
            frameon=False,
        )

    def _setup_widgets(self) -> None:
        ax_play = self.fig.add_axes([0.05, 0.06, 0.10, 0.045])
        ax_time = self.fig.add_axes([0.22, 0.072, 0.40, 0.025])
        ax_focus = self.fig.add_axes([0.72, 0.072, 0.22, 0.025])

        self.btn_play = Button(ax_play, "Play", color="#e2e8f0", hovercolor="#cbd5e1")
        self.slider_time = Slider(
            ax=ax_time,
            label="Time Step",
            valmin=0,
            valmax=max(1, self.num_steps - 1),
            valinit=0,
            valstep=1,
            color="#2563eb",
        )
        self.slider_focus = Slider(
            ax=ax_focus,
            label="Focus Sat",
            valmin=0,
            valmax=max(1, self.num_sats - 1),
            valinit=self.focus,
            valstep=1,
            color="#f97316",
        )
        if self.num_steps == 1:
            self.slider_time.set_active(False)
        if self.num_sats == 1:
            self.slider_focus.set_active(False)

        self.slider_time.on_changed(self._on_time_changed)
        self.slider_focus.on_changed(self._on_focus_changed)
        self.btn_play.on_clicked(self._on_play_clicked)

    def _update_scene(self) -> None:
        pos = self.positions[self.t]
        bor = self.boresights[self.t]
        M = self.matrices[self.t]
        st = self.statuses[self.t]
        p_focus = pos[self.focus]

        # Update satellite markers and labels
        self.sat_scatter._offsets3d = (pos[:, 0], pos[:, 1], pos[:, 2])
        self.focus_marker._offsets3d = ([p_focus[0]], [p_focus[1]], [p_focus[2]])
        for idx, txt in enumerate(self.sat_labels):
            txt.set_position_3d((pos[idx, 0], pos[idx, 1], pos[idx, 2]))
            txt.set_fontweight("bold" if idx == self.focus else "normal")
            txt.set_color("#c2410c" if idx == self.focus else "#0f172a")

        # Update focus gimbal cone in place (preserves camera angle & avoids artist churn)
        faces, rim, axis_tip = _build_cone_geometry(
            p_focus, bor[self.focus], self.config.theta_max, self.cone_length
        )
        self.cone_poly.set_verts(faces)
        self.cone_rim.set_data_3d(rim[:, 0], rim[:, 1], rim[:, 2])
        self.cone_axis.set_data_3d(
            [p_focus[0], axis_tip[0]], [p_focus[1], axis_tip[1]], [p_focus[2], axis_tip[2]]
        )

        # Update color-coded links from focus satellite
        for j, line in enumerate(self.link_lines):
            if j == self.focus:
                line.set_visible(False)
                continue
            line.set_visible(True)
            line.set_data_3d(
                [p_focus[0], pos[j, 0]], [p_focus[1], pos[j, 1]], [p_focus[2], pos[j, 2]]
            )
            style = _LINK_STYLES[int(st[self.focus, j])]
            line.set_color(style["color"])
            line.set_linestyle(style["ls"])
            line.set_linewidth(style["lw"])
            line.set_alpha(style["alpha"])

        # Update visibility heatmap and highlighted focus row
        self.heatmap.set_data(M)
        self.focus_rect.set_y(self.focus - 0.5)
        for idx, tick_label in enumerate(self.ax_mat.get_yticklabels()):
            tick_label.set_fontweight("bold" if idx == self.focus else "normal")
            tick_label.set_color("#ea580c" if idx == self.focus else "#111827")

        vis_from_focus = int(M[self.focus].sum())
        total_links = int(M.sum())
        self.ax3d.set_title(
            f"3D Constellation & Focus Sat {self.focus} "
            f"({self.config.gimbal_mode}, FOV ±{self.config.theta_max:.0f}°)",
            fontsize=10.5,
            pad=8,
        )
        self.ax_mat.set_title(
            f"Visibility Matrix M(t={self.t}) | Focus links: {vis_from_focus}/{self.num_sats - 1}",
            fontsize=10.5,
            pad=10,
        )
        self.title_text.set_text(
            f"Step {self.t}/{self.num_steps - 1} (t = {self.t * self.config.dt:.1f} s) | "
            f"Total Directed Links: {total_links}/{self.num_sats * (self.num_sats - 1)}"
        )
        self.fig.canvas.draw_idle()

    def _on_time_changed(self, val: float) -> None:
        if not self._syncing_widget:
            self.t = int(np.clip(round(val), 0, self.num_steps - 1))
            self._update_scene()

    def _on_focus_changed(self, val: float) -> None:
        if not self._syncing_widget:
            self.focus = int(np.clip(round(val), 0, self.num_sats - 1))
            self._update_scene()

    def _on_play_clicked(self, _event: object) -> None:
        self.playing = not self.playing
        self.btn_play.label.set_text("Pause" if self.playing else "Play")
        self.fig.canvas.draw_idle()

    def _on_timer_tick(self) -> None:
        if not self.playing or self.num_steps <= 1:
            return
        self.t = (self.t + 1) % self.num_steps
        self._syncing_widget = True
        self.slider_time.set_val(self.t)
        self._syncing_widget = False
        self._update_scene()

    def show(self) -> None:
        """Display the interactive figure."""
        plt.show()


def launch_visualizer(
    positions: np.ndarray,
    boresights: np.ndarray,
    matrices: np.ndarray,
    statuses: np.ndarray,
    orbit_rings: np.ndarray | None = None,
    config: SimulationConfig = DEFAULT_CONFIG,
) -> None:
    """Launch the interactive 3D constellation and `N x N` visibility matrix viewer."""
    viewer = ConstellationVisualizer(
        positions=positions,
        boresights=boresights,
        matrices=matrices,
        statuses=statuses,
        orbit_rings=orbit_rings,
        config=config,
    )
    viewer.show()
