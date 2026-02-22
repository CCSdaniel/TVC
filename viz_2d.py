"""
2D plots for trajectory, attitude, thrust, gimbal, and mass/inertia.
Use for quick sanity checks and data inspection.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from simulation import SimulationResult


def plot_trajectory(result: SimulationResult, ax: Axes | None = None) -> Axes:
    """Plot x (horizontal) vs z (altitude)."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.plot(result.x, result.z, "b-", linewidth=1.5, label="Trajectory")
    ax.set_xlabel("Horizontal x [m]")
    ax.set_ylabel("Altitude z [m]")
    ax.set_title("Trajectory (x–z)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    return ax


def plot_attitude(result: SimulationResult, ax: Axes | None = None) -> Axes:
    """Plot theta (pitch) and omega vs time."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 3))
    ax.plot(result.t, np.rad2deg(result.theta), label=r"$\theta$ [deg]")
    ax2 = ax.twinx()
    ax2.plot(result.t, np.rad2deg(result.omega), color="C1", alpha=0.8, label=r"$\omega$ [deg/s]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Pitch [deg]")
    ax2.set_ylabel("Angular rate [deg/s]")
    ax.set_title("Attitude")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    return ax


def plot_controls(result: SimulationResult, ax: Axes | None = None) -> Axes:
    """Plot thrust and gimbal vs time."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 3))
    ax.plot(result.t, result.thrust, label="Thrust [N]")
    ax2 = ax.twinx()
    ax2.plot(result.t, np.rad2deg(result.gimbal), color="C1", alpha=0.8, label="Gimbal [deg]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Thrust [N]")
    ax2.set_ylabel("Gimbal [deg]")
    ax.set_title("Controls")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax2.legend(loc="upper right")
    return ax


def plot_mass_inertia(result: SimulationResult, ax: Axes | None = None) -> Axes:
    """Plot mass and Iyy vs time."""
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 3))
    ax.plot(result.t, result.mass, label="Mass [kg]")
    ax2 = ax.twinx()
    ax2.plot(result.t, result.Iyy, color="C1", alpha=0.8, label="Iyy [kg·m²]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Mass [kg]")
    ax2.set_ylabel("Iyy [kg·m²]")
    ax.set_title("Mass & pitch inertia")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax2.legend(loc="upper left")
    return ax


def plot_all_2d(result: SimulationResult) -> Figure:
    """Single figure with trajectory, attitude, controls, mass/inertia."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    plot_trajectory(result, axes[0, 0])
    plot_attitude(result, axes[0, 1])
    plot_controls(result, axes[1, 0])
    plot_mass_inertia(result, axes[1, 1])
    plt.tight_layout()
    return fig
