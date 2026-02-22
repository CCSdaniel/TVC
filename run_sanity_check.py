"""
Sanity-check run: simple open-loop throttle + TVC to keep rocket roughly upright.
Generates data and opens 2D plots; optionally 3D trajectory.
"""

from __future__ import annotations

import numpy as np
import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rocket import Rocket, default_config, load_config_from_yaml
from simulation import run_simulation, pack_state
from viz_2d import plot_all_2d
from viz_3d import plot_trajectory_3d_static


def get_controls_sanity(t: float, y: np.ndarray) -> tuple[float, float]:
    """
    Simple open-loop / proportional feedback for sanity check.
    State: x, z, theta, vx, vz, omega.
    - Thrust: hover thrust (m*g) + small P on altitude error (we start at z=0, no target).
    - Gimbal: P on theta to keep upright (inverted pendulum: positive theta = lean right, apply negative gimbal to correct).
    """
    x, z, theta, vx, vz, omega = y[0], y[1], y[2], y[3], y[4], y[5]
    g = 9.80665
    # Nominal hover ~ 20 kg -> ~196 N
    thrust_nominal = 196.0
    # Slight upward bias for demo
    thrust = thrust_nominal + 20.0 * (2.0 - z)  # soft target z=2 m
    # Keep upright: theta -> 0, gimbal opposite to theta
    k_pitch = 0.5
    gimbal = -k_pitch * theta
    return (thrust, gimbal)


def main():
    config_path = os.path.join(os.path.dirname(__file__), "config", "rocket_default.yaml")
    if os.path.isfile(config_path):
        config = load_config_from_yaml(config_path)
    else:
        config = default_config()
    rocket = Rocket(config)

    # Initial state: slightly tilted to see TVC response
    theta0 = np.deg2rad(5.0)
    y0 = pack_state(0.0, 0.0, theta0, 0.0, 0.0, 0.0)

    dt = 0.002
    t_end = 8.0
    record_every = 5  # record every 5 steps -> 100 Hz from 500 Hz sim

    result = run_simulation(
        rocket,
        get_controls_sanity,
        t_end,
        y0=y0,
        dt=dt,
        record_every=record_every,
    )

    print(f"Rocket: {config.name}")
    print(f"Simulation: {len(result.t)} samples, t in [0, {result.t[-1]:.2f}] s")
    print(f"Final: x={result.x[-1]:.3f} m, z={result.z[-1]:.3f} m, theta={np.rad2deg(result.theta[-1]):.2f} deg")
    print(f"Final mass: {result.mass[-1]:.2f} kg")

    # 2D summary plots
    fig = plot_all_2d(result)
    fig.suptitle("Rocket TVC – Sanity check (open-loop / simple P)", fontsize=12)
    fig.savefig(os.path.join(os.path.dirname(__file__), "sanity_check_2d.png"), dpi=150)
    print("Saved sanity_check_2d.png")
    import matplotlib.pyplot as plt
    plt.show()

    # 3D trajectory (optional; comment out if no display)
    try:
        plotter = plot_trajectory_3d_static(result, rocket_length=config.length, rocket_radius=config.diameter / 2, every_n=20)
        plotter.show()
    except Exception as e:
        print("3D plot skipped:", e)


if __name__ == "__main__":
    main()
