"""
Simplified 2D vertical-plane dynamics (inverted pendulum with TVC).
State: x (horizontal), z (altitude), theta (pitch from vertical), vx, vz, omega.
Mass, CG and Iyy are taken from Rocket at current propellant state.
"""

from __future__ import annotations

import numpy as np
from typing import Callable, Tuple

from rocket import Rocket
from engine import thrust_vector_2d, thrust_torque_2d, clamp_thrust, clamp_gimbal


# State vector indices (2D)
IX_X, IX_Z, IX_THETA, IX_VX, IX_VZ, IX_OMEGA = 0, 1, 2, 3, 4, 5
STATE_DIM = 6


def state_from_vec(y: np.ndarray) -> dict:
    return {
        "x": y[IX_X],
        "z": y[IX_Z],
        "theta": y[IX_THETA],
        "vx": y[IX_VX],
        "vz": y[IX_VZ],
        "omega": y[IX_OMEGA],
    }


def pack_state(x: float, z: float, theta: float, vx: float, vz: float, omega: float) -> np.ndarray:
    return np.array([x, z, theta, vx, vz, omega], dtype=float)


def dynamics_2d(
    t: float,
    y: np.ndarray,
    rocket: Rocket,
    get_controls: Callable[[float, np.ndarray], Tuple[float, float]],
) -> np.ndarray:
    """
    RHS of ODE: dy/dt = f(t, y).
    get_controls(t, y) -> (thrust, gimbal_rad).
    """
    c = rocket.config
    thrust_cmd, gimbal_cmd = get_controls(t, y)
    thrust = clamp_thrust(thrust_cmd, c.thrust_min, c.thrust_max)
    gimbal = clamp_gimbal(gimbal_cmd, c.tvc_max_gimbal_rad)

    x, z, theta, vx, vz, omega = y[0], y[1], y[2], y[3], y[4], y[5]
    m = rocket.mass
    Iyy = rocket.Iyy()

    Fx, Fz = thrust_vector_2d(thrust, gimbal, theta)
    tau = thrust_torque_2d(thrust, gimbal, c.tvc_moment_arm)

    # In 2D: gravity along -z
    ax = Fx / m
    az = (Fz / m) - c.gravity
    alpha = tau / Iyy

    return np.array([vx, vz, omega, ax, az, alpha])


def consume_propellant(
    rocket: Rocket,
    thrust: float,
    dt: float,
) -> None:
    thrust = clamp_thrust(thrust, rocket.config.thrust_min, rocket.config.thrust_max)
    rocket.consume(thrust, dt)
