"""
Throttleable engine and TVC (Thrust Vector Control) gimbal model.
Thrust magnitude and gimbal angle are the control inputs.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


def clamp_thrust(thrust: float, thrust_min: float, thrust_max: float) -> float:
    return np.clip(thrust, thrust_min, thrust_max)


def clamp_gimbal(gimbal_rad: float, max_rad: float) -> float:
    return np.clip(gimbal_rad, -max_rad, max_rad)


def thrust_vector_2d(
    thrust: float,
    gimbal_rad: float,
    body_angle: float,
) -> Tuple[float, float]:
    """
    Thrust vector in world frame (2D vertical plane).
    Body X forward (nose), body angle = pitch from vertical.
    Gimbal is positive = thrust vector tilts in +body Y (e.g. right).
    World: x horizontal, z up.
    Returns (Fx_world, Fz_world).
    """
    # Thrust direction in body frame: along body X, tilted by gimbal
    # body_x = (sin(theta), cos(theta)) in world (x,z)
    # gimbal tilts thrust: body_x_gimballed = (sin(theta + gimbal), cos(theta + gimbal))
    angle = body_angle + gimbal_rad
    Fx = thrust * np.sin(angle)
    Fz = thrust * np.cos(angle)
    return (Fx, Fz)


def thrust_torque_2d(
    thrust: float,
    gimbal_rad: float,
    moment_arm: float,
) -> float:
    """
    Pitch torque from TVC in 2D model [N*m].
    Positive gimbal -> positive torque (nose up in standard convention).
    """
    # Torque = thrust * moment_arm * sin(gimbal) ≈ thrust * moment_arm * gimbal for small angles
    return thrust * moment_arm * np.sin(gimbal_rad)
