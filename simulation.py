"""
Simulation runner: integrate 2D dynamics with variable mass/inertia,
record time series for visualization and AI data generation.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from rocket import Rocket
from dynamics import (
    STATE_DIM,
    dynamics_2d,
    pack_state,
    state_from_vec,
    consume_propellant,
)


@dataclass
class SimulationResult:
    """Recorded time series from a run."""
    t: np.ndarray
    x: np.ndarray
    z: np.ndarray
    theta: np.ndarray
    vx: np.ndarray
    vz: np.ndarray
    omega: np.ndarray
    thrust: np.ndarray
    gimbal: np.ndarray
    mass: np.ndarray
    Iyy: np.ndarray

    def state_at(self, i: int) -> np.ndarray:
        return np.array([
            self.x[i], self.z[i], self.theta[i],
            self.vx[i], self.vz[i], self.omega[i],
        ])


def rk4_step(
    t: float,
    y: np.ndarray,
    dt: float,
    rocket: Rocket,
    get_controls: Callable[[float, np.ndarray], Tuple[float, float]],
) -> np.ndarray:
    """Single RK4 step. Caller must update rocket.consume after step."""
    def f(tt: float, yy: np.ndarray) -> np.ndarray:
        return dynamics_2d(tt, yy, rocket, get_controls)

    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def run_simulation(
    rocket: Rocket,
    get_controls: Callable[[float, np.ndarray], Tuple[float, float]],
    t_end: float,
    y0: Optional[np.ndarray] = None,
    dt: float = 0.001,
    record_every: int = 1,
) -> SimulationResult:
    """
    Run fixed-step RK4 integration. Propellant is updated each step.
    Records state, thrust, gimbal, mass, Iyy at every record_every step.
    """
    rocket.reset()
    if y0 is None:
        y0 = pack_state(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    y = np.asarray(y0, dtype=float)
    t = 0.0

    # Pre-allocate lists (we don't know exact size due to possible early stop)
    rec_t: List[float] = []
    rec_x: List[float] = []
    rec_z: List[float] = []
    rec_theta: List[float] = []
    rec_vx: List[float] = []
    rec_vz: List[float] = []
    rec_omega: List[float] = []
    rec_thrust: List[float] = []
    rec_gimbal: List[float] = []
    rec_mass: List[float] = []
    rec_Iyy: List[float] = []

    step = 0
    while t < t_end and rocket.mass_propellant > 0:
        thrust_cmd, gimbal_cmd = get_controls(t, y)
        thrust = np.clip(thrust_cmd, rocket.config.thrust_min, rocket.config.thrust_max)

        if step % record_every == 0:
            rec_t.append(t)
            rec_x.append(y[0])
            rec_z.append(y[1])
            rec_theta.append(y[2])
            rec_vx.append(y[3])
            rec_vz.append(y[4])
            rec_omega.append(y[5])
            rec_thrust.append(thrust)
            rec_gimbal.append(gimbal_cmd)
            rec_mass.append(rocket.mass)
            rec_Iyy.append(rocket.Iyy())

        y = rk4_step(t, y, dt, rocket, get_controls)
        consume_propellant(rocket, thrust, dt)
        t += dt
        step += 1

    return SimulationResult(
        t=np.array(rec_t),
        x=np.array(rec_x),
        z=np.array(rec_z),
        theta=np.array(rec_theta),
        vx=np.array(rec_vx),
        vz=np.array(rec_vz),
        omega=np.array(rec_omega),
        thrust=np.array(rec_thrust),
        gimbal=np.array(rec_gimbal),
        mass=np.array(rec_mass),
        Iyy=np.array(rec_Iyy),
    )
