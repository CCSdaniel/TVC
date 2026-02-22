"""
Rocket vehicle model: mass, center of gravity, and moments of inertia
as functions of thrust (propellant consumption).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class RocketConfig:
    """Rocket physical and mass parameters."""
    name: str
    length: float
    diameter: float
    mass_dry: float
    mass_propellant_initial: float
    Isp: float
    g0: float
    thrust_min: float
    thrust_max: float
    tvc_max_gimbal_angle_deg: float
    tvc_moment_arm: float
    cg_dry_fraction: float
    cg_prop_fraction: float
    Ixx_initial: float
    Iyy_initial: float
    Izz_initial: float
    Ixx_dry: float
    Iyy_dry: float
    Izz_dry: float
    gravity: float

    @property
    def mass_initial(self) -> float:
        return self.mass_dry + self.mass_propellant_initial

    @property
    def tvc_max_gimbal_rad(self) -> float:
        return np.deg2rad(self.tvc_max_gimbal_angle_deg)


class Rocket:
    """
    Rocket state and properties that depend on propellant mass.
    Propellant mass decreases with integrated mass flow (thrust / (Isp * g0)).
    """

    def __init__(self, config: RocketConfig):
        self.config = config
        self._m_prop = config.mass_propellant_initial

    def reset(self) -> None:
        """Reset propellant to full."""
        self._m_prop = self.config.mass_propellant_initial

    def consume(self, thrust: float, dt: float) -> None:
        """
        Consume propellant for given thrust and time step.
        m_dot = thrust / (Isp * g0).
        """
        if thrust <= 0:
            return
        c = self.config
        m_dot = thrust / (c.Isp * c.g0)
        self._m_prop = max(0.0, self._m_prop - m_dot * dt)

    @property
    def mass_propellant(self) -> float:
        return self._m_prop

    @property
    def mass(self) -> float:
        return self.config.mass_dry + self._m_prop

    @property
    def mass_fraction(self) -> float:
        """Propellant mass fraction (0 = empty, 1 = full)."""
        m0 = self.config.mass_propellant_initial
        return self._m_prop / m0 if m0 > 0 else 0.0

    def cg_from_nose(self) -> float:
        """Center of gravity distance from nose [m]."""
        c = self.config
        f = self.mass_fraction
        return c.length * (c.cg_dry_fraction * (1 - f) + c.cg_prop_fraction * f)

    def inertia(self) -> tuple[float, float, float]:
        """Moments of inertia (Ixx, Iyy, Izz) [kg*m^2]."""
        c = self.config
        f = self.mass_fraction
        Ixx = c.Ixx_dry + (c.Ixx_initial - c.Ixx_dry) * f
        Iyy = c.Iyy_dry + (c.Iyy_initial - c.Iyy_dry) * f
        Izz = c.Izz_dry + (c.Izz_initial - c.Izz_dry) * f
        return (Ixx, Iyy, Izz)

    def Iyy(self) -> float:
        """Pitch inertia (for 2D vertical-plane model)."""
        return self.inertia()[1]


def load_config_from_yaml(path: str) -> RocketConfig:
    """Load RocketConfig from a YAML file."""
    import yaml
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return RocketConfig(
        name=data["name"],
        length=float(data["length"]),
        diameter=float(data["diameter"]),
        mass_dry=float(data["mass_dry"]),
        mass_propellant_initial=float(data["mass_propellant_initial"]),
        Isp=float(data["Isp"]),
        g0=float(data["g0"]),
        thrust_min=float(data["thrust_min"]),
        thrust_max=float(data["thrust_max"]),
        tvc_max_gimbal_angle_deg=float(data["tvc_max_gimbal_angle_deg"]),
        tvc_moment_arm=float(data["tvc_moment_arm"]),
        cg_dry_fraction=float(data["cg_dry_fraction"]),
        cg_prop_fraction=float(data["cg_prop_fraction"]),
        Ixx_initial=float(data["Ixx_initial"]),
        Iyy_initial=float(data["Iyy_initial"]),
        Izz_initial=float(data["Izz_initial"]),
        Ixx_dry=float(data["Ixx_dry"]),
        Iyy_dry=float(data["Iyy_dry"]),
        Izz_dry=float(data["Izz_dry"]),
        gravity=float(data["gravity"]),
    )


def default_config() -> RocketConfig:
    """In-code default config (no YAML)."""
    return RocketConfig(
        name="LE-1 Demonstrator",
        length=1.0,
        diameter=0.15,
        mass_dry=15.0,
        mass_propellant_initial=5.0,
        Isp=200.0,
        g0=9.80665,
        thrust_min=50.0,
        thrust_max=250.0,
        tvc_max_gimbal_angle_deg=8.0,
        tvc_moment_arm=0.4,
        cg_dry_fraction=0.55,
        cg_prop_fraction=0.65,
        Ixx_initial=0.5,
        Iyy_initial=2.0,
        Izz_initial=2.0,
        Ixx_dry=0.35,
        Iyy_dry=1.4,
        Izz_dry=1.4,
        gravity=9.80665,
    )
