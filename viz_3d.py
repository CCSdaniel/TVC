"""
3D visualization of rocket trajectory and attitude using PyVista.
Rocket is shown as a simple cylinder; trajectory and orientation animated or static.
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from simulation import SimulationResult


def trajectory_3d_curves(result: SimulationResult) -> tuple:
    """
    Build PyVista line for trajectory (x, 0, z) and optional velocity vectors.
    Returns (trajectory_line,) for use in a PyVista plotter.
    """
    try:
        import pyvista as pv
    except ImportError:
        raise ImportError("PyVista is required for 3D visualization. Install with: pip install pyvista")

    # World: x horizontal, z up; we keep y=0 for 2D plane
    pts = np.column_stack([result.x, np.zeros_like(result.x), result.z])
    line = pv.Line(pts[0], pts[-1])
    poly = pv.PolyData(pts)
    poly.lines = np.column_stack([np.full(len(pts) - 1, 2), np.arange(len(pts) - 1), np.arange(1, len(pts))])
    return poly


def rocket_cylinder(length: float = 1.0, radius: float = 0.075) -> "pv.PolyData":
    """Simple rocket body as cylinder (body X along length)."""
    import pyvista as pv
    cyl = pv.Cylinder(radius=radius, height=length, direction=(1, 0, 0), center=(length / 2, 0, 0))
    return cyl


def plot_trajectory_3d(
    result: SimulationResult,
    show_rocket_at: Optional[list] = None,
    rocket_length: float = 1.0,
    rocket_radius: float = 0.075,
    title: str = "Rocket trajectory",
) -> None:
    """
    Open a PyVista window with trajectory and optional rocket poses at given time indices.
    """
    import pyvista as pv

    plotter = pv.Plotter(notebook=False)
    plotter.add_title(title)

    # Trajectory line (x, 0, z)
    pts = np.column_stack([result.x, np.zeros_like(result.x), result.z])
    n = len(pts)
    if n >= 2:
        # PyVista line cells: (2, i, j) per segment
        cells = np.column_stack([np.full(n - 1, 2), np.arange(n - 1), np.arange(1, n)])
        poly = pv.PolyData(pts, cells=cells.ravel())
        plotter.add_mesh(poly, color="blue", line_width=2, label="Trajectory")

    # Rocket body at selected indices
    if show_rocket_at is None:
        show_rocket_at = [0, len(result.t) // 2, len(result.t) - 1] if len(result.t) > 0 else []
    for i in show_rocket_at:
        if i < 0 or i >= len(result.t):
            continue
        x, z = result.x[i], result.z[i]
        theta = result.theta[i]
        # Body X = (sin(theta), 0, cos(theta)) in world
        direction = (np.sin(theta), 0.0, np.cos(theta))
        cyl = pv.Cylinder(
            radius=rocket_radius,
            height=rocket_length,
            direction=direction,
            center=(x + 0.5 * rocket_length * np.sin(theta), 0, z + 0.5 * rocket_length * np.cos(theta)),
        )
        plotter.add_mesh(cyl, color="orange", opacity=0.9)

    plotter.add_axes()
    plotter.show_grid()
    plotter.show()


def plot_trajectory_3d_static(
    result: SimulationResult,
    rocket_length: float = 1.0,
    rocket_radius: float = 0.075,
    every_n: int = 10,
) -> "pv.Plotter":
    """
    Build and return a PyVista plotter with trajectory and rocket poses every_n steps.
    Call .show() on the returned plotter to display.
    """
    import pyvista as pv

    plotter = pv.Plotter(notebook=False)
    plotter.add_title("Rocket trajectory (2D plane in 3D)")

    pts = np.column_stack([result.x, np.zeros_like(result.x), result.z])
    n = len(pts)
    if n >= 2:
        # PyVista line cells: (2, i, j) per segment
        cells = np.column_stack([np.full(n - 1, 2), np.arange(n - 1), np.arange(1, n)])
        poly = pv.PolyData(pts, cells=cells.ravel())
        plotter.add_mesh(poly, color="blue", line_width=2)

    indices = list(range(0, len(result.t), max(1, every_n)))
    if len(result.t) > 0 and indices[-1] != len(result.t) - 1:
        indices.append(len(result.t) - 1)
    for i in indices:
        if i >= len(result.t):
            continue
        x, z = result.x[i], result.z[i]
        theta = result.theta[i]
        direction = (np.sin(theta), 0.0, np.cos(theta))
        cyl = pv.Cylinder(
            radius=rocket_radius,
            height=rocket_length,
            direction=direction,
            center=(x + 0.5 * rocket_length * np.sin(theta), 0, z + 0.5 * rocket_length * np.cos(theta)),
        )
        plotter.add_mesh(cyl, color="orange", opacity=0.85)

    plotter.add_axes()
    plotter.show_grid()
    return plotter
