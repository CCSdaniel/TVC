# Rocket TVC Simulation Environment

Simplified Python simulation for a **vertical-launch rocket demonstrator** with a **throttleable engine** and **Thrust Vector Control (TVC)**, treated as an inverted pendulum. The environment is intended for hover dynamics and for generating data for AI-based control loop design.

## Features

- **Rocket model**: Mass, center of gravity, and moments of inertia vary with propellant consumption (function of thrust and time).
- **2D vertical-plane dynamics**: Inverted pendulum with throttle and TVC gimbal; rigid-body EOM with variable mass and \(I_{yy}\).
- **Physics**: Fixed-step RK4 integration with propellant burn each step; configurable via YAML or code.
- **Visualization**:  
  - **2D** (matplotlib): trajectory \(x\)–\(z\), attitude \(\theta\)/\(\omega\), thrust/gimbal, mass/inertia.  
  - **3D** (PyVista): trajectory and rocket poses in 3D for inspection.

## Repository

Code can be pushed to: **https://github.com/CCSdaniel/TVC.git**

```bash
cd "g:\My Drive\LE-1\Control"
git init
git add .
git commit -m "Rocket TVC simulation: dynamics, viz, sanity check"
git branch -M main
git remote add origin https://github.com/CCSdaniel/TVC.git
git push -u origin main
```

## Setup

```bash
cd "g:\My Drive\LE-1\Control"
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Project layout

| File / folder | Purpose |
|---------------|--------|
| `config/rocket_default.yaml` | Rocket parameters (mass, inertias, TVC limits, etc.) |
| `rocket.py` | Rocket state: mass, CG, \(I_{xx}, I_{yy}, I_{zz}\) as function of propellant |
| `engine.py` | Throttle and TVC: thrust vector and torque in 2D |
| `dynamics.py` | 2D EOM and state vector |
| `simulation.py` | RK4 loop, propellant update, recording of time series |
| `viz_2d.py` | Matplotlib 2D plots |
| `viz_3d.py` | PyVista 3D trajectory and rocket body |
| `run_sanity_check.py` | Example run with simple P control; saves 2D figure and optionally opens 3D |

## Sanity check

Run a short open-loop / simple proportional hover demo:

```bash
python run_sanity_check.py
```

This will:

1. Load rocket config from `config/rocket_default.yaml` (or use in-code defaults).
2. Start with a small initial tilt (e.g. 5°).
3. Use a simple law: nominal hover thrust + altitude correction; gimbal proportional to pitch to keep the rocket upright.
4. Produce 2D plots (trajectory, attitude, controls, mass/inertia) and save `sanity_check_2d.png`.
5. Optionally open a PyVista 3D window with the trajectory and rocket poses.

## Control interface

The simulation expects a **control callback**:

```python
def get_controls(t: float, y: np.ndarray) -> tuple[float, float]:
    # y = [x, z, theta, vx, vz, omega]
    thrust = ...   # N
    gimbal_rad = ...  # rad (positive = thrust vector tilts in +body Y)
    return (thrust, gimbal_rad)
```

Use this to plug in your own controller or to generate data for an AI-based controller (e.g. record `(t, y, thrust, gimbal)` from `SimulationResult`).

## LTI control-loop analysis (step, Bode, Nyquist)

For transfer-function based control analysis, use:

```bash
python control_loop_analysis.py
```

This script generates and saves a figure with:

- Step response (time plot with response-time annotations)
- Bode magnitude and phase
- Nyquist plot

By default, it uses built-in parameters in `control_loop_analysis.py`.
To make updates easier for design iterations, you can also use YAML:

```bash
python control_loop_analysis.py --config config/control_loop_example.yaml
```

Use `--show` to open the plot window interactively.

### What to edit

- `numerator` / `denominator`: transfer function coefficients (descending powers of \(s\))
- `initial_state`: programmable starting condition (state-space initial conditions)
- `step_amplitude`, `step_time`, `input_offset`: input profile
- `t_end`, `dt`: time-window resolution
- `w_min`, `w_max`, `w_points`: frequency sweep for Bode/Nyquist

## Next steps (not in this repo yet)

- Hover-specific scenarios and data export (e.g. CSV/Parquet) for training.
- Optional 6-DOF or 3D dynamics.
- Closed-loop controller design and tuning.
