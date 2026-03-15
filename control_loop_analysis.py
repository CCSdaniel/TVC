"""
Control loop analysis utility for LTI systems.

Given a transfer function, this script generates:
- Step response plot (with optional initial state)
- Bode magnitude/phase plots
- Nyquist plot

Usage examples:
    python control_loop_analysis.py
    python control_loop_analysis.py --config config/control_loop_example.yaml
    python control_loop_analysis.py --config config/control_loop_example.yaml --show
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy import signal


@dataclass
class AnalysisConfig:
    # Transfer function G(s) = numerator(s) / denominator(s), descending powers of s
    numerator: list[float]
    denominator: list[float]

    # Initial condition in state-space coordinates; leave empty for zero initial state
    initial_state: list[float]

    # Step input u(t): input_offset + step_amplitude * 1(t - step_time)
    input_offset: float
    step_amplitude: float
    step_time: float

    # Time-domain simulation settings
    t_end: float
    dt: float

    # Frequency-domain settings (rad/s)
    w_min: float
    w_max: float
    w_points: int

    # Output/plot settings
    output_dir: str
    output_name: str
    show_plots: bool

    @classmethod
    def default(cls) -> "AnalysisConfig":
        return cls(
            numerator=[1.0],
            denominator=[1.0, 2.0, 1.0],  # Example: 1 / (s^2 + 2s + 1)
            initial_state=[],  # [] -> auto zero-state
            input_offset=0.0,
            step_amplitude=1.0,
            step_time=0.0,
            t_end=10.0,
            dt=0.01,
            w_min=1e-2,
            w_max=1e2,
            w_points=2000,
            output_dir="outputs",
            output_name="control_loop_analysis",
            show_plots=False,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisConfig":
        default_cfg = cls.default()
        allowed_keys = {f.name for f in fields(cls)}
        unknown_keys = set(data.keys()) - allowed_keys
        if unknown_keys:
            raise ValueError(f"Unknown config keys: {sorted(unknown_keys)}")

        merged = {f.name: getattr(default_cfg, f.name) for f in fields(cls)}
        merged.update(data)
        return cls(**merged)


def load_config(config_path: str | None) -> AnalysisConfig:
    if not config_path:
        return AnalysisConfig.default()

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError("Config YAML must define a dictionary/object at top level.")
    return AnalysisConfig.from_dict(raw)


def make_time_vector(t_end: float, dt: float) -> np.ndarray:
    if dt <= 0.0:
        raise ValueError("dt must be > 0.")
    if t_end <= 0.0:
        raise ValueError("t_end must be > 0.")
    n = int(np.floor(t_end / dt)) + 1
    return np.linspace(0.0, dt * (n - 1), n)


def create_transfer_function(cfg: AnalysisConfig) -> signal.TransferFunction:
    num = np.asarray(cfg.numerator, dtype=float)
    den = np.asarray(cfg.denominator, dtype=float)
    if num.size == 0 or den.size == 0:
        raise ValueError("numerator and denominator must be non-empty.")
    if np.allclose(den, 0.0):
        raise ValueError("denominator cannot be all zeros.")
    return signal.TransferFunction(num, den)


def make_initial_state(cfg: AnalysisConfig, ss: signal.StateSpace) -> np.ndarray:
    n_states = int(ss.A.shape[0])
    if not cfg.initial_state:
        return np.zeros(n_states, dtype=float)

    x0 = np.asarray(cfg.initial_state, dtype=float).reshape(-1)
    if x0.size != n_states:
        raise ValueError(
            f"initial_state length ({x0.size}) must match system order ({n_states}). "
            "Set [] for automatic zero-state."
        )
    return x0


def analyze_step_response(
    tf: signal.TransferFunction, cfg: AnalysisConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = make_time_vector(cfg.t_end, cfg.dt)

    ss = tf.to_ss()
    x0 = make_initial_state(cfg, ss)

    u = np.full_like(t, cfg.input_offset, dtype=float)
    u[t >= cfg.step_time] += cfg.step_amplitude

    tout, y, _ = signal.lsim(ss, U=u, T=t, X0=x0)
    return tout, np.asarray(y).reshape(-1), u


def compute_step_metrics(
    t: np.ndarray, y: np.ndarray, step_time: float
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "y_initial": None,
        "y_final": None,
        "rise_time_10_90_s": None,
        "settling_time_2pct_s": None,
        "peak_value": None,
        "overshoot_pct": None,
    }

    if t.size < 2 or y.size != t.size:
        return metrics

    idx_step = int(np.searchsorted(t, step_time, side="left"))
    idx_step = min(max(idx_step, 0), t.size - 1)
    y_initial = float(y[idx_step])
    tail_size = max(5, t.size // 20)
    y_final = float(np.mean(y[-tail_size:]))
    delta = y_final - y_initial

    metrics["y_initial"] = y_initial
    metrics["y_final"] = y_final
    metrics["peak_value"] = float(np.max(y))

    if abs(delta) < 1e-12:
        return metrics

    y_10 = y_initial + 0.1 * delta
    y_90 = y_initial + 0.9 * delta

    post_t = t[idx_step:]
    post_y = y[idx_step:]

    if delta > 0:
        idx10_candidates = np.where(post_y >= y_10)[0]
        idx90_candidates = np.where(post_y >= y_90)[0]
    else:
        idx10_candidates = np.where(post_y <= y_10)[0]
        idx90_candidates = np.where(post_y <= y_90)[0]

    if idx10_candidates.size > 0 and idx90_candidates.size > 0:
        t10 = post_t[int(idx10_candidates[0])]
        t90 = post_t[int(idx90_candidates[0])]
        metrics["rise_time_10_90_s"] = float(max(0.0, t90 - t10))

    band = 0.02 * abs(delta)
    out_of_band = np.where(np.abs(post_y - y_final) > band)[0]
    if out_of_band.size == 0:
        metrics["settling_time_2pct_s"] = 0.0
    else:
        last_oob = int(out_of_band[-1])
        if last_oob + 1 < post_t.size:
            metrics["settling_time_2pct_s"] = float(post_t[last_oob + 1] - step_time)

    if delta > 0:
        overshoot = (np.max(post_y) - y_final) / abs(delta) * 100.0
    else:
        overshoot = (y_final - np.min(post_y)) / abs(delta) * 100.0
    metrics["overshoot_pct"] = float(max(0.0, overshoot))

    return metrics


def plot_results(
    tf: signal.TransferFunction,
    cfg: AnalysisConfig,
    t: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
) -> Path:
    w = np.logspace(np.log10(cfg.w_min), np.log10(cfg.w_max), int(cfg.w_points))
    w_bode, mag_db, phase_deg = signal.bode(tf, w=w)
    _, h = signal.freqresp(tf, w=w)

    metrics = compute_step_metrics(t, y, cfg.step_time)

    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    ax_step = axs[0, 0]
    ax_mag = axs[0, 1]
    ax_nyq = axs[1, 0]
    ax_phase = axs[1, 1]

    # Step response with the programmed input shown on a twin axis
    ax_step.plot(t, y, color="tab:blue", lw=2.0, label="Output y(t)")
    ax_step.set_title("Step Response")
    ax_step.set_xlabel("Time [s]")
    ax_step.set_ylabel("Output")
    ax_step.grid(True, alpha=0.3)
    ax_step.axvline(cfg.step_time, color="gray", ls="--", lw=1.0, label="Step start")

    ax_step_input = ax_step.twinx()
    ax_step_input.plot(t, u, color="tab:orange", lw=1.5, ls="--", label="Input u(t)")
    ax_step_input.set_ylabel("Input")

    # Annotate standard response times when available
    if metrics["rise_time_10_90_s"] is not None:
        rise_t = float(metrics["rise_time_10_90_s"])
        ax_step.text(
            0.02,
            0.98,
            f"Rise time (10-90%): {rise_t:.3f} s",
            transform=ax_step.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.8"},
        )
    if metrics["settling_time_2pct_s"] is not None:
        settle_t = float(metrics["settling_time_2pct_s"])
        ax_step.text(
            0.02,
            0.88,
            f"Settling time (2%): {settle_t:.3f} s",
            transform=ax_step.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "0.8"},
        )

    # Bode
    ax_mag.semilogx(w_bode, mag_db, color="tab:green", lw=1.8)
    ax_mag.set_title("Bode Magnitude")
    ax_mag.set_xlabel("Frequency [rad/s]")
    ax_mag.set_ylabel("Magnitude [dB]")
    ax_mag.grid(True, which="both", alpha=0.3)

    ax_phase.semilogx(w_bode, phase_deg, color="tab:purple", lw=1.8)
    ax_phase.set_title("Bode Phase")
    ax_phase.set_xlabel("Frequency [rad/s]")
    ax_phase.set_ylabel("Phase [deg]")
    ax_phase.grid(True, which="both", alpha=0.3)

    # Nyquist: positive and mirrored negative frequencies
    ax_nyq.plot(np.real(h), np.imag(h), color="tab:red", lw=1.8, label="G(jw), w>0")
    ax_nyq.plot(np.real(h), -np.imag(h), color="tab:red", lw=1.0, ls="--", label="G(jw), w<0")
    ax_nyq.scatter([-1.0], [0.0], marker="x", color="black", s=60, label="-1 + j0")
    ax_nyq.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    ax_nyq.axvline(0.0, color="black", lw=0.8, alpha=0.5)
    ax_nyq.set_title("Nyquist")
    ax_nyq.set_xlabel("Re{G(jw)}")
    ax_nyq.set_ylabel("Im{G(jw)}")
    ax_nyq.grid(True, alpha=0.3)
    ax_nyq.axis("equal")
    ax_nyq.legend(loc="best", fontsize=8)

    tf_text = f"G(s) = {np.array2string(np.asarray(cfg.numerator), precision=3)} / {np.array2string(np.asarray(cfg.denominator), precision=3)}"
    fig.suptitle(tf_text, fontsize=11)
    fig.tight_layout()

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{cfg.output_name}.png"
    fig.savefig(output_path, dpi=160)
    print(f"Saved plot: {output_path}")

    if cfg.show_plots:
        plt.show()
    else:
        plt.close(fig)

    print("Step metrics:")
    for k, v in metrics.items():
        if v is None:
            print(f"  {k}: n/a")
        else:
            print(f"  {k}: {v:.6g}")

    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze an LTI transfer function.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config. If omitted, built-in defaults are used.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show figures interactively (in addition to saving).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.show:
        cfg.show_plots = True

    tf = create_transfer_function(cfg)
    t, y, u = analyze_step_response(tf, cfg)
    plot_results(tf, cfg, t, y, u)


if __name__ == "__main__":
    main()
