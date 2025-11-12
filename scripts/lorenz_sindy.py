"""SINDy benchmark za Lorenc sistem – skript verzija originalnog notebook-a."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pysindy as ps
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (potreban za 3D subplot)
from scipy.integrate import solve_ivp


STATE_NAMES = ["x", "y", "z"]


@dataclass
class SimulationConfig:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    t_start: float = 0.0
    t_stop: float = 40.0
    dt: float = 0.01
    initial_state: np.ndarray = field(
        default_factory=lambda: np.array([1.0, -1.0, 20.0], dtype=float)
    )

    @property
    def t_span(self) -> tuple[float, float]:
        return (self.t_start, self.t_stop)

    @property
    def time_grid(self) -> np.ndarray:
        return np.arange(self.t_start, self.t_stop + self.dt, self.dt)


def project_root() -> Path:
    """Vrati koren projekta, čak i kada se skripta pokrene iz `notebooks/`."""
    cwd = Path.cwd()
    if cwd.name == "notebooks":
        os.chdir(cwd.parent)
        return Path.cwd()
    return cwd


def lorenz_rhs(t: float, state: np.ndarray, cfg: SimulationConfig) -> np.ndarray:
    x, y, z = state
    return np.array(
        [
            cfg.sigma * (y - x),
            x * (cfg.rho - z) - y,
            x * y - cfg.beta * z,
        ]
    )


def simulate_lorenz(cfg: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    """Numerička integracija Lorenc sistema."""
    solution = solve_ivp(
        fun=lambda t, s: lorenz_rhs(t, s, cfg),
        t_span=cfg.t_span,
        y0=cfg.initial_state,
        t_eval=cfg.time_grid,
        rtol=1e-9,
        atol=1e-12,
    )
    return solution.t, solution.y.T


def build_sindy_model() -> ps.SINDy:
    """Konfiguriši SINDy model za Lorenc sistem."""
    return ps.SINDy(
        optimizer=ps.STLSQ(threshold=0.1, alpha=1e-5),
        feature_library=ps.PolynomialLibrary(degree=3),
        differentiation_method=ps.FiniteDifference(order=2),
    )


def expected_coefficients(cfg: SimulationConfig) -> dict[str, np.ndarray]:
    """Analitički koeficijenti Lorenc sistema za poređenje."""
    return {
        "1": np.array([0.0, 0.0, 0.0]),
        "x": np.array([-cfg.sigma, cfg.rho, 0.0]),
        "y": np.array([cfg.sigma, -1.0, 0.0]),
        "z": np.array([0.0, 0.0, -cfg.beta]),
        "x y": np.array([0.0, 0.0, 1.0]),
        "x z": np.array([0.0, -1.0, 0.0]),
    }


def compare_coefficients(model: ps.SINDy, cfg: SimulationConfig) -> pd.DataFrame:
    labels = model.feature_library.get_feature_names(STATE_NAMES)
    coeffs = model.coefficients().T
    df = pd.DataFrame(
        coeffs,
        index=labels,
        columns=[r"\dot{x}", r"\dot{y}", r"\dot{z}"],
    )

    rows: list[dict[str, np.ndarray]] = []
    truth = expected_coefficients(cfg)
    for name in labels:
        row = {"feature": name, "identified": df.loc[name].values}
        if name in truth:
            row["true"] = truth[name]
            row["abs_error"] = np.abs(row["identified"] - row["true"])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_errors(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, float]:
    rmse = np.sqrt(np.mean((reference - estimate) ** 2, axis=0))
    rel_l2 = np.linalg.norm(reference - estimate) / np.linalg.norm(reference)
    return rmse, rel_l2


def plot_trajectories(
    points: np.ndarray,
    estimate: np.ndarray,
    target_dir: Path,
) -> None:
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(points[:, 0], points[:, 1], points[:, 2], color="tab:blue", label="Tačno")
    ax.plot(estimate[:, 0], estimate[:, 1], estimate[:, 2], color="tab:orange", label="SINDy")
    ax.set_title("Trajektorije Lorenc sistema (SINDy vs. tačno)")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_zlabel(r"$z$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(target_dir / "lorenz_trajektorija.png", dpi=200)
    plt.close(fig)


def plot_individual_trajectories(
    points: np.ndarray,
    estimate: np.ndarray,
    target_dir: Path,
) -> None:
    for data, name, color in (
        (points, "lorenz_trajektorija_tacno.png", "tab:blue"),
        (estimate, "lorenz_trajektorija_sindy.png", "tab:orange"),
    ):
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        ax.plot(data[:, 0], data[:, 1], data[:, 2], color=color, linewidth=1.0)
        title = "Trajektorija Lorenc sistema (referentna)" if data is points else "Trajektorija Lorenc sistema (SINDy)"
        ax.set_title(title)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        ax.set_zlabel(r"$z$")
        fig.tight_layout()
        fig.savefig(target_dir / name, dpi=200)
        plt.close(fig)


def plot_time_series(
    time: np.ndarray,
    reference: np.ndarray,
    estimate: np.ndarray,
    target_dir: Path,
) -> None:
    labels = [r"$x$", r"$y$", r"$z$"]
    fig, axes = plt.subplots(len(labels), 1, figsize=(10, 8), sharex=True)
    for idx, ax in enumerate(axes):
        ax.plot(time, reference[:, idx], color="tab:blue", label="Tačno")
        ax.plot(time, estimate[:, idx], color="tab:orange", linestyle="--", label="SINDy")
        ax.set_ylabel(labels[idx])
        ax.grid(alpha=0.3)
    axes[0].set_title("Vremenske serije stanja (Lorenc vs. SINDy)")
    axes[-1].set_xlabel("vreme $t$")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(target_dir / "lorenz_signali.png", dpi=200)
    plt.close(fig)


def pretty_print_vector(vector: Iterable[float]) -> str:
    return ", ".join(f"{value:.3f}" for value in vector)


def main() -> None:
    cfg = SimulationConfig()
    root = project_root()
    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)

    time, states = simulate_lorenz(cfg)
    model = build_sindy_model()
    model.fit(states, t=cfg.dt)
    identified = model.simulate(cfg.initial_state, time)

    coef_df = compare_coefficients(model, cfg)
    rmse, rel_l2 = compute_errors(states, identified)
    r2_score = model.score(states, t=cfg.dt)

    print("=== SINDy koeficijenti (identifikovani) ===")
    print(coef_df)
    print("\n=== Performanse ===")
    print(f"R^2 score na trening podacima: {r2_score:.4f}")
    print(f"RMSE po kanalima: [{pretty_print_vector(rmse)}]")
    print(f"Relativna L2 greška trajektorije: {rel_l2:.3e}")

    plot_trajectories(states, identified, figures_dir)
    plot_individual_trajectories(states, identified, figures_dir)
    plot_time_series(time, states, identified, figures_dir)

    print("\nFigure su sačuvane u direktorijumu 'figures/'.")


if __name__ == "__main__":
    main()

