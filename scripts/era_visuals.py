"""
era_visuals.py
===============

Kreira figure za OKID/ERA rezultate kako bi se lako uključile u dokumentaciju.
Vizuelizacije pokrivaju:

1. Singularne vrednosti Hankel matrica (sintetički LTI i linearizovani Lorenc).
2. Poređenje Markovljevih parametara (OKID vs. ERA).
3. Poređenje izlaza (tačan, OKID rekonstrukcija, ERA rekonstrukcija).

Sve slike se čuvaju u `figures/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np

from okid_lti import predict_outputs_from_markov

FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(exist_ok=True)


def reconstruct_markov(markov: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Dobij Markovljeve parametre iz ERA modela koristeći residual = markov - markov_hat."""
    return markov - residual


def compute_era_outputs(
    markov_hat: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Izračunaj izlaz koristeći Markov parametre dobijene ERA modelom."""
    return predict_outputs_from_markov(u, markov_hat)


def plot_singular_values(values: np.ndarray, title: str, output_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(np.arange(1, len(values) + 1), values, marker="o")
    ax.set_title(title)
    ax.set_xlabel("Indeks $k$")
    ax.set_ylabel("Singularna vrednost")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=200)
    plt.close(fig)


def plot_markov_comparison(
    markov_true: np.ndarray,
    markov_hat: np.ndarray,
    channel: Tuple[int, int],
    title: str,
    output_name: str,
    window: int,
) -> None:
    i, j = channel
    k = np.arange(window)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(k, markov_true[:window, i, j], label="OKID", linewidth=1.4)
    ax.plot(k, markov_hat[:window, i, j], label="ERA", linewidth=1.4, linestyle="--")
    ax.set_title(title)
    ax.set_xlabel("Korak $k$")
    ax.set_ylabel("Markov parametar")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=200)
    plt.close(fig)


def plot_output_series(
    y_true: np.ndarray,
    y_okid: np.ndarray,
    y_era: np.ndarray,
    title: str,
    output_name: str,
    sample_window: int = 400,
) -> None:
    n = min(sample_window, y_true.shape[0])
    t = np.arange(n)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, y_true[:n], label="Tačno", linewidth=1.2)
    ax.plot(t, y_okid[:n], label="OKID", linewidth=1.0, linestyle="--")
    ax.plot(t, y_era[:n], label="ERA", linewidth=1.0, linestyle=":")
    ax.set_title(title)
    ax.set_xlabel("Diskretni korak")
    ax.set_ylabel("Izlaz")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / output_name, dpi=200)
    plt.close(fig)


def process_dataset(
    markov_path: Path,
    era_path: Path,
    dataset_prefix: str,
    file_prefix: str,
    markov_window: int,
    channel: Tuple[int, int],
    output_window: int = 400,
) -> None:
    markov_data = np.load(markov_path)
    era_data = np.load(era_path)

    markov_true = markov_data["markov"]
    y_true = markov_data["y"][:, channel[0]]
    y_okid = markov_data["y_hat"][:, channel[0]]
    u = markov_data["u"]

    singular_values = era_data["singular_values"]
    markov_hat = reconstruct_markov(markov_true, era_data["residual"])
    y_era = compute_era_outputs(markov_hat, u)[:, channel[0]]

    plot_singular_values(
        singular_values,
        f"Singularne vrednosti – {dataset_prefix}",
        f"{file_prefix}_singularne_vrednosti.png",
    )
    plot_markov_comparison(
        markov_true,
        markov_hat,
        channel,
        f"Markov parametri – {dataset_prefix} (kanal {channel[0] + 1})",
        f"{file_prefix}_markov.png",
        window=markov_window,
    )
    plot_output_series(
        y_true,
        y_okid,
        y_era,
        f"Izlaz kanala {channel[0] + 1} – {dataset_prefix}",
        f"{file_prefix}_izlaz.png",
        sample_window=output_window,
    )


def main() -> None:
    process_dataset(
        markov_path=Path("data") / "okid_markov.npz",
        era_path=Path("data") / "era_model.npz",
        dataset_prefix="LTI",
        file_prefix="lti",
        markov_window=80,
        channel=(0, 0),
        output_window=400,
    )
    process_dataset(
        markov_path=Path("data") / "lorenz_okid_markov.npz",
        era_path=Path("data") / "lorenz_era_model.npz",
        dataset_prefix="Lorenc linearizacija",
        file_prefix="lorenz_linearizacija",
        markov_window=100,
        channel=(0, 0),
        output_window=600,
    )


if __name__ == "__main__":
    main()

