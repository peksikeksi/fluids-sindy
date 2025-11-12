"""
plot_okid_era.py
================

Vizuelizacija rezultata OKID i ERA identifikacije.

Ulazi:
    --markov-file : putanja do .npz fajla sa OKID rezultatima (sadrži 'y', 'y_hat', 'markov').
    --era-file    : opcioni .npz sa ERA modelom (sadrži 'singular_values' i sl.).
    --label       : tekst korišćen u nazivima fajlova (npr. 'lti' ili 'lorenz').
    --output-dir  : direktorijum za čuvanje figura (default 'figures/').

Generiše tri figure:
    1. Izlazni signali (tačno vs. rekonstruisano).
    2. Norme Markovljevih parametara (||h_k||_F).
    3. Singularne vrednosti ERA Hankel matrice (ako je obezbeđena era_file).

Sve oznake i naslovi su na srpskom (latinica) kako bi ispunili zahteve projekta.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_outputs(y: np.ndarray, y_hat: np.ndarray, t: np.ndarray, output_path: Path) -> None:
    """Plot tačnih i rekonstruisanih izlaza po kanalima."""
    p = y.shape[1]
    fig, axes = plt.subplots(p, 1, figsize=(10, 3 * p), sharex=True)
    if p == 1:
        axes = [axes]

    labels = [f"Izlaz $y_{i+1}$" for i in range(p)]
    for i, ax in enumerate(axes):
        ax.plot(t, y[:, i], label="Merena vrednost", color="tab:blue")
        ax.plot(t, y_hat[:, i], label="OKID rekonstrukcija", color="tab:orange", linestyle="--")
        ax.set_ylabel(labels[i])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("Diskretno vreme k")
    fig.suptitle("Izlazi sistema (OKID vs merena putanja)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_markov_norms(markov: np.ndarray, output_path: Path) -> None:
    """Plot Frobenius normi Markovljevih parametara po koraku."""
    norms = np.linalg.norm(markov.reshape(markov.shape[0], -1), axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    markerline, *_ = ax.stem(range(len(norms)), norms, basefmt=" ")
    markerline.set_marker("o")
    markerline.set_markersize(4)
    ax.set_xlabel("Korak k")
    ax.set_ylabel(r"$\|h_k\|_F$")
    ax.set_title("Norme Markovljevih parametara")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_singular_values(singular_values: np.ndarray, output_path: Path) -> None:
    """Plot ERA singularnih vrednosti u log-skali."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(range(1, len(singular_values) + 1), singular_values, marker="o")
    ax.set_xlabel("Indeks")
    ax.set_ylabel("Singularna vrednost")
    ax.set_title("Singularne vrednosti (ERA)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot OKID/ERA rezultata.")
    parser.add_argument("--markov-file", type=Path, required=True, help="NPZ sa 'y', 'y_hat', 'markov'.")
    parser.add_argument("--era-file", type=Path, help="NPZ sa ERA rezultatima (opciono).")
    parser.add_argument("--label", type=str, default="dataset", help="Prefiks za nazive fajlova.")
    parser.add_argument("--output-dir", type=Path, default=Path("figures"), help="Direktorijum za figure.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.markov_file) as data:
        y = data["y"]
        y_hat = data["y_hat"]
        markov = data["markov"]

    t = np.arange(y.shape[0])

    plot_outputs(y, y_hat, t, args.output_dir / f"{args.label}_izlaz.png")
    plot_markov_norms(markov, args.output_dir / f"{args.label}_markov.png")

    if args.era_file is not None and args.era_file.exists():
        with np.load(args.era_file) as era_data:
            singular_values = era_data["singular_values"]
        plot_singular_values(singular_values, args.output_dir / f"{args.label}_singularne_vrednosti.png")

    print(f"Figure sačuvane u {args.output_dir} sa prefiksom '{args.label}_'.")


if __name__ == "__main__":
    main()

