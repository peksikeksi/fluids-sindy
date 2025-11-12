"""ERA (Eigensystem Realization Algorithm) na sekvenci Markovljevih parametara."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ERAResult:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    singular_values: np.ndarray


def build_block_hankel(markov: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Konstruisanje blok-Hankel matrice iz Markovljevih parametara."""
    K, p, m = markov.shape
    if rows <= 0 or cols <= 0:
        raise ValueError("rows i cols moraju biti pozitivni.")
    if rows + cols > K:
        raise ValueError("rows + cols ne sme biti veći od broja Markovljevih parametara.")

    hankel = np.zeros((p * rows, m * cols))
    for i in range(rows):
        for j in range(cols):
            hankel[i * p : (i + 1) * p, j * m : (j + 1) * m] = markov[i + j]
    return hankel


def select_model_order(singular_values: np.ndarray, order: int | None, energy_threshold: float) -> int:
    if order is not None:
        return max(1, min(order, len(singular_values)))

    cumulative = np.cumsum(singular_values)
    cumulative /= cumulative[-1]
    selected = np.searchsorted(cumulative, energy_threshold) + 1
    return max(1, min(selected, len(singular_values)))


def perform_era(
    markov: np.ndarray,
    block_rows: int,
    block_cols: int,
    order: int | None,
    energy_threshold: float,
) -> ERAResult:
    H0 = build_block_hankel(markov, block_rows, block_cols)
    H1 = build_block_hankel(markov[1:], block_rows, block_cols)

    U, s, Vt = np.linalg.svd(H0, full_matrices=False)
    r = select_model_order(s, order, energy_threshold)

    Ur = U[:, :r]
    Sr = np.diag(s[:r])
    Vr = Vt[:r, :].T

    sqrt_Sr = np.sqrt(Sr)
    inv_sqrt_Sr = np.linalg.inv(sqrt_Sr)

    A = inv_sqrt_Sr @ Ur.T @ H1 @ Vr @ inv_sqrt_Sr
    B = sqrt_Sr @ Vr.T
    C = Ur @ sqrt_Sr
    D = markov[0]

    p, m = markov.shape[1], markov.shape[2]
    return ERAResult(
        A=A,
        B=B[:, :m],
        C=C[:p, :],
        D=D,
        singular_values=s,
    )


def reproduce_markov(result: ERAResult, horizon: int) -> np.ndarray:
    """Rekonstrukcija Markovljeve sekvence iz redukovanog modela."""
    markov = np.zeros((horizon, result.C.shape[0], result.B.shape[1]))
    markov[0] = result.D
    power = np.eye(result.A.shape[0])
    for k in range(1, horizon):
        power = result.A @ power
        markov[k] = result.C @ power @ result.B
    return markov


def save_result(path: Path, result: ERAResult, residual: np.ndarray, rel_error: float, rows: int, cols: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        A=result.A,
        B=result.B,
        C=result.C,
        D=result.D,
        singular_values=result.singular_values,
        residual=residual,
        rel_error=rel_error,
        block_rows=rows,
        block_cols=cols,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="ERA iz Markovljevih parametara.")
    parser.add_argument("--markov-file", type=Path, required=True, help=".npz sa poljem 'markov'.")
    parser.add_argument("--block-rows", type=int, default=20, help="Broj blok redova Hankel matrice.")
    parser.add_argument("--block-cols", type=int, default=20, help="Broj blok kolona Hankel matrice.")
    parser.add_argument("--order", type=int, default=None, help="Željeni red modela (opciono).")
    parser.add_argument("--energy-threshold", type=float, default=0.999, help="Prag energije za automatski odabir reda.")
    parser.add_argument(
        "--save-path",
        type=Path,
        default=Path("data") / "era_model.npz",
        help="Putanja za čuvanje rezultata.",
    )
    args = parser.parse_args()

    if not args.markov_file.exists():
        raise FileNotFoundError(f"Nije pronađen fajl sa Markov parametrima: {args.markov_file}")

    with np.load(args.markov_file) as data:
        markov = data["markov"]

    result = perform_era(
        markov,
        block_rows=args.block_rows,
        block_cols=args.block_cols,
        order=args.order,
        energy_threshold=args.energy_threshold,
    )

    reconstructed = reproduce_markov(result, horizon=markov.shape[0])
    residual = markov - reconstructed
    rel_error = np.linalg.norm(residual) / (np.linalg.norm(markov) + 1e-12)

    save_result(args.save_path, result, residual, rel_error, args.block_rows, args.block_cols)

    print(f"ERA model sačuvan u {args.save_path}")
    print(f"Autoselektovani red: {result.A.shape[0]}")
    print(f"Relativna RMS greška Markovljeve sekvence: {rel_error:.3%}")


if __name__ == "__main__":
    main()

