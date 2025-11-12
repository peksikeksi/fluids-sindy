"""OKID identifikacija za mali sintetički LTI sistem."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

DEFAULT_OUTPUT = Path("data") / "okid_markov.npz"


@dataclass
class LTISystem:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray


def generate_prbs(length: int, channels: int, seed: int | None = None) -> np.ndarray:
    """Jednostavan PRBS signal sa povremenim nulama radi boljeg pobuđivanja."""
    rng = np.random.default_rng(seed)
    sequence = rng.choice([-1.0, 1.0], size=(length, channels))
    mask = rng.random(size=(length, channels)) < 0.05
    sequence[mask] = 0.0
    return sequence


def simulate_lti(
    system: LTISystem,
    inputs: np.ndarray,
    x0: np.ndarray | None = None,
    process_noise_std: float = 0.0,
    measurement_noise_std: float = 0.01,
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Diskretna simulacija x_{k+1}=Ax_k+Bu_k, y_k=Cx_k+Du_k."""
    N = inputs.shape[0]
    n = system.A.shape[0]
    p = system.C.shape[0]
    rng = np.random.default_rng(seed)

    x = np.zeros((N + 1, n))
    y = np.zeros((N, p))

    x[0] = rng.normal(scale=0.1, size=n) if x0 is None else np.asarray(x0, dtype=float)

    for k in range(N):
        proc_noise = rng.normal(scale=process_noise_std, size=n)
        meas_noise = rng.normal(scale=measurement_noise_std, size=p)
        x[k + 1] = system.A @ x[k] + system.B @ inputs[k] + proc_noise
        y[k] = system.C @ x[k] + system.D @ inputs[k] + meas_noise

    return x, y


def estimate_markov_parameters(inputs: np.ndarray, outputs: np.ndarray, horizon: int) -> np.ndarray:
    """Procena prvih `horizon` Markovljevih parametara (impulsni odziv)."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    inputs = np.asarray(inputs, dtype=float)
    outputs = np.asarray(outputs, dtype=float)

    N, m = inputs.shape
    if outputs.shape[0] != N:
        raise ValueError("Input i output serije moraju biti iste dužine.")
    if horizon > N:
        raise ValueError("horizon ne može biti veći od dužine signala.")

    rows = N - horizon + 1
    Phi = np.zeros((rows, horizon * m))

    for row, k in enumerate(range(horizon - 1, N)):
        window = inputs[k - np.arange(horizon)]
        Phi[row] = window.reshape(-1)

    markov = np.zeros((horizon, outputs.shape[1], m))
    for output_idx in range(outputs.shape[1]):
        target = outputs[horizon - 1 :, output_idx]
        coeffs, *_ = np.linalg.lstsq(Phi, target, rcond=None)
        markov[:, output_idx, :] = coeffs.reshape(horizon, m)

    return markov


def predict_outputs_from_markov(inputs: np.ndarray, markov: np.ndarray) -> np.ndarray:
    """Konvolucija Markovljeve sekvence sa ulazom radi rekonstrukcije izlaza."""
    horizon, p, m = markov.shape
    N = inputs.shape[0]
    y_hat = np.zeros((N, p))

    for k in range(N):
        max_lag = min(horizon, k + 1)
        for lag in range(max_lag):
            y_hat[k] += markov[lag] @ inputs[k - lag]

    return y_hat


def main() -> None:
    parser = argparse.ArgumentParser(description="OKID na sintetičkom LTI sistemu.")
    parser.add_argument("--samples", type=int, default=2000, help="Broj uzoraka.")
    parser.add_argument("--horizon", type=int, default=80, help="Dužina Markovljeve sekvence.")
    parser.add_argument("--seed", type=int, default=2025, help="Seed za PRBS/šum.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Putanja za čuvanje rezultata (.npz).",
    )
    args = parser.parse_args()

    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    system = LTISystem(
        A=np.array(
            [
                [0.92, 0.15, 0.0],
                [-0.2, 0.95, 0.05],
                [0.0, -0.1, 0.9],
            ]
        ),
        B=np.array([[0.1], [0.05], [0.2]]),
        C=np.array([[1.0, 0.0, -0.2]]),
        D=np.array([[0.0]]),
    )

    inputs = generate_prbs(args.samples, channels=system.B.shape[1], seed=args.seed)
    _, outputs = simulate_lti(
        system,
        inputs,
        process_noise_std=0.0,
        measurement_noise_std=0.02,
        seed=args.seed,
    )

    markov = estimate_markov_parameters(inputs, outputs, horizon=args.horizon)
    outputs_hat = predict_outputs_from_markov(inputs, markov)

    residual = outputs - outputs_hat
    rms_output = np.sqrt(np.mean(outputs**2))
    rms_residual = np.sqrt(np.mean(residual**2))
    rel_rms = rms_residual / (rms_output + 1e-12)

    np.savez(
        output_path,
        A=system.A,
        B=system.B,
        C=system.C,
        D=system.D,
        u=inputs,
        y=outputs,
        markov=markov,
        y_hat=outputs_hat,
    )

    print(f"Rezultati sačuvani u {output_path}")
    print(f"Relativna RMS greška rekonstrukcije: {rel_rms:.3%}")


if __name__ == "__main__":
    main()

