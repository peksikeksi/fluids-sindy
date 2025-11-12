"""Linearizacija Lorenca i OKID procena Markovljevih parametara."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from okid_lti import (
    LTISystem,
    estimate_markov_parameters,
    generate_prbs,
    predict_outputs_from_markov,
    simulate_lti,
)

DEFAULT_OUTPUT = Path("data") / "lorenz_okid_markov.npz"


@dataclass
class LorenzParams:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0


def lorenz_rhs(t: float, state: np.ndarray, params: LorenzParams) -> np.ndarray:
    x, y, z = state
    return np.array(
        [
            params.sigma * (y - x),
            x * (params.rho - z) - y,
            x * y - params.beta * z,
        ]
    )


def lorenz_jacobian(state: np.ndarray, params: LorenzParams) -> np.ndarray:
    x, y, z = state
    return np.array(
        [
            [-params.sigma, params.sigma, 0.0],
            [params.rho - z, -1.0, -x],
            [y, x, -params.beta],
        ]
    )


def linearize_lorenz(t_ref: float, dt: float, params: LorenzParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simuliraj Lorenca i vrati stanje, kontinualni i diskretni Jakobijan."""
    solve_config = dict(rtol=1e-10, atol=1e-12, dense_output=True)
    t_span = (0.0, t_ref + 1.0)
    t_eval = np.arange(t_span[0], t_span[1] + 0.001, 0.001)
    initial_state = np.array([1.0, -1.0, 20.0])

    solution = solve_ivp(
        fun=lambda t, s: lorenz_rhs(t, s, params),
        t_span=t_span,
        y0=initial_state,
        t_eval=t_eval,
        **solve_config,
    )

    if solution.sol is not None:
        state = solution.sol(t_ref).squeeze()
    else:
        state = np.array([np.interp(t_ref, solution.t, solution.y[i]) for i in range(solution.y.shape[0])])

    A_c = lorenz_jacobian(state, params)
    A_d = expm(A_c * dt)
    return state, A_c, A_d


def run_okid_for_linearized_lorenz(
    A_d: np.ndarray,
    samples: int,
    horizon: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = A_d.shape[0]
    system = LTISystem(A=A_d, B=np.eye(n), C=np.eye(n), D=np.zeros((n, n)))

    inputs = generate_prbs(samples, channels=n, seed=seed)
    _, outputs = simulate_lti(
        system,
        inputs,
        x0=np.zeros(n),
        process_noise_std=0.0,
        measurement_noise_std=0.01,
        seed=seed,
    )

    markov = estimate_markov_parameters(inputs, outputs, horizon=horizon)
    outputs_hat = predict_outputs_from_markov(inputs, markov)
    return inputs, outputs, outputs_hat, markov


def save_results(
    path: Path,
    A_c: np.ndarray,
    A_d: np.ndarray,
    inputs: np.ndarray,
    outputs: np.ndarray,
    outputs_hat: np.ndarray,
    markov: np.ndarray,
    state: np.ndarray,
    dt: float,
    t_ref: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        A_c=A_c,
        A_d=A_d,
        B=np.eye(A_d.shape[0]),
        C=np.eye(A_d.shape[0]),
        D=np.zeros_like(A_d),
        u=inputs,
        y=outputs,
        y_hat=outputs_hat,
        markov=markov,
        x_ref=state,
        dt=dt,
        t_ref=t_ref,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="OKID na lokalno linearizovanom Lorenc sistemu.")
    parser.add_argument("--t-ref", type=float, default=12.0, help="Trenutak linearizacije (s).")
    parser.add_argument("--dt", type=float, default=0.01, help="Diskretizacioni korak.")
    parser.add_argument("--samples", type=int, default=3000, help="Broj diskretnih uzoraka.")
    parser.add_argument("--horizon", type=int, default=120, help="Dužina Markovljeve sekvence.")
    parser.add_argument("--seed", type=int, default=2025, help="Seed za pobudu i šum.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Lokacija za čuvanje rezultata.")
    args = parser.parse_args()

    params = LorenzParams()
    state, A_c, A_d = linearize_lorenz(args.t_ref, args.dt, params)
    inputs, outputs, outputs_hat, markov = run_okid_for_linearized_lorenz(
        A_d=A_d,
        samples=args.samples,
        horizon=args.horizon,
        seed=args.seed,
    )

    residual = outputs - outputs_hat

    rms_outputs = np.sqrt(np.mean(outputs**2))
    rms_residual = np.sqrt(np.mean(residual**2))
    relative_rms = rms_residual / (rms_outputs + 1e-12)

    save_results(
        args.output,
        A_c=A_c,
        A_d=A_d,
        inputs=inputs,
        outputs=outputs,
        outputs_hat=outputs_hat,
        markov=markov,
        state=state,
        dt=args.dt,
        t_ref=args.t_ref,
    )

    eigvals = np.linalg.eigvals(A_d)
    print(f"Linearizacija u t={args.t_ref:.2f} s: ||A_c||_2 = {np.linalg.norm(A_c):.3f}")
    print(f"Svojstvene vrednosti A_d: {np.round(eigvals, 6)}")
    print(f"Relativna RMS greška (OKID): {relative_rms:.3%}")
    print(f"Rezultati sačuvani u {args.output}")


if __name__ == "__main__":
    main()

