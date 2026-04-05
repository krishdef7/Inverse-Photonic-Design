"""
Classical optimization baselines for inverse photonic design.

Implements gradient-based (L-BFGS) and heuristic (Particle Swarm) optimization
methods for finding structures that match a target spectrum. These serve as
non-ML baselines for benchmarking the generative models.
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
from typing import Dict, Tuple, Optional, List
import time

from src.physics.tmm import MultilayerStack, transfer_matrix_method


def spectrum_objective(
    params: np.ndarray,
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
    n_substrate: float = 1.52,
) -> float:
    """Objective function: MSE between candidate and target reflectance spectrum.

    Args:
        params: Flattened structure parameters [d1,...,dN, n1,...,nN] in [0,1].
        target_spectrum: Target reflectance spectrum.
        wavelengths: Wavelength array in nm.
        n_layers: Number of layers.
        d_min, d_max, n_min, n_max: Parameter ranges for denormalization.

    Returns:
        Mean squared error between computed and target spectrum.
    """
    # Denormalize
    thicknesses = params[:n_layers] * (d_max - d_min) + d_min
    indices = params[n_layers:] * (n_max - n_min) + n_min

    stack = MultilayerStack(
        thicknesses=thicknesses,
        refractive_indices=indices,
        n_substrate=n_substrate,
    )
    result = transfer_matrix_method(stack, wavelengths)
    return np.mean((result["R"] - target_spectrum) ** 2)


def lbfgs_inverse_design(
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int = 5,
    d_min: float = 20.0, d_max: float = 250.0,
    n_min: float = 1.3, n_max: float = 2.8,
    n_substrate: float = 1.52,
    n_restarts: int = 10,
    seed: int = 42,
) -> Dict:
    """L-BFGS-B optimization for inverse photonic design.

    Uses multiple random restarts to find diverse solutions.

    Args:
        target_spectrum: Target reflectance, shape (n_wavelengths,).
        wavelengths: Wavelength array in nm.
        n_layers: Number of layers.
        n_restarts: Number of random starting points.
        seed: Random seed.

    Returns:
        Dict with best solution, all solutions, and timing info.
    """
    rng = np.random.default_rng(seed)
    n_params = 2 * n_layers
    bounds = [(0.0, 1.0)] * n_params

    solutions = []
    start_time = time.time()

    for i in range(n_restarts):
        x0 = rng.uniform(0, 1, size=n_params)

        result = minimize(
            spectrum_objective,
            x0,
            args=(target_spectrum, wavelengths, n_layers, d_min, d_max, n_min, n_max, n_substrate),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-10},
        )

        solutions.append({
            "params": result.x,
            "loss": result.fun,
            "success": result.success,
            "n_iterations": result.nit,
        })

    elapsed = time.time() - start_time

    # Sort by loss
    solutions.sort(key=lambda s: s["loss"])

    return {
        "best": solutions[0],
        "all_solutions": solutions,
        "n_restarts": n_restarts,
        "elapsed_time": elapsed,
        "method": "L-BFGS-B",
    }


def differential_evolution_inverse_design(
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int = 5,
    d_min: float = 20.0, d_max: float = 250.0,
    n_min: float = 1.3, n_max: float = 2.8,
    n_substrate: float = 1.52,
    popsize: int = 30,
    maxiter: int = 200,
    seed: int = 42,
    n_runs: int = 5,
) -> Dict:
    """Differential Evolution (global optimizer) for inverse photonic design.

    A population-based heuristic optimization that doesn't require gradients.
    Similar in spirit to Particle Swarm Optimization.

    Args:
        target_spectrum: Target reflectance.
        wavelengths: Wavelength array.
        n_layers: Number of layers.
        popsize: Population size multiplier.
        maxiter: Max generations.
        n_runs: Number of independent runs.

    Returns:
        Dict with best and all solutions.
    """
    n_params = 2 * n_layers
    bounds = [(0.0, 1.0)] * n_params

    solutions = []
    start_time = time.time()

    for run in range(n_runs):
        result = differential_evolution(
            spectrum_objective,
            bounds=bounds,
            args=(target_spectrum, wavelengths, n_layers, d_min, d_max, n_min, n_max, n_substrate),
            popsize=popsize,
            maxiter=maxiter,
            seed=seed + run,
            tol=1e-10,
            mutation=(0.5, 1.0),
            recombination=0.7,
        )

        solutions.append({
            "params": result.x,
            "loss": result.fun,
            "success": result.success,
            "n_iterations": result.nit,
        })

    elapsed = time.time() - start_time
    solutions.sort(key=lambda s: s["loss"])

    return {
        "best": solutions[0],
        "all_solutions": solutions,
        "n_runs": n_runs,
        "elapsed_time": elapsed,
        "method": "Differential Evolution",
    }


def run_all_baselines(
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int = 5,
    d_min: float = 20.0, d_max: float = 250.0,
    n_min: float = 1.3, n_max: float = 2.8,
    n_substrate: float = 1.52,
    seed: int = 42,
) -> Dict[str, Dict]:
    """Run all classical baselines on a target spectrum.

    Returns:
        Dict mapping method name to results.
    """
    common_args = dict(
        target_spectrum=target_spectrum,
        wavelengths=wavelengths,
        n_layers=n_layers,
        d_min=d_min, d_max=d_max,
        n_min=n_min, n_max=n_max,
        n_substrate=n_substrate,
        seed=seed,
    )

    results = {}

    print("Running L-BFGS-B...")
    results["lbfgs"] = lbfgs_inverse_design(**common_args, n_restarts=20)
    print(f"  Best loss: {results['lbfgs']['best']['loss']:.6e}, "
          f"Time: {results['lbfgs']['elapsed_time']:.2f}s")

    print("Running Differential Evolution...")
    results["de"] = differential_evolution_inverse_design(**common_args, n_runs=5)
    print(f"  Best loss: {results['de']['best']['loss']:.6e}, "
          f"Time: {results['de']['elapsed_time']:.2f}s")

    return results
