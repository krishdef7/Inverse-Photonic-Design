"""
Transfer Matrix Method (TMM) for Multilayer Optical Thin Films.

Implements the analytical transfer matrix formalism for computing reflection
and transmission spectra of planar multilayer dielectric structures. This is
the physics backbone of the inverse design pipeline.

References:
    [1] P. Yeh, "Optical Waves in Layered Media", Wiley, 2005.
    [2] H. A. Macleod, "Thin-Film Optical Filters", CRC Press, 2010.
    [3] S. J. Byrnes, "Multilayer optical calculations", arXiv:1603.02720, 2016.
"""

import numpy as np
from typing import Optional, Union
from dataclasses import dataclass


@dataclass
class MultilayerStack:
    """Defines a multilayer optical stack.

    Attributes:
        n_layers: Number of layers (excluding substrate and superstrate).
        thicknesses: Layer thicknesses in nm, shape (n_layers,).
        refractive_indices: Complex refractive indices, shape (n_layers,).
            Can be wavelength-dependent with shape (n_layers, n_wavelengths).
        n_substrate: Refractive index of the substrate (bottom).
        n_superstrate: Refractive index of the superstrate (top, usually air=1.0).
    """
    thicknesses: np.ndarray          # (n_layers,) in nm
    refractive_indices: np.ndarray   # (n_layers,) or (n_layers, n_wl)
    n_substrate: Union[float, np.ndarray] = 1.52   # glass
    n_superstrate: Union[float, np.ndarray] = 1.0  # air


def transfer_matrix_method(
    stack: MultilayerStack,
    wavelengths: np.ndarray,
    theta_inc: float = 0.0,
    polarization: str = "s",
) -> dict:
    """Compute reflection and transmission spectra via the Transfer Matrix Method.

    For each wavelength, constructs the 2x2 system transfer matrix by
    multiplying interface and propagation matrices for each layer.

    Args:
        stack: MultilayerStack defining the structure.
        wavelengths: 1D array of wavelengths in nm.
        theta_inc: Angle of incidence in radians (default: normal incidence).
        polarization: 's' (TE) or 'p' (TM) polarization.

    Returns:
        Dictionary with keys:
            'R': Reflectance spectrum, shape (n_wavelengths,)
            'T': Transmittance spectrum, shape (n_wavelengths,)
            'A': Absorbance spectrum (1 - R - T), shape (n_wavelengths,)
            'wavelengths': Input wavelengths
    """
    n_wl = len(wavelengths)
    n_layers = len(stack.thicknesses)

    if n_layers == 0:
        # No layers — just a substrate/superstrate interface
        n_indices = np.empty((0, n_wl))
    else:
        # Handle scalar or wavelength-dependent refractive indices
        ri = np.asarray(stack.refractive_indices, dtype=complex)
        if ri.ndim == 1:
            # Shape (n_layers,) → broadcast to (n_layers, n_wl)
            n_indices = np.tile(ri[:, np.newaxis], (1, n_wl))
        elif ri.ndim == 2 and ri.shape == (n_layers, n_wl):
            n_indices = ri
        else:
            raise ValueError(
                f"refractive_indices shape {ri.shape} incompatible with "
                f"n_layers={n_layers}, n_wl={n_wl}"
            )

    # Superstrate and substrate indices
    n_sup = np.atleast_1d(stack.n_superstrate).astype(complex)
    n_sub = np.atleast_1d(stack.n_substrate).astype(complex)
    if len(n_sup) == 1:
        n_sup = np.full(n_wl, n_sup[0], dtype=complex)
    if len(n_sub) == 1:
        n_sub = np.full(n_wl, n_sub[0], dtype=complex)

    R = np.zeros(n_wl)
    T = np.zeros(n_wl)

    # Vectorize over all wavelengths simultaneously
    k0 = 2.0 * np.pi / wavelengths  # (n_wl,)
    sin_theta_inc = np.sin(theta_inc)

    cos_theta_sup = np.sqrt(1.0 - sin_theta_inc**2 + 0j) * np.ones(n_wl)
    cos_theta_sub = np.sqrt(1.0 - (n_sup * sin_theta_inc / n_sub) ** 2 + 0j)

    # Vectorized admittance computation (no Python loops)
    eta_sup = _admittance_vec(n_sup, cos_theta_sup, polarization)
    eta_sub = _admittance_vec(n_sub, cos_theta_sub, polarization)

    # Build 2x2 transfer matrices for all wavelengths: M[j] is a 2x2 matrix
    # Store as (n_wl, 2, 2)
    M = np.zeros((n_wl, 2, 2), dtype=complex)
    M[:, 0, 0] = 1.0
    M[:, 1, 1] = 1.0

    for i in range(n_layers):
        ni = n_indices[i]  # (n_wl,)
        di = stack.thicknesses[i]

        cos_theta_i = np.sqrt(1.0 - (n_sup * sin_theta_inc / ni) ** 2 + 0j)  # Snell's law: n_sup·sinθ = nᵢ·sinθᵢ
        eta_i = _admittance_vec(ni, cos_theta_i, polarization)

        delta_i = k0 * ni * cos_theta_i * di  # (n_wl,)
        cos_d = np.cos(delta_i)
        sin_d = np.sin(delta_i)

        # Build layer matrices for all wavelengths: L[j] is 2x2
        L = np.zeros((n_wl, 2, 2), dtype=complex)
        L[:, 0, 0] = cos_d
        L[:, 0, 1] = 1j * sin_d / eta_i
        L[:, 1, 0] = 1j * eta_i * sin_d
        L[:, 1, 1] = cos_d

        # Batch matrix multiply: M = M @ L for each wavelength
        M = np.einsum('wij,wjk->wik', M, L)

    # Extract r and t from the system matrix
    m11 = M[:, 0, 0]
    m12 = M[:, 0, 1]
    m21 = M[:, 1, 0]
    m22 = M[:, 1, 1]

    num_r = (m11 + m12 * eta_sub) * eta_sup - (m21 + m22 * eta_sub)
    den = (m11 + m12 * eta_sub) * eta_sup + (m21 + m22 * eta_sub)

    r = num_r / den
    t = 2.0 * eta_sup / den

    R = np.abs(r) ** 2
    T = np.real(eta_sub / eta_sup) * np.abs(t) ** 2

    A = 1.0 - R - T
    # Clamp small numerical errors
    A = np.clip(A, 0, None)

    return {
        "R": R,
        "T": T,
        "A": A,
        "wavelengths": wavelengths,
    }


def _admittance(n: complex, cos_theta: complex, polarization: str) -> complex:
    """Compute the optical admittance (tilted) for a given polarization.

    For s-polarization (TE): eta = n * cos(theta)
    For p-polarization (TM): eta = n / cos(theta)
    """
    if polarization == "s":
        return n * cos_theta
    elif polarization == "p":
        return n / cos_theta
    else:
        raise ValueError(f"Polarization must be 's' or 'p', got '{polarization}'")


def _admittance_vec(n: np.ndarray, cos_theta: np.ndarray, polarization: str) -> np.ndarray:
    """Vectorized admittance computation over wavelength arrays.

    Args:
        n: Refractive indices, shape (n_wl,).
        cos_theta: Cosine of refraction angle, shape (n_wl,).
        polarization: 's' (TE) or 'p' (TM).

    Returns:
        Admittance array, shape (n_wl,).
    """
    if polarization == "s":
        return n * cos_theta
    elif polarization == "p":
        # Guard against division by zero at grazing incidence
        eps = 1e-12
        cos_safe = np.where(np.abs(cos_theta) < eps, eps, cos_theta)
        return n / cos_safe
    else:
        raise ValueError(f"Polarization must be 's' or 'p', got '{polarization}'")


def compute_spectrum_batch(
    thicknesses_batch: np.ndarray,
    n_indices_batch: np.ndarray,
    wavelengths: np.ndarray,
    n_substrate: float = 1.52,
    n_superstrate: float = 1.0,
    theta_inc: float = 0.0,
    polarization: str = "s",
) -> np.ndarray:
    """Compute reflection spectra for a batch of structures.

    This is the main interface for dataset generation and model evaluation.

    Args:
        thicknesses_batch: Shape (batch_size, n_layers), thicknesses in nm.
        n_indices_batch: Shape (batch_size, n_layers), refractive indices.
        wavelengths: 1D array of wavelengths in nm.
        n_substrate: Substrate refractive index.
        n_superstrate: Superstrate refractive index.
        theta_inc: Angle of incidence in radians.
        polarization: 's' or 'p'.

    Returns:
        Reflectance spectra, shape (batch_size, n_wavelengths).
    """
    batch_size = thicknesses_batch.shape[0]
    n_wl = len(wavelengths)
    R_batch = np.zeros((batch_size, n_wl))

    for b in range(batch_size):
        stack = MultilayerStack(
            thicknesses=thicknesses_batch[b],
            refractive_indices=n_indices_batch[b],
            n_substrate=n_substrate,
            n_superstrate=n_superstrate,
        )
        result = transfer_matrix_method(
            stack, wavelengths, theta_inc=theta_inc, polarization=polarization
        )
        R_batch[b] = result["R"]

    return R_batch


# ============================================================================
# Analytical Validation Functions
# ============================================================================

def fresnel_reflectance(n1: float, n2: float) -> float:
    """Fresnel reflectance at normal incidence for a single interface.

    R = |(n1 - n2) / (n1 + n2)|^2
    """
    return np.abs((n1 - n2) / (n1 + n2)) ** 2


def bragg_mirror_peak_reflectance(n_H: float, n_L: float, n_pairs: int,
                                   n_sub: float = 1.52, n_sup: float = 1.0) -> float:
    """Theoretical peak reflectance of a quarter-wave Bragg mirror.

    For a stack of N pairs of (H, L) quarter-wave layers:
    R = [(n_sup * n_L^{2N} - n_sub * n_H^{2N}) /
         (n_sup * n_L^{2N} + n_sub * n_H^{2N})]^2

    Ref: Yeh, "Optical Waves in Layered Media", Ch. 5.
    """
    ratio = (n_sup * n_L ** (2 * n_pairs) - n_sub * n_H ** (2 * n_pairs)) / \
            (n_sup * n_L ** (2 * n_pairs) + n_sub * n_H ** (2 * n_pairs))
    return ratio ** 2


def quarter_wave_thickness(n: float, lambda_center: float) -> float:
    """Quarter-wave optical thickness for a given refractive index and center wavelength.

    d = lambda_center / (4 * n)
    """
    return lambda_center / (4.0 * n)


def build_bragg_mirror(n_H: float, n_L: float, n_pairs: int,
                        lambda_center: float) -> MultilayerStack:
    """Construct a quarter-wave Bragg mirror stack.

    Structure: (H L)^N — alternating high/low index quarter-wave layers.

    Args:
        n_H: High refractive index.
        n_L: Low refractive index.
        n_pairs: Number of H-L pairs.
        lambda_center: Center (design) wavelength in nm.

    Returns:
        MultilayerStack for the Bragg mirror.
    """
    d_H = quarter_wave_thickness(n_H, lambda_center)
    d_L = quarter_wave_thickness(n_L, lambda_center)

    thicknesses = []
    indices = []
    for _ in range(n_pairs):
        thicknesses.extend([d_H, d_L])
        indices.extend([n_H, n_L])

    return MultilayerStack(
        thicknesses=np.array(thicknesses),
        refractive_indices=np.array(indices),
        n_substrate=1.52,
        n_superstrate=1.0,
    )


def build_antireflection_coating(n_film: float, n_substrate: float,
                                  lambda_center: float) -> MultilayerStack:
    """Build a single-layer quarter-wave anti-reflection coating.

    Ideal AR condition: n_film = sqrt(n_substrate * n_superstrate).
    Layer thickness: lambda / (4 * n_film).

    Args:
        n_film: Film refractive index (ideally sqrt(n_sub)).
        n_substrate: Substrate refractive index.
        lambda_center: Design wavelength in nm.

    Returns:
        MultilayerStack for the AR coating.
    """
    d = quarter_wave_thickness(n_film, lambda_center)
    return MultilayerStack(
        thicknesses=np.array([d]),
        refractive_indices=np.array([n_film]),
        n_substrate=n_substrate,
        n_superstrate=1.0,
    )
