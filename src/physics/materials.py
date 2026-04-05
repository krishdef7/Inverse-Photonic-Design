"""
Material database for multilayer photonic structures.

Provides refractive indices for common optical materials used in thin film
design. Includes both constant and dispersive (wavelength-dependent) models.

References:
    [1] RefractiveIndex.INFO database
    [2] M. N. Polyanskiy, "Refractive index database"
"""

import numpy as np
from typing import Callable


# ============================================================================
# Constant refractive indices (non-dispersive approximation)
# ============================================================================

MATERIALS = {
    # Dielectrics
    "SiO2": 1.46,    # Silicon dioxide (silica)
    "TiO2": 2.40,    # Titanium dioxide
    "Si3N4": 2.00,   # Silicon nitride
    "MgF2": 1.38,    # Magnesium fluoride
    "Al2O3": 1.77,   # Alumina (sapphire)
    "ZrO2": 2.15,    # Zirconia
    "HfO2": 1.90,    # Hafnium dioxide
    "Ta2O5": 2.16,   # Tantalum pentoxide
    "Nb2O5": 2.30,   # Niobium pentoxide
    "ZnS": 2.35,     # Zinc sulfide
    "CeO2": 2.20,    # Cerium dioxide
    # Substrates
    "glass_BK7": 1.52,
    "fused_silica": 1.46,
    "silicon": 3.50,
    # Environment
    "air": 1.00,
    "vacuum": 1.00,
    "water": 1.33,
}

# Commonly used material pairs for inverse design
HIGH_INDEX_MATERIALS = ["TiO2", "Si3N4", "Ta2O5", "Nb2O5", "ZnS", "ZrO2"]
LOW_INDEX_MATERIALS = ["SiO2", "MgF2", "Al2O3"]


# ============================================================================
# Dispersive models (Sellmeier / Cauchy)
# ============================================================================

def sellmeier_n(wavelength_nm: np.ndarray, B: list, C: list) -> np.ndarray:
    """Sellmeier equation for refractive index.

    n^2 = 1 + sum_i [B_i * lambda^2 / (lambda^2 - C_i)]

    Args:
        wavelength_nm: Wavelengths in nm.
        B: Sellmeier B coefficients.
        C: Sellmeier C coefficients (in um^2).

    Returns:
        Refractive index at each wavelength.
    """
    lam_um = wavelength_nm / 1000.0  # Convert to micrometers
    lam2 = lam_um ** 2
    n_sq = 1.0
    for bi, ci in zip(B, C):
        n_sq = n_sq + bi * lam2 / (lam2 - ci)
    return np.sqrt(n_sq)


def cauchy_n(wavelength_nm: np.ndarray, A: float, B: float, C: float = 0.0) -> np.ndarray:
    """Cauchy dispersion model.

    n(λ) = A + B/λ² + C/λ⁴   (λ in μm)

    Args:
        wavelength_nm: Wavelengths in nm.
        A, B, C: Cauchy coefficients.

    Returns:
        Refractive index at each wavelength.
    """
    lam_um = wavelength_nm / 1000.0
    return A + B / lam_um**2 + C / lam_um**4


# Sellmeier coefficients for common materials
SELLMEIER_COEFFICIENTS = {
    "SiO2": {
        "B": [0.6961663, 0.4079426, 0.8974794],
        "C": [0.0684043**2, 0.1162414**2, 9.896161**2],  # um^2
    },
    "BK7": {
        "B": [1.03961212, 0.231792344, 1.01046945],
        "C": [0.00600069867, 0.0200179144, 103.560653],
    },
}


def get_dispersive_index(material: str, wavelengths: np.ndarray) -> np.ndarray:
    """Get wavelength-dependent refractive index for a material.

    Falls back to constant index if no dispersive model is available.
    """
    if material in SELLMEIER_COEFFICIENTS:
        coeffs = SELLMEIER_COEFFICIENTS[material]
        return sellmeier_n(wavelengths, coeffs["B"], coeffs["C"])
    elif material in MATERIALS:
        return np.full_like(wavelengths, MATERIALS[material], dtype=float)
    else:
        raise ValueError(f"Unknown material: {material}")


def sample_refractive_index(
    n_min: float = 1.3,
    n_max: float = 2.8,
    size: int = 1,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Sample refractive indices uniformly from a physically realistic range.

    The range [1.3, 2.8] covers most common dielectric thin film materials.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.uniform(n_min, n_max, size=size)


def sample_thickness(
    d_min: float = 10.0,
    d_max: float = 300.0,
    size: int = 1,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Sample layer thicknesses uniformly from a realistic range (nm).

    Range [10, 300] nm covers most practical thin film designs.
    """
    if rng is None:
        rng = np.random.default_rng()
    return rng.uniform(d_min, d_max, size=size)
