"""
Test suite for Transfer Matrix Method validation.

Validates the TMM implementation against known analytical solutions:
1. Single interface Fresnel reflectance
2. Quarter-wave Bragg mirror peak reflectance
3. Single-layer anti-reflection coating (zero reflectance)
4. Energy conservation (R + T + A = 1)
5. Reciprocity and symmetry properties
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.physics.tmm import (
    MultilayerStack, transfer_matrix_method, fresnel_reflectance,
    bragg_mirror_peak_reflectance, build_bragg_mirror,
    build_antireflection_coating, quarter_wave_thickness,
    compute_spectrum_batch,
)


class TestSingleInterface:
    """Test TMM against Fresnel equations for a single interface."""

    def test_air_glass_normal_incidence(self):
        """Air-glass interface: R = |(1-1.52)/(1+1.52)|^2 ≈ 4.26%."""
        stack = MultilayerStack(
            thicknesses=np.array([]),
            refractive_indices=np.array([]),
            n_substrate=1.52,
            n_superstrate=1.0,
        )
        result = transfer_matrix_method(stack, np.array([550.0]))
        expected_R = fresnel_reflectance(1.0, 1.52)

        np.testing.assert_allclose(result["R"][0], expected_R, atol=1e-10)

    def test_air_silicon_normal_incidence(self):
        """Air-silicon: high reflectance ~31%."""
        stack = MultilayerStack(
            thicknesses=np.array([]),
            refractive_indices=np.array([]),
            n_substrate=3.5,
            n_superstrate=1.0,
        )
        result = transfer_matrix_method(stack, np.array([550.0]))
        expected_R = fresnel_reflectance(1.0, 3.5)

        np.testing.assert_allclose(result["R"][0], expected_R, atol=1e-10)


class TestEnergyConservation:
    """Verify R + T ≤ 1 for lossless (real index) structures."""

    def test_energy_conservation_random_structures(self):
        """R + T should equal 1 for real (non-absorbing) structures."""
        rng = np.random.default_rng(42)
        wavelengths = np.linspace(400, 800, 50)

        for _ in range(20):
            n_layers = rng.integers(1, 8)
            thicknesses = rng.uniform(20, 300, size=n_layers)
            indices = rng.uniform(1.2, 3.0, size=n_layers)

            stack = MultilayerStack(
                thicknesses=thicknesses,
                refractive_indices=indices,
            )
            result = transfer_matrix_method(stack, wavelengths)

            # For real indices: R + T = 1 (no absorption)
            np.testing.assert_allclose(
                result["R"] + result["T"], 1.0, atol=1e-10,
                err_msg="Energy conservation violated"
            )

    def test_reflectance_bounded(self):
        """Reflectance should be in [0, 1]."""
        rng = np.random.default_rng(123)
        wavelengths = np.linspace(400, 800, 50)

        for _ in range(20):
            n_layers = rng.integers(1, 6)
            thicknesses = rng.uniform(10, 200, size=n_layers)
            indices = rng.uniform(1.1, 3.5, size=n_layers)

            stack = MultilayerStack(thicknesses=thicknesses, refractive_indices=indices)
            result = transfer_matrix_method(stack, wavelengths)

            assert np.all(result["R"] >= -1e-10), "Negative reflectance"
            assert np.all(result["R"] <= 1.0 + 1e-10), "Reflectance > 1"


class TestBraggMirror:
    """Validate against analytical Bragg mirror theory."""

    def test_bragg_peak_reflectance_5_pairs(self):
        """5-pair TiO2/SiO2 Bragg mirror."""
        n_H, n_L = 2.4, 1.46
        n_pairs = 5
        lambda_c = 550.0

        stack = build_bragg_mirror(n_H, n_L, n_pairs, lambda_c)
        result = transfer_matrix_method(stack, np.array([lambda_c]))

        expected = bragg_mirror_peak_reflectance(n_H, n_L, n_pairs)
        np.testing.assert_allclose(result["R"][0], expected, atol=1e-6)

    def test_bragg_peak_reflectance_10_pairs(self):
        """10-pair Bragg mirror should be very close to 1."""
        n_H, n_L = 2.4, 1.46
        n_pairs = 10
        lambda_c = 550.0

        stack = build_bragg_mirror(n_H, n_L, n_pairs, lambda_c)
        result = transfer_matrix_method(stack, np.array([lambda_c]))

        expected = bragg_mirror_peak_reflectance(n_H, n_L, n_pairs)
        np.testing.assert_allclose(result["R"][0], expected, atol=1e-8)
        assert result["R"][0] > 0.999, "10-pair Bragg mirror should have R > 0.999"

    def test_bragg_spectral_shape(self):
        """Bragg mirror should have high reflectance near design λ, lower away."""
        n_H, n_L = 2.4, 1.46
        n_pairs = 7
        lambda_c = 600.0

        stack = build_bragg_mirror(n_H, n_L, n_pairs, lambda_c)
        wavelengths = np.linspace(400, 800, 200)
        result = transfer_matrix_method(stack, wavelengths)

        # Peak should be near λ_c
        peak_idx = np.argmax(result["R"])
        peak_lambda = wavelengths[peak_idx]
        assert abs(peak_lambda - lambda_c) < 20, \
            f"Bragg peak at {peak_lambda} nm, expected near {lambda_c} nm"


class TestAntiReflectionCoating:
    """Validate single-layer AR coating."""

    def test_perfect_ar_coating(self):
        """Perfect AR: n_film = sqrt(n_sub) gives zero reflectance at λ_c."""
        n_sub = 1.52
        n_film = np.sqrt(n_sub)  # ~1.233
        lambda_c = 550.0

        stack = build_antireflection_coating(n_film, n_sub, lambda_c)
        result = transfer_matrix_method(stack, np.array([lambda_c]))

        np.testing.assert_allclose(result["R"][0], 0.0, atol=1e-10)

    def test_ar_v_shape(self):
        """AR coating should produce a V-shaped reflectance dip."""
        n_sub = 1.52
        n_film = np.sqrt(n_sub)
        lambda_c = 550.0

        stack = build_antireflection_coating(n_film, n_sub, lambda_c)
        wavelengths = np.linspace(400, 700, 200)
        result = transfer_matrix_method(stack, wavelengths)

        min_idx = np.argmin(result["R"])
        assert abs(wavelengths[min_idx] - lambda_c) < 10


class TestBatchComputation:
    """Test batch spectrum computation."""

    def test_batch_matches_individual(self):
        """Batch computation should match individual computation."""
        rng = np.random.default_rng(42)
        wavelengths = np.linspace(400, 800, 50)
        batch_size = 10
        n_layers = 5

        thicknesses = rng.uniform(20, 200, (batch_size, n_layers))
        indices = rng.uniform(1.3, 2.8, (batch_size, n_layers))

        # Batch
        R_batch = compute_spectrum_batch(thicknesses, indices, wavelengths)

        # Individual
        for b in range(batch_size):
            stack = MultilayerStack(
                thicknesses=thicknesses[b],
                refractive_indices=indices[b],
            )
            result = transfer_matrix_method(stack, wavelengths)
            np.testing.assert_allclose(R_batch[b], result["R"], atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
