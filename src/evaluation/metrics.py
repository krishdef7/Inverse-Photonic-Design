"""
Evaluation metrics and analysis for inverse photonic design.

Implements comprehensive evaluation covering:
1. Spectral accuracy (how well generated structures match target spectra)
2. Physical feasibility (constraint satisfaction)
3. Solution diversity (variety of generated structures per target)
4. Solution degeneracy analysis (mapping the solution manifold)
5. Comparison with classical baselines
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN

from src.physics.tmm import MultilayerStack, transfer_matrix_method, compute_spectrum_batch
from src.data.generator import denormalize_structure


# ============================================================================
# Spectral Accuracy Metrics
# ============================================================================

def spectral_mse(
    generated_structures: np.ndarray,
    target_spectra: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
    n_substrate: float = 1.52,
) -> Dict[str, np.ndarray]:
    """Compute spectral reconstruction error for generated structures.

    For each generated structure, computes its actual spectrum via TMM
    and measures the MSE against the target spectrum.

    Returns:
        Dict with 'mse_per_sample', 'mean_mse', 'median_mse', 'std_mse'.
    """
    n_samples = generated_structures.shape[0]

    thicknesses, indices = denormalize_structure(
        generated_structures, n_layers, d_min, d_max, n_min, n_max
    )

    computed_spectra = compute_spectrum_batch(thicknesses, indices, wavelengths, n_substrate)

    mse_per_sample = np.mean((computed_spectra - target_spectra) ** 2, axis=1)

    return {
        "mse_per_sample": mse_per_sample,
        "mean_mse": np.mean(mse_per_sample),
        "median_mse": np.median(mse_per_sample),
        "std_mse": np.std(mse_per_sample),
        "computed_spectra": computed_spectra,
    }


def spectral_mae(computed_spectra: np.ndarray, target_spectra: np.ndarray) -> float:
    """Mean Absolute Error between computed and target spectra."""
    return np.mean(np.abs(computed_spectra - target_spectra))


def spectral_correlation(computed_spectra: np.ndarray, target_spectra: np.ndarray) -> np.ndarray:
    """Pearson correlation between each computed and target spectrum pair."""
    n = computed_spectra.shape[0]
    correlations = np.zeros(n)
    for i in range(n):
        if np.std(computed_spectra[i]) > 1e-10 and np.std(target_spectra[i]) > 1e-10:
            correlations[i], _ = pearsonr(computed_spectra[i], target_spectra[i])
        else:
            correlations[i] = 1.0 if np.allclose(computed_spectra[i], target_spectra[i]) else 0.0
    return correlations


def relative_spectral_error(computed_spectra: np.ndarray,
                              target_spectra: np.ndarray) -> np.ndarray:
    """Relative spectral error: ||R_computed - R_target|| / ||R_target||."""
    target_norm = np.linalg.norm(target_spectra, axis=1, keepdims=True)
    target_norm = np.maximum(target_norm, 1e-8)
    return np.linalg.norm(computed_spectra - target_spectra, axis=1) / target_norm.squeeze()


# ============================================================================
# Physical Feasibility Metrics
# ============================================================================

def check_physical_constraints(
    structures: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
) -> Dict[str, np.ndarray]:
    """Check if generated structures satisfy physical constraints.

    Constraints:
    1. Thicknesses within [d_min, d_max]
    2. Refractive indices within [n_min, n_max]
    3. No NaN or Inf values

    Returns:
        Dict with constraint satisfaction statistics.
    """
    thicknesses, indices = denormalize_structure(
        structures, n_layers, d_min, d_max, n_min, n_max
    )

    # Per-sample constraint checks
    d_valid = np.all((thicknesses >= d_min - 1e-3) & (thicknesses <= d_max + 1e-3), axis=1)
    n_valid = np.all((indices >= n_min - 1e-3) & (indices <= n_max + 1e-3), axis=1)
    no_nan = ~np.any(np.isnan(structures), axis=1)

    all_valid = d_valid & n_valid & no_nan

    return {
        "thickness_valid_frac": np.mean(d_valid),
        "index_valid_frac": np.mean(n_valid),
        "no_nan_frac": np.mean(no_nan),
        "all_valid_frac": np.mean(all_valid),
        "all_valid": all_valid,
    }


# ============================================================================
# Posterior Coverage Metrics
# ============================================================================

def maximum_mean_discrepancy(
    samples_p: np.ndarray,
    samples_q: np.ndarray,
    bandwidth: float = None,
) -> float:
    """Maximum Mean Discrepancy (MMD) with Gaussian kernel.

    Measures the distance between two distributions using kernel embeddings.
    MMD = 0 iff the two distributions are identical.

    This is the key metric for answering: "does the generative model recover
    the full posterior p(structure | spectrum)?"

    Args:
        samples_p: Samples from distribution P, shape (n, d).
        samples_q: Samples from distribution Q, shape (m, d).
        bandwidth: Gaussian kernel bandwidth. If None, uses median heuristic.

    Returns:
        MMD^2 estimate (unbiased).

    Reference:
        A. Gretton et al., "A Kernel Two-Sample Test", JMLR 2012.
    """
    n = len(samples_p)
    m = len(samples_q)
    if n < 2 or m < 2:
        return 0.0

    # Median heuristic for bandwidth selection
    if bandwidth is None:
        combined = np.vstack([samples_p[:min(500, n)], samples_q[:min(500, m)]])
        dists = pdist(combined, metric="sqeuclidean")
        bandwidth = np.median(dists)
        if bandwidth < 1e-10:
            bandwidth = 1.0

    def gaussian_kernel(X, Y, bw):
        """Compute Gaussian kernel matrix K(X, Y)."""
        X_sqnorms = np.sum(X ** 2, axis=1)
        Y_sqnorms = np.sum(Y ** 2, axis=1)
        sq_dists = X_sqnorms[:, None] + Y_sqnorms[None, :] - 2.0 * X @ Y.T
        return np.exp(-sq_dists / (2.0 * bw))

    def _mmd_single_bw(bw):
        K_pp = gaussian_kernel(samples_p, samples_p, bw)
        K_qq = gaussian_kernel(samples_q, samples_q, bw)
        K_pq = gaussian_kernel(samples_p, samples_q, bw)
        np.fill_diagonal(K_pp, 0)
        np.fill_diagonal(K_qq, 0)
        return (K_pp.sum() / (n * (n - 1)) +
                K_qq.sum() / (m * (m - 1)) -
                2.0 * K_pq.sum() / (n * m))

    # Average over multiple bandwidths for robustness (Gretton et al.)
    mmd_sq = np.mean([_mmd_single_bw(bandwidth * s) for s in [0.5, 1.0, 2.0]])

    return float(max(mmd_sq, 0.0))


def coverage_and_precision(
    generated: np.ndarray,
    reference: np.ndarray,
    k: int = 5,
) -> Dict[str, float]:
    """Coverage and Precision metrics for posterior evaluation.

    Coverage: fraction of reference modes "covered" by at least one
    generated sample falling within the reference point's k-NN ball.

    Precision: fraction of generated samples that fall within the
    k-NN ball of their nearest reference point (i.e., are "realistic").

    Reference:
        T. Kynkäänniemi et al., "Improved Precision and Recall Metrics
        for Assessing Generative Models", NeurIPS 2019.

    Args:
        generated: Generated structure samples, shape (n_gen, d).
        reference: Reference (ground truth) structure samples, shape (n_ref, d).
        k: Number of nearest neighbors.

    Returns:
        Dict with 'coverage' and 'precision'.
    """
    from sklearn.neighbors import NearestNeighbors

    if len(generated) < k + 1 or len(reference) < k + 1:
        return {"coverage": 0.0, "precision": 0.0}

    # Fit k-NN on reference to get each reference point's k-NN radius
    nn_ref = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(reference)
    ref_distances, _ = nn_ref.kneighbors(reference)
    ref_radii = ref_distances[:, -1]  # k-th nearest neighbor distance per ref point

    # Fit k-NN on generated to get each generated point's k-NN radius
    nn_gen = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(generated)
    gen_distances, _ = nn_gen.kneighbors(generated)
    gen_radii = gen_distances[:, -1]

    # Coverage: for each reference point, is any generated point within its ball?
    # Query: for each reference point, find distance to nearest generated point
    ref_to_gen_distances, _ = nn_gen.kneighbors(reference)
    coverage = float(np.mean(ref_to_gen_distances[:, 0] <= ref_radii))

    # Precision: for each generated point, does it fall within the k-NN ball
    # of its nearest reference point?
    gen_to_ref_distances, gen_to_ref_indices = nn_ref.kneighbors(generated)
    nearest_ref_idx = gen_to_ref_indices[:, 0]
    precision = float(np.mean(gen_to_ref_distances[:, 0] <= ref_radii[nearest_ref_idx]))

    return {"coverage": coverage, "precision": precision}


# ============================================================================
# Solution Diversity Metrics
# ============================================================================

def pairwise_structure_distance(structures: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Compute pairwise distances between generated structures.

    Higher average distance indicates greater diversity.
    """
    if len(structures) < 2:
        return np.array([0.0])
    return pdist(structures, metric=metric)


def solution_diversity_metrics(structures: np.ndarray) -> Dict[str, float]:
    """Comprehensive diversity metrics for a set of generated structures.

    Args:
        structures: Shape (n_samples, structure_dim).

    Returns:
        Dict with diversity statistics.
    """
    if len(structures) < 2:
        return {"mean_distance": 0, "std_distance": 0, "min_distance": 0,
                "max_distance": 0, "entropy": 0}

    distances = pairwise_structure_distance(structures)

    # Variance of each parameter across samples
    param_variances = np.var(structures, axis=0)

    return {
        "mean_distance": float(np.mean(distances)),
        "std_distance": float(np.std(distances)),
        "min_distance": float(np.min(distances)),
        "max_distance": float(np.max(distances)),
        "mean_param_variance": float(np.mean(param_variances)),
        "per_param_variance": param_variances.tolist(),
    }


# ============================================================================
# Solution Degeneracy Analysis
# ============================================================================

def analyze_solution_degeneracy(
    structures: np.ndarray,
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
    mse_threshold: float = 0.001,
) -> Dict:
    """Analyze the degeneracy (non-uniqueness) of inverse photonic design.

    For a given target spectrum, examines how many structurally distinct
    solutions achieve the same spectral accuracy, quantifying the ill-posedness
    of the inverse problem.

    Args:
        structures: Generated structures, shape (n_samples, structure_dim).
        target_spectrum: Target reflectance, shape (n_wavelengths,).
        wavelengths: Wavelength array.
        mse_threshold: MSE threshold for "valid" solutions.

    Returns:
        Dict with degeneracy analysis results.
    """
    n_samples = structures.shape[0]

    # Compute spectral error for each sample
    thicknesses, indices = denormalize_structure(structures, n_layers, d_min, d_max, n_min, n_max)
    target_batch = np.tile(target_spectrum, (n_samples, 1))
    computed = compute_spectrum_batch(thicknesses, indices, wavelengths)
    mse_per_sample = np.mean((computed - target_batch) ** 2, axis=1)

    # Filter to valid solutions
    valid_mask = mse_per_sample < mse_threshold
    valid_structures = structures[valid_mask]
    valid_mse = mse_per_sample[valid_mask]
    n_valid = int(np.sum(valid_mask))

    result = {
        "n_total": n_samples,
        "n_valid": n_valid,
        "valid_fraction": n_valid / n_samples if n_samples > 0 else 0,
        "mse_threshold": mse_threshold,
        "mse_distribution": {
            "mean": float(np.mean(mse_per_sample)),
            "median": float(np.median(mse_per_sample)),
            "min": float(np.min(mse_per_sample)),
            "std": float(np.std(mse_per_sample)),
        }
    }

    if n_valid >= 2:
        # Diversity among valid solutions
        result["diversity"] = solution_diversity_metrics(valid_structures)

        # Cluster analysis — identify structurally distinct solution families
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import NearestNeighbors
        scaler = StandardScaler()
        valid_scaled = scaler.fit_transform(valid_structures)

        # Adaptive DBSCAN: use k-NN distance knee to set eps
        k = min(5, n_valid - 1)
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(valid_scaled)
        distances, _ = nn.kneighbors(valid_scaled)
        kth_distances = np.sort(distances[:, -1])
        # Use the median k-th neighbor distance as eps
        adaptive_eps = float(np.median(kth_distances)) * 1.5
        adaptive_eps = max(adaptive_eps, 0.3)  # minimum floor

        clustering = DBSCAN(eps=adaptive_eps, min_samples=max(3, n_valid // 50)).fit(valid_scaled)
        labels = clustering.labels_
        n_clusters = len(set(labels) - {-1})

        result["n_clusters"] = n_clusters
        result["cluster_labels"] = labels.tolist()

        # PCA analysis of the solution manifold
        if n_valid >= 3:
            pca = PCA(n_components=min(3, valid_structures.shape[1]))
            pca_coords = pca.fit_transform(valid_structures)
            result["pca_explained_variance"] = pca.explained_variance_ratio_.tolist()
            result["pca_coords"] = pca_coords

        # Identify most diverse pair
        if n_valid >= 2:
            dist_matrix = squareform(pdist(valid_structures))
            i, j = np.unravel_index(dist_matrix.argmax(), dist_matrix.shape)
            result["most_diverse_pair"] = {
                "indices": (int(i), int(j)),
                "distance": float(dist_matrix[i, j]),
                "mse_i": float(valid_mse[i]),
                "mse_j": float(valid_mse[j]),
            }

    return result


# ============================================================================
# Comprehensive Model Evaluation
# ============================================================================

def evaluate_model(
    model,
    test_spectra: np.ndarray,
    wavelengths: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
    n_samples_per_spectrum: int = 50,
    n_test_spectra: int = 100,
    device: str = "cuda",
    model_name: str = "model",
    train_spectra: np.ndarray = None,
    train_structures: np.ndarray = None,
) -> Dict:
    """Run comprehensive evaluation on a trained generative model.

    Args:
        model: Trained model with .generate() method.
        test_spectra: Test set spectra, shape (n_test, n_wavelengths).
        wavelengths: Wavelength array.
        n_samples_per_spectrum: How many structures to generate per target.
        n_test_spectra: Number of test spectra to evaluate.
        device: Compute device.
        model_name: Name for logging.
        train_spectra: Training spectra for building reference posteriors (optional).
        train_structures: Training structures for building reference posteriors (optional).

    Returns:
        Dict with comprehensive evaluation results.
    """
    import time
    import torch

    was_training = model.training
    model.eval()
    model.to(device)

    n_test = min(n_test_spectra, len(test_spectra))
    test_subset = test_spectra[:n_test]

    # Pre-compute reference posterior from training data if available
    # For each test spectrum, find training structures with similar spectra
    has_reference = (train_spectra is not None and train_structures is not None)

    all_mean_mse = []
    all_best_mse = []
    all_diversity = []
    all_valid_frac = []
    all_correlations = []
    all_mmd = []
    all_coverage = []
    all_precision = []
    degeneracy_results = []

    start_time = time.time()

    for i in range(n_test):
        target = test_subset[i]
        target_tensor = torch.tensor(target, dtype=torch.float32, device=device)

        # Generate structures
        generated = model.generate(target_tensor, n_samples=n_samples_per_spectrum)
        generated_np = generated.cpu().numpy()

        # Spectral accuracy
        target_batch = np.tile(target, (n_samples_per_spectrum, 1))
        mse_result = spectral_mse(
            generated_np, target_batch, wavelengths, n_layers,
            d_min, d_max, n_min, n_max
        )
        all_mean_mse.append(mse_result["mean_mse"])
        all_best_mse.append(float(np.min(mse_result["mse_per_sample"])))

        # Correlation
        corr = spectral_correlation(mse_result["computed_spectra"], target_batch)
        all_correlations.append(np.mean(corr))

        # Diversity
        div = solution_diversity_metrics(generated_np)
        all_diversity.append(div["mean_distance"])

        # Physical validity
        validity = check_physical_constraints(
            generated_np, n_layers, d_min, d_max, n_min, n_max
        )
        all_valid_frac.append(validity["all_valid_frac"])

        # MMD and Coverage/Precision against reference posterior
        if has_reference and n_samples_per_spectrum >= 10:
            # Find training structures whose spectra are close to this target
            # (these form the empirical reference posterior)
            spec_diffs = np.mean((train_spectra - target[None, :]) ** 2, axis=1)
            ref_mask = spec_diffs < 0.01  # within 1% MSE of target

            if np.sum(ref_mask) >= 10:
                ref_idx = np.where(ref_mask)[0]
            else:
                # Fallback: take the 50 nearest spectra by MSE
                ref_idx = np.argsort(spec_diffs)[:50]

            ref_structures = train_structures[ref_idx]
            # Subsample if too many to keep computation tractable
            if len(ref_structures) > 200:
                rng = np.random.default_rng(i)
                ref_structures = ref_structures[rng.choice(len(ref_structures), 200, replace=False)]

            valid_gen = generated_np[validity["all_valid"]]
            if len(valid_gen) >= 5 and len(ref_structures) >= 5:
                mmd_val = maximum_mean_discrepancy(valid_gen, ref_structures)
                all_mmd.append(mmd_val)

                cp = coverage_and_precision(valid_gen, ref_structures,
                                            k=min(5, len(ref_structures) - 1))
                all_coverage.append(cp["coverage"])
                all_precision.append(cp["precision"])

        # Degeneracy analysis (for a subset)
        if i < 10:
            deg = analyze_solution_degeneracy(
                generated_np, target, wavelengths, n_layers,
                d_min, d_max, n_min, n_max
            )
            degeneracy_results.append(deg)

    elapsed = time.time() - start_time

    if was_training:
        model.train()

    return {
        "model_name": model_name,
        "n_test_spectra": n_test,
        "n_samples_per_spectrum": n_samples_per_spectrum,
        "spectral_accuracy": {
            "mean_mse": float(np.mean(all_mean_mse)),
            "median_mse": float(np.median(all_mean_mse)),
            "std_mse": float(np.std(all_mean_mse)),
            "best_of_n_mse": float(np.mean(all_best_mse)),
            "best_of_n_std": float(np.std(all_best_mse)),
            "best_of_n_ci95": float(1.96 * np.std(all_best_mse) / np.sqrt(len(all_best_mse))),
            "mean_correlation": float(np.mean(all_correlations)),
        },
        "diversity": {
            "mean_pairwise_distance": float(np.mean(all_diversity)),
            "std_pairwise_distance": float(np.std(all_diversity)),
            "mean_mmd": float(np.mean(all_mmd)) if all_mmd else 0.0,
            "std_mmd": float(np.std(all_mmd)) if all_mmd else 0.0,
            "mean_coverage": float(np.mean(all_coverage)) if all_coverage else 0.0,
            "mean_precision": float(np.mean(all_precision)) if all_precision else 0.0,
        },
        "physical_validity": {
            "mean_valid_fraction": float(np.mean(all_valid_frac)),
        },
        "degeneracy_analysis": degeneracy_results,
        "total_time": elapsed,
        "time_per_spectrum": elapsed / n_test,
    }
