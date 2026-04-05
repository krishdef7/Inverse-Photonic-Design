"""
Publication-quality visualization for inverse photonic design.

Generates figures suitable for a research report / conference submission.
Uses matplotlib with a consistent style and LaTeX-ready formatting.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Optional, Tuple
from pathlib import Path

# Publication style
plt.rcParams.update({
    "font.size": 11,
    "font.family": "serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Color palette (colorblind-friendly)
COLORS = {
    "cvae": "#0077BB",
    "cnf": "#EE7733",
    "diffusion": "#009988",
    "tandem": "#882255",
    "lbfgs": "#CC3311",
    "de": "#EE3377",
    "target": "#000000",
    "generated": "#0077BB",
}


def plot_spectrum_comparison(
    target_spectrum: np.ndarray,
    generated_spectra: np.ndarray,
    wavelengths: np.ndarray,
    title: str = "Spectrum Reconstruction",
    save_path: Optional[str] = None,
    n_show: int = 10,
) -> plt.Figure:
    """Plot target vs generated spectra.

    Shows the target spectrum with multiple generated reconstructions
    overlaid to visualize accuracy and diversity.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    # Plot generated samples
    n_plot = min(n_show, len(generated_spectra))
    for i in range(n_plot):
        alpha = 0.3 if n_plot > 5 else 0.5
        label = "Generated" if i == 0 else None
        ax.plot(wavelengths, generated_spectra[i], color=COLORS["generated"],
                alpha=alpha, linewidth=0.8, label=label)

    # Plot target (on top)
    ax.plot(wavelengths, target_spectrum, color=COLORS["target"],
            linewidth=2.5, linestyle="--", label="Target", zorder=10)

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.set_ylim(-0.05, 1.05)

    if save_path:
        fig.savefig(save_path)
    return fig


def plot_model_comparison(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Compare all models on key metrics.

    Creates a multi-panel figure showing spectral accuracy (best-of-N for fair
    comparison with baselines), diversity, MMD, and physical validity.
    """
    models = list(results.keys())
    n_models = len(models)

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))

    # Metric extraction — use best_of_n_mse for fair comparison
    best_mse_vals = [results[m]["spectral_accuracy"].get("best_of_n_mse",
                     results[m]["spectral_accuracy"]["mean_mse"]) for m in models]
    mean_mse_vals = [results[m]["spectral_accuracy"]["mean_mse"] for m in models]
    div_vals = [results[m]["diversity"]["mean_pairwise_distance"] for m in models]
    valid_vals = [results[m]["physical_validity"]["mean_valid_fraction"] for m in models]

    color_list = [COLORS.get(m.lower(), "#666666") for m in models]

    # Panel 1: Best-of-N Spectral MSE (lower is better) — fair comparison
    bars1 = axes[0].bar(models, best_mse_vals, color=color_list, alpha=0.8,
                        edgecolor="black", linewidth=0.5)
    axes[0].set_ylabel("Best-of-N Spectral MSE")
    axes[0].set_title("Spectral Accuracy (Fair)")
    axes[0].set_yscale("log")

    # Panel 2: Mean MSE (shows average quality across all samples)
    bars2 = axes[1].bar(models, mean_mse_vals, color=color_list, alpha=0.8,
                        edgecolor="black", linewidth=0.5)
    axes[1].set_ylabel("Mean Spectral MSE")
    axes[1].set_title("Average Sample Quality")
    axes[1].set_yscale("log")

    # Panel 3: Diversity (higher is more diverse)
    bars3 = axes[2].bar(models, div_vals, color=color_list, alpha=0.8,
                        edgecolor="black", linewidth=0.5)
    axes[2].set_ylabel("Mean Pairwise Distance")
    axes[2].set_title("Solution Diversity")

    # Panel 4: Physical Validity (higher is better)
    bars4 = axes[3].bar(models, valid_vals, color=color_list, alpha=0.8,
                        edgecolor="black", linewidth=0.5)
    axes[3].set_ylabel("Valid Fraction")
    axes[3].set_title("Physical Validity")
    axes[3].set_ylim(0, 1.05)

    for ax in axes:
        ax.tick_params(axis='x', rotation=30)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path)
    return fig


def plot_training_curves(
    train_losses: Dict[str, List[float]],
    val_losses: Dict[str, List[float]],
    model_name: str = "",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot training and validation loss curves."""
    n_metrics = len(train_losses)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 4))

    if n_metrics == 1:
        axes = [axes]

    for ax, key in zip(axes, train_losses.keys()):
        ax.plot(train_losses[key], label="Train", linewidth=1.5)
        if key in val_losses:
            ax.plot(val_losses[key], label="Val", linewidth=1.5, linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(key.replace("_", " ").title())
        ax.set_title(f"{model_name} — {key}")
        ax.legend()
        ax.set_yscale("log")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_latent_space(
    z_coords: np.ndarray,
    labels: Optional[np.ndarray] = None,
    title: str = "Latent Space",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize the latent space (2D projection via t-SNE or PCA)."""
    from sklearn.manifold import TSNE

    if z_coords.shape[1] > 2:
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        z_2d = tsne.fit_transform(z_coords[:2000])  # Limit for speed
    else:
        z_2d = z_coords[:2000]

    fig, ax = plt.subplots(figsize=(7, 6))

    if labels is not None:
        scatter = ax.scatter(z_2d[:, 0], z_2d[:, 1], c=labels[:2000],
                             cmap="viridis", s=5, alpha=0.6)
        plt.colorbar(scatter, ax=ax, label="Spectrum Feature")
    else:
        ax.scatter(z_2d[:, 0], z_2d[:, 1], s=5, alpha=0.4, c=COLORS["generated"])

    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.set_title(title)

    if save_path:
        fig.savefig(save_path)
    return fig


def plot_solution_degeneracy(
    structures: np.ndarray,
    mse_values: np.ndarray,
    pca_coords: Optional[np.ndarray] = None,
    title: str = "Solution Degeneracy",
    save_path: Optional[str] = None,
    mse_threshold: float = 0.01,
) -> plt.Figure:
    """Visualize the solution manifold for a single target spectrum.

    Shows that multiple structurally different solutions achieve
    similar spectral accuracy — the key insight of the project.
    """
    fig = plt.figure(figsize=(14, 5))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1])

    # Panel 1: MSE distribution
    ax1 = fig.add_subplot(gs[0])
    ax1.hist(mse_values, bins=50, color=COLORS["generated"], alpha=0.7, edgecolor="black", linewidth=0.3)
    ax1.axvline(x=mse_threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({mse_threshold})")
    ax1.set_xlabel("Spectral MSE")
    ax1.set_ylabel("Count")
    ax1.set_title("MSE Distribution")
    ax1.legend()
    ax1.set_yscale("log")

    # Panel 2: PCA of valid solutions
    ax2 = fig.add_subplot(gs[1])
    if pca_coords is not None and len(pca_coords) > 1:
        if pca_coords.shape[1] >= 2:
            # pca_coords is already filtered to valid solutions; color by their MSE
            valid_mask = mse_values < mse_threshold
            valid_mse = mse_values[valid_mask]
            # Ensure color array matches coordinate array length
            n_plot = min(len(pca_coords), len(valid_mse))
            if n_plot > 1:
                scatter = ax2.scatter(
                    pca_coords[:n_plot, 0], pca_coords[:n_plot, 1],
                    c=valid_mse[:n_plot],
                    cmap="viridis_r", s=20, alpha=0.7
                )
                plt.colorbar(scatter, ax=ax2, label="MSE")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")
    ax2.set_title("Solution Manifold (PCA)")

    # Panel 3: Parameter variation
    ax3 = fig.add_subplot(gs[2])
    valid_mask = mse_values < mse_threshold
    valid_structs = structures[valid_mask]
    if len(valid_structs) > 0:
        param_std = np.std(valid_structs, axis=0)
        n_params = len(param_std)
        n_layers = n_params // 2
        x_pos = np.arange(n_params)
        labels = [f"d{i+1}" for i in range(n_layers)] + [f"n{i+1}" for i in range(n_layers)]
        colors = [COLORS["cvae"]] * n_layers + [COLORS["cnf"]] * n_layers
        ax3.bar(x_pos, param_std, color=colors, alpha=0.8, edgecolor="black", linewidth=0.3)
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(labels, rotation=45)
        ax3.set_ylabel("Std. Dev. (normalized)")
        ax3.set_title("Parameter Variation")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig


def plot_bragg_mirror_validation(
    wavelengths: np.ndarray,
    computed_R: np.ndarray,
    theoretical_peak_R: float,
    n_pairs: int,
    lambda_center: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot TMM validation against Bragg mirror analytical solution."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(wavelengths, computed_R, color=COLORS["generated"], linewidth=2,
            label="TMM Computed")
    ax.axhline(y=theoretical_peak_R, color=COLORS["target"], linestyle="--",
               linewidth=1.5, label=f"Theoretical Peak R = {theoretical_peak_R:.4f}")
    ax.axvline(x=lambda_center, color="gray", linestyle=":", alpha=0.5,
               label=f"Design λ = {lambda_center} nm")

    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title(f"Bragg Mirror Validation ({n_pairs} pairs)")
    ax.legend()
    ax.set_xlim(wavelengths[0], wavelengths[-1])
    ax.set_ylim(-0.05, 1.05)

    if save_path:
        fig.savefig(save_path)
    return fig


def plot_most_diverse_pair(
    spectrum1: np.ndarray,
    spectrum2: np.ndarray,
    target_spectrum: np.ndarray,
    wavelengths: np.ndarray,
    structure1: np.ndarray,
    structure2: np.ndarray,
    n_layers: int,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize the most structurally diverse pair of valid solutions.

    This is the "money plot" — shows that radically different structures
    can produce nearly identical spectra.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Spectra comparison
    ax = axes[0]
    ax.plot(wavelengths, target_spectrum, "k--", linewidth=2, label="Target")
    ax.plot(wavelengths, spectrum1, color=COLORS["cvae"], linewidth=1.5, label="Solution A")
    ax.plot(wavelengths, spectrum2, color=COLORS["cnf"], linewidth=1.5, label="Solution B")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_title("Nearly Identical Spectra")
    ax.legend()

    # Panel 2: Structure A
    ax = axes[1]
    x = np.arange(n_layers)
    d1 = structure1[:n_layers]
    n1 = structure1[n_layers:]
    ax.bar(x - 0.15, d1, 0.3, color=COLORS["cvae"], alpha=0.8, label="Thickness")
    ax2 = ax.twinx()
    ax2.bar(x + 0.15, n1, 0.3, color=COLORS["cnf"], alpha=0.8, label="Ref. Index")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Thickness (norm.)")
    ax2.set_ylabel("Ref. Index (norm.)")
    ax.set_title("Solution A — Structure")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i+1}" for i in range(n_layers)])

    # Panel 3: Structure B
    ax = axes[2]
    d2 = structure2[:n_layers]
    n2 = structure2[n_layers:]
    ax.bar(x - 0.15, d2, 0.3, color=COLORS["cvae"], alpha=0.8, label="Thickness")
    ax2 = ax.twinx()
    ax2.bar(x + 0.15, n2, 0.3, color=COLORS["cnf"], alpha=0.8, label="Ref. Index")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Thickness (norm.)")
    ax2.set_ylabel("Ref. Index (norm.)")
    ax.set_title("Solution B — Structure")
    ax.set_xticks(x)
    ax.set_xticklabels([f"L{i+1}" for i in range(n_layers)])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path)
    return fig
