"""
Full pipeline: dataset → train all models → baselines → evaluate → figures.

This is the main entry point for reproducing all results.

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --skip-training   # evaluation only
    python scripts/run_pipeline.py --cpu              # CPU-only mode
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

from src.physics.tmm import (
    MultilayerStack, build_bragg_mirror, transfer_matrix_method,
    bragg_mirror_peak_reflectance, build_antireflection_coating,
    compute_spectrum_batch,
)
from src.data.generator import (
    generate_dataset, create_data_loaders, save_dataset, load_dataset,
    denormalize_structure,
)
from src.models.cvae import ConditionalVAE
from src.models.cnf import ConditionalNormalizingFlow
from src.models.diffusion import ConditionalDiffusionModel
from src.models.tandem import TandemNetwork
from src.baselines.optimization import run_all_baselines
from src.baselines.refinement import refine_batch
from src.evaluation.metrics import (
    evaluate_model, spectral_mse, analyze_solution_degeneracy,
    check_physical_constraints, solution_diversity_metrics,
)
from src.visualization.plots import (
    plot_spectrum_comparison, plot_model_comparison, plot_training_curves,
    plot_bragg_mirror_validation, plot_solution_degeneracy, plot_most_diverse_pair,
    plot_latent_space,
)
from scripts.train import load_config, setup_model, TRAINERS


def run_tmm_validation(cfg, fig_dir):
    """Step 1: Validate TMM against analytical solutions."""
    print("\n" + "="*60)
    print("STEP 1: TMM PHYSICS VALIDATION")
    print("="*60 + "\n")

    wavelengths = np.linspace(350, 850, 500)

    # Bragg mirror validation
    for n_pairs in [5, 7, 10]:
        n_H, n_L = 2.4, 1.46
        lambda_c = 550.0

        stack = build_bragg_mirror(n_H, n_L, n_pairs, lambda_c)
        result = transfer_matrix_method(stack, wavelengths)
        theoretical_R = bragg_mirror_peak_reflectance(n_H, n_L, n_pairs)
        computed_peak = result["R"][np.argmin(np.abs(wavelengths - lambda_c))]

        print(f"Bragg Mirror ({n_pairs} pairs): "
              f"Computed R = {computed_peak:.6f}, "
              f"Theoretical R = {theoretical_R:.6f}, "
              f"Error = {abs(computed_peak - theoretical_R):.2e}")

        fig = plot_bragg_mirror_validation(
            wavelengths, result["R"], theoretical_R, n_pairs, lambda_c,
            save_path=str(fig_dir / f"bragg_{n_pairs}pairs.png")
        )
        plt.close(fig)

    # AR coating validation
    n_sub = 1.52
    n_film = np.sqrt(n_sub)
    lambda_c = 550.0
    stack = build_antireflection_coating(n_film, n_sub, lambda_c)
    result = transfer_matrix_method(stack, wavelengths)
    min_R = np.min(result["R"])
    print(f"AR Coating: Min R = {min_R:.2e} (should be ~0)")

    # Energy conservation
    rng = np.random.default_rng(42)
    max_violation = 0
    for _ in range(100):
        n_l = rng.integers(1, 8)
        d = rng.uniform(20, 300, n_l)
        n = rng.uniform(1.2, 3.0, n_l)
        stack_ = MultilayerStack(thicknesses=d, refractive_indices=n)
        res = transfer_matrix_method(stack_, wavelengths)
        violation = np.max(np.abs(res["R"] + res["T"] - 1.0))
        max_violation = max(max_violation, violation)
    print(f"Energy conservation: max |R+T-1| = {max_violation:.2e}")

    print("✓ TMM validation complete\n")


def generate_data(cfg, data_dir):
    """Step 2: Generate training dataset."""
    print("\n" + "="*60)
    print("STEP 2: DATASET GENERATION")
    print("="*60 + "\n")

    wavelengths = np.linspace(
        cfg["physics"]["wavelength_min"],
        cfg["physics"]["wavelength_max"],
        cfg["physics"]["n_wavelengths"],
    )

    if (data_dir / "spectra.npy").exists():
        print("Loading existing dataset...")
        dataset, metadata = load_dataset(data_dir)
    else:
        dataset, metadata = generate_dataset(
            n_samples=cfg["dataset"]["n_samples"],
            n_layers=cfg["physics"]["n_layers"],
            wavelengths=wavelengths,
            d_min=cfg["physics"]["d_min"],
            d_max=cfg["physics"]["d_max"],
            n_min=cfg["physics"]["n_min"],
            n_max=cfg["physics"]["n_max"],
            seed=cfg["dataset"]["seed"],
        )
        save_dataset(dataset, metadata, data_dir)

    print(f"Dataset: {len(dataset)} samples, "
          f"spectrum_dim={dataset.spectrum_dim}, "
          f"structure_dim={dataset.structure_dim}")
    print("✓ Dataset ready\n")
    return dataset, metadata


def train_all_models(cfg, dataset, data_dir, output_dir):
    """Step 3: Train all three generative models."""
    print("\n" + "="*60)
    print("STEP 3: MODEL TRAINING")
    print("="*60 + "\n")

    train_loader, val_loader, test_loader = create_data_loaders(
        dataset,
        train_frac=cfg["dataset"]["train_frac"],
        val_frac=cfg["dataset"]["val_frac"],
        batch_size=cfg["training"]["batch_size"],
        seed=cfg["training"]["seed"],
    )

    histories = {}

    for model_name in ["tandem", "cvae", "cnf", "diffusion"]:
        save_dir = output_dir / model_name
        save_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'─'*40}")
        print(f"Training {model_name.upper()}")
        print(f"{'─'*40}")

        model = setup_model(
            model_name, cfg,
            spectrum_dim=dataset.spectrum_dim,
            structure_dim=dataset.structure_dim,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters: {n_params:,}")

        start = time.time()
        train_h, val_h = TRAINERS[model_name](model, train_loader, val_loader, cfg, save_dir)
        elapsed = time.time() - start

        histories[model_name] = {"train": train_h, "val": val_h, "time": elapsed}

        # Save curves
        fig = plot_training_curves(train_h, val_h, model_name=model_name.upper(),
                                    save_path=str(save_dir / "training_curves.png"))
        plt.close(fig)

        print(f"✓ {model_name.upper()} trained in {elapsed:.1f}s")

    return histories, train_loader, val_loader, test_loader


def run_evaluation(cfg, dataset, metadata, test_loader, output_dir, fig_dir):
    """Step 4: Comprehensive evaluation of all models + baselines."""
    print("\n" + "="*60)
    print("STEP 4: EVALUATION")
    print("="*60 + "\n")

    device = cfg["training"]["device"]
    wavelengths = np.array(metadata["wavelengths"])
    n_layers = cfg["physics"]["n_layers"]
    d_min, d_max = cfg["physics"]["d_min"], cfg["physics"]["d_max"]
    n_min, n_max = cfg["physics"]["n_min"], cfg["physics"]["n_max"]

    # Collect test spectra
    test_spectra = []
    test_structures = []
    for spec, struct in test_loader:
        test_spectra.append(spec.numpy())
        test_structures.append(struct.numpy())
    test_spectra = np.concatenate(test_spectra, axis=0)
    test_structures = np.concatenate(test_structures, axis=0)

    # Collect training data for reference posteriors (used by MMD)
    train_spectra = dataset.spectra.numpy()
    train_structures = dataset.structures.numpy()

    all_results = {}

    # Evaluate generative models
    for model_name in ["tandem", "cvae", "cnf", "diffusion"]:
        print(f"\nEvaluating {model_name.upper()}...")
        model = setup_model(
            model_name, cfg,
            spectrum_dim=dataset.spectrum_dim,
            structure_dim=dataset.structure_dim,
        )
        ckpt_path = output_dir / model_name / "best_model.pt"
        if ckpt_path.exists():
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        else:
            print(f"  ⚠ No checkpoint found for {model_name}, skipping")
            continue

        results = evaluate_model(
            model, test_spectra, wavelengths, n_layers,
            d_min, d_max, n_min, n_max,
            n_samples_per_spectrum=cfg["evaluation"]["n_samples_per_spectrum"],
            n_test_spectra=min(cfg["evaluation"]["n_test_spectra"], len(test_spectra)),
            device=device,
            model_name=model_name.upper(),
            train_spectra=train_spectra,
            train_structures=train_structures,
        )
        all_results[model_name.upper()] = results

        dv = results["diversity"]
        print(f"  MSE: {results['spectral_accuracy']['mean_mse']:.6f} | "
              f"Corr: {results['spectral_accuracy']['mean_correlation']:.4f} | "
              f"Valid: {results['physical_validity']['mean_valid_fraction']:.2%} | "
              f"MMD: {dv['mean_mmd']:.4f} | "
              f"Cov: {dv['mean_coverage']:.3f} | "
              f"Prec: {dv['mean_precision']:.3f}")

        # Generate example spectra for visualization (multiple examples to avoid bias)
        for example_idx in [0, len(test_spectra)//4, len(test_spectra)//2]:
            if example_idx >= len(test_spectra):
                continue
            target = test_spectra[example_idx]
            target_tensor = torch.tensor(target, dtype=torch.float32, device=device)
            generated = model.generate(target_tensor, n_samples=50).cpu().numpy()
            thick, idx = denormalize_structure(generated, n_layers, d_min, d_max, n_min, n_max)
            computed = compute_spectrum_batch(thick, idx, wavelengths)

            fig = plot_spectrum_comparison(
                target, computed, wavelengths,
                title=f"{model_name.upper()} — Spectrum Reconstruction (example {example_idx})",
                save_path=str(fig_dir / f"spectrum_{model_name}_ex{example_idx}.png"),
            )
            plt.close(fig)

    # ── Post-hoc L-BFGS refinement (ML + optimization hybrid) ──
    if cfg.get("refinement", {}).get("enabled", False):
        print("\nRunning post-hoc L-BFGS refinement on ML-generated structures...")
        n_refine_test = min(50, len(test_spectra))
        max_iter = cfg["refinement"].get("n_lbfgs_steps", 50)

        for model_name in ["tandem", "cvae", "cnf", "diffusion"]:
            ckpt_path = output_dir / model_name / "best_model.pt"
            if not ckpt_path.exists():
                continue

            model_r = setup_model(model_name, cfg,
                                  spectrum_dim=dataset.spectrum_dim,
                                  structure_dim=dataset.structure_dim)
            model_r.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            model_r.to(device)
            model_r.eval()

            refined_mses = []
            initial_mses = []
            refine_start = time.time()

            for i in range(n_refine_test):
                target = test_spectra[i]
                target_tensor = torch.tensor(target, dtype=torch.float32, device=device)

                with torch.no_grad():
                    generated = model_r.generate(target_tensor, n_samples=20).cpu().numpy()

                result = refine_batch(
                    generated, target, wavelengths, n_layers,
                    d_min, d_max, n_min, n_max,
                    max_iter=max_iter, top_k=10,
                )
                refined_mses.append(result["best_refined_mse"])
                initial_mses.append(result["best_initial_mse"])

            refine_elapsed = time.time() - refine_start
            refined_key = f"{model_name.upper()}+REF"
            all_results[refined_key] = {
                "spectral_accuracy": {
                    "mean_mse": float(np.mean(refined_mses)),
                    "median_mse": float(np.median(refined_mses)),
                    "std_mse": float(np.std(refined_mses)),
                    "best_of_n_mse": float(np.mean(refined_mses)),
                    "mean_correlation": 0.0,
                },
                "diversity": {
                    "mean_pairwise_distance": all_results.get(model_name.upper(), {}).get(
                        "diversity", {}).get("mean_pairwise_distance", 0),
                    "mean_mmd": 0.0, "mean_coverage": 0.0, "mean_precision": 0.0,
                },
                "physical_validity": {"mean_valid_fraction": 1.0},
                "total_time": refine_elapsed,
                "n_test_spectra": n_refine_test,
            }

            improvement = np.mean(initial_mses) / max(np.mean(refined_mses), 1e-15)
            print(f"  {model_name.upper()}+REF: "
                  f"Before={np.mean(initial_mses):.4e} → After={np.mean(refined_mses):.4e} "
                  f"({improvement:.0f}× improvement, {refine_elapsed:.1f}s)")

    # Run classical baselines on the SAME test spectra as ML models (fair comparison)
    print("\nRunning classical baselines...")
    # Use same n_test for baselines (capped at 50 for speed — baselines are slow)
    n_baseline_test = min(50, len(test_spectra))
    baseline_mse = {"L-BFGS": [], "DE": []}
    baseline_time = {"L-BFGS": 0, "DE": 0}

    for i in range(n_baseline_test):
        target = test_spectra[i]
        bl_results = run_all_baselines(
            target, wavelengths, n_layers,
            d_min=d_min, d_max=d_max, n_min=n_min, n_max=n_max,
        )
        baseline_mse["L-BFGS"].append(bl_results["lbfgs"]["best"]["loss"])
        baseline_mse["DE"].append(bl_results["de"]["best"]["loss"])
        baseline_time["L-BFGS"] += bl_results["lbfgs"]["elapsed_time"]
        baseline_time["DE"] += bl_results["de"]["elapsed_time"]

    for method in ["L-BFGS", "DE"]:
        # Baselines report best-of-N by construction (multi-restart / population)
        # This is comparable to best_of_n_mse from the ML models
        all_results[method] = {
            "spectral_accuracy": {
                "mean_mse": float(np.mean(baseline_mse[method])),
                "median_mse": float(np.median(baseline_mse[method])),
                "std_mse": float(np.std(baseline_mse[method])),
                "best_of_n_mse": float(np.mean(baseline_mse[method])),
                "mean_correlation": 0.0,  # single-solution baselines
            },
            "diversity": {
                "mean_pairwise_distance": 0.0,
                "mean_mmd": 0.0,
            },
            "physical_validity": {"mean_valid_fraction": 1.0},
            "total_time": baseline_time[method],
            "n_test_spectra": n_baseline_test,
        }
        print(f"  {method}: Best-of-N MSE = {np.mean(baseline_mse[method]):.6f}, "
              f"Time = {baseline_time[method]:.1f}s")

    # Print fair comparison table
    print("\n" + "─" * 95)
    print(f"{'Model':<12} {'Best-of-N MSE':>14} {'Mean MSE':>12} {'Diversity':>10} "
          f"{'MMD':>8} {'Cov':>6} {'Valid%':>8} {'Time(s)':>8}")
    print("─" * 95)
    for name, res in all_results.items():
        sa = res["spectral_accuracy"]
        dv = res["diversity"]
        pv = res["physical_validity"]
        tt = res.get("total_time", 0)
        best = sa.get("best_of_n_mse", sa["mean_mse"])
        mmd = dv.get("mean_mmd", 0)
        cov = dv.get("mean_coverage", 0)
        print(f"{name:<12} {best:>14.6e} {sa['mean_mse']:>12.6e} "
              f"{dv['mean_pairwise_distance']:>10.4f} "
              f"{mmd:>8.4f} {cov:>6.3f} "
              f"{pv['mean_valid_fraction']:>7.1%} {tt:>8.1f}")
    print("─" * 95)

    # Model comparison figure
    fig = plot_model_comparison(all_results, save_path=str(fig_dir / "model_comparison.png"))
    plt.close(fig)

    # Save results (both summary JSON and per-model details)
    results_dir = output_dir / "results"
    results_dir.mkdir(exist_ok=True)
    serializable_results = {}
    for k, v in all_results.items():
        sr = {}
        for k2, v2 in v.items():
            if isinstance(v2, dict):
                sr[k2] = {k3: float(v3) if isinstance(v3, (np.floating, float)) else v3
                          for k3, v3 in v2.items() if not isinstance(v3, (np.ndarray, list)) or k3 != "degeneracy_analysis"}
            elif isinstance(v2, (int, float, str)):
                sr[k2] = v2
        serializable_results[k] = sr

    with open(output_dir / "evaluation_results.json", "w") as f:
        json.dump(serializable_results, f, indent=2, default=str)

    # Also save per-model detailed results
    for name, res in serializable_results.items():
        with open(results_dir / f"{name.lower()}_results.json", "w") as f:
            json.dump(res, f, indent=2, default=str)

    print(f"\n✓ Evaluation complete (results saved to {results_dir}/)")
    return all_results


def run_degeneracy_analysis(cfg, dataset, metadata, output_dir, fig_dir):
    """Step 5: Deep analysis of solution degeneracy."""
    print("\n" + "="*60)
    print("STEP 5: SOLUTION DEGENERACY ANALYSIS")
    print("="*60 + "\n")

    device = cfg["training"]["device"]
    wavelengths = np.array(metadata["wavelengths"])
    n_layers = cfg["physics"]["n_layers"]
    d_min, d_max = cfg["physics"]["d_min"], cfg["physics"]["d_max"]
    n_min, n_max = cfg["physics"]["n_min"], cfg["physics"]["n_max"]

    # All test spectra for sub-analyses (best-of-N, guidance sweep, degeneracy)
    test_spectra = dataset.spectra.numpy()

    # Use the best model for degeneracy analysis
    best_model_name = "diffusion"
    model = setup_model(
        best_model_name, cfg,
        spectrum_dim=dataset.spectrum_dim,
        structure_dim=dataset.structure_dim,
    )
    ckpt = output_dir / best_model_name / "best_model.pt"
    if not ckpt.exists():
        print("No trained model found, skipping degeneracy analysis")
        return

    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # ── Latent space visualization (cVAE only) ──
    cvae_ckpt = output_dir / "cvae" / "best_model.pt"
    if cvae_ckpt.exists():
        print("Generating latent space visualization (cVAE)...")
        cvae = setup_model("cvae", cfg,
                           spectrum_dim=dataset.spectrum_dim,
                           structure_dim=dataset.structure_dim)
        cvae.load_state_dict(torch.load(cvae_ckpt, map_location=device, weights_only=True))
        cvae.to(device)
        cvae.eval()

        # Encode a subset of the training data
        all_spectra = dataset.spectra[:3000].to(device)
        all_structs = dataset.structures[:3000].to(device)
        with torch.no_grad():
            mu, log_var = cvae.encode(all_structs, all_spectra)
            z_np = mu.cpu().numpy()

        # Color by total optical thickness (sum of normalized thicknesses)
        structs_np = all_structs.cpu().numpy()
        total_optical_thickness = structs_np[:, :n_layers].sum(axis=1)

        fig = plot_latent_space(
            z_np, labels=total_optical_thickness,
            title="cVAE Latent Space (colored by total optical thickness)",
            save_path=str(fig_dir / "latent_space_cvae.png"),
        )
        plt.close(fig)

        # Also color by dominant refractive index
        dominant_index = structs_np[:, n_layers:].max(axis=1)
        fig = plot_latent_space(
            z_np, labels=dominant_index,
            title="cVAE Latent Space (colored by dominant refractive index)",
            save_path=str(fig_dir / "latent_space_cvae_nindex.png"),
        )
        plt.close(fig)

        # ── Posterior collapse diagnosis ──
        # Compute KL per latent dimension — the key diagnostic for cVAE health
        print("Running posterior collapse diagnosis...")
        free_bits_val = cfg["cvae"].get("free_bits", 0.0)
        with torch.no_grad():
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp()).mean(dim=0)
            kl_np = kl_per_dim.cpu().numpy()

        # When using free bits, "active" means KL > free_bits (exceeding the minimum)
        # "At floor" means KL ≈ free_bits (using the dimension but not exceeding floor)
        # "Collapsed" means KL ≈ 0 (not using the dimension at all)
        active_thresh = max(0.5, free_bits_val * 2.0) if free_bits_val > 0 else 0.5
        n_active = int(np.sum(kl_np > active_thresh))
        n_at_floor = int(np.sum((kl_np >= free_bits_val * 0.5) & (kl_np <= active_thresh)))
        n_collapsed = int(np.sum(kl_np < free_bits_val * 0.5)) if free_bits_val > 0 else int(np.sum(kl_np < 0.01))
        print(f"  Active dimensions: {n_active}/{len(kl_np)} (KL > {active_thresh:.2f})")
        print(f"  At free-bits floor: {n_at_floor}/{len(kl_np)} (KL ≈ {free_bits_val})")
        print(f"  Collapsed dimensions: {n_collapsed}/{len(kl_np)} (KL ≈ 0)")

        fig, ax = plt.subplots(figsize=(10, 4))
        sorted_kl = np.sort(kl_np)[::-1]
        colors = ['#0077BB' if k > active_thresh else '#EE7733' if k >= free_bits_val * 0.5
                  else '#CC3311' for k in sorted_kl]
        ax.bar(range(len(sorted_kl)), sorted_kl, color=colors,
               edgecolor='black', linewidth=0.3)
        ax.axhline(y=active_thresh, color='gray', linestyle='--', alpha=0.7, label=f'Active threshold ({active_thresh:.2f})')
        if free_bits_val > 0:
            ax.axhline(y=free_bits_val, color='blue', linestyle=':', alpha=0.5, label=f'Free bits floor ({free_bits_val})')
        ax.set_xlabel('Latent Dimension (sorted)')
        ax.set_ylabel('KL Divergence')
        if free_bits_val > 0:
            ax.set_title(f'cVAE Latent Utilization: {n_active} active, '
                         f'{n_at_floor} at floor, {n_collapsed} collapsed '
                         f'(free_bits={free_bits_val})')
        else:
            ax.set_title(f'cVAE Posterior Collapse Analysis '
                         f'({n_active}/{len(kl_np)} active dimensions)')
        ax.legend()
        fig.savefig(str(fig_dir / "posterior_collapse.png"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print("  ✓ Posterior collapse figure saved")

        print("  ✓ Latent space figures saved")

    # ── Best-of-N scaling analysis ──
    # Shows how best-of-N MSE improves with more samples — practical guidance
    print("\nRunning best-of-N scaling analysis...")
    N_values = [1, 5, 10, 20, 50, 100]
    n_scaling_test = min(50, len(test_spectra))
    scaling_results = {}

    for model_name in ["tandem", "cvae", "cnf", "diffusion"]:
        ckpt = output_dir / model_name / "best_model.pt"
        if not ckpt.exists():
            continue

        model_sc = setup_model(model_name, cfg,
                               spectrum_dim=dataset.spectrum_dim,
                               structure_dim=dataset.structure_dim)
        model_sc.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model_sc.to(device)
        model_sc.eval()

        best_of_n = {N: [] for N in N_values}

        for i in range(n_scaling_test):
            target = test_spectra[i]
            target_tensor = torch.tensor(target, dtype=torch.float32, device=device)

            max_N = max(N_values)
            with torch.no_grad():
                generated = model_sc.generate(target_tensor, n_samples=max_N)
            gen_np = generated.cpu().numpy()

            thick, idx = denormalize_structure(gen_np, n_layers, d_min, d_max, n_min, n_max)
            computed = compute_spectrum_batch(thick, idx, wavelengths)
            mse_all = np.mean((computed - target[None, :]) ** 2, axis=1)

            for N in N_values:
                best_of_n[N].append(float(np.min(mse_all[:N])))

        scaling_results[model_name.upper()] = {
            N: float(np.mean(best_of_n[N])) for N in N_values
        }
        print(f"  {model_name.upper()}: " +
              ", ".join(f"N={N}: {np.mean(best_of_n[N]):.2e}" for N in [1, 10, 100]))

    # Plot scaling curves
    if scaling_results:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors_map = {"TANDEM": "#882255", "CVAE": "#0077BB", "CNF": "#EE7733", "DIFFUSION": "#009988"}
        for name, vals in scaling_results.items():
            ns = sorted(vals.keys())
            mses = [vals[n] for n in ns]
            ax.plot(ns, mses, 'o-', color=colors_map.get(name, '#666'),
                    linewidth=2, markersize=6, label=name)
        ax.set_xlabel('Number of Samples (N)')
        ax.set_ylabel('Best-of-N Spectral MSE')
        ax.set_title('Sample Efficiency: Best-of-N Scaling')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(str(fig_dir / "best_of_n_scaling.png"), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print("  ✓ Best-of-N scaling figure saved")

    # ── Classifier-free guidance sweep (diffusion only) ──
    diff_ckpt = output_dir / "diffusion" / "best_model.pt"
    if diff_ckpt.exists():
        print("\nRunning classifier-free guidance sweep...")
        diff_model = setup_model("diffusion", cfg,
                                 spectrum_dim=dataset.spectrum_dim,
                                 structure_dim=dataset.structure_dim)
        diff_model.load_state_dict(torch.load(diff_ckpt, map_location=device, weights_only=True))
        diff_model.to(device)

        guidance_scales = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
        n_guidance_test = min(30, len(test_spectra))
        guidance_mse = {w: [] for w in guidance_scales}
        guidance_div = {w: [] for w in guidance_scales}

        for i in range(n_guidance_test):
            target = test_spectra[i]
            target_tensor = torch.tensor(target, dtype=torch.float32, device=device)

            for w in guidance_scales:
                gen = diff_model.ddim_sample_guided(
                    target_tensor, n_samples=50, n_steps=50, guidance_scale=w
                ).cpu().numpy()

                thick, idx = denormalize_structure(gen, n_layers, d_min, d_max, n_min, n_max)
                computed = compute_spectrum_batch(thick, idx, wavelengths)
                mse_vals = np.mean((computed - target[None, :]) ** 2, axis=1)

                guidance_mse[w].append(float(np.min(mse_vals)))
                if len(gen) >= 2:
                    from scipy.spatial.distance import pdist
                    guidance_div[w].append(float(np.mean(pdist(gen))))

        # Plot guidance tradeoff
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        w_vals = guidance_scales
        mean_mse = [np.mean(guidance_mse[w]) for w in w_vals]
        mean_div = [np.mean(guidance_div[w]) for w in w_vals]

        ax1.plot(w_vals, mean_mse, 'o-', color='#009988', linewidth=2, markersize=7)
        ax1.set_xlabel('Guidance Scale (w)')
        ax1.set_ylabel('Best-of-50 Spectral MSE')
        ax1.set_title('Accuracy vs. Guidance Strength')
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)

        ax2.plot(w_vals, mean_div, 's-', color='#EE7733', linewidth=2, markersize=7)
        ax2.set_xlabel('Guidance Scale (w)')
        ax2.set_ylabel('Mean Pairwise Distance')
        ax2.set_title('Diversity vs. Guidance Strength')
        ax2.grid(True, alpha=0.3)

        plt.suptitle('Classifier-Free Guidance: Accuracy–Diversity Tradeoff', fontsize=14)
        plt.tight_layout()
        fig.savefig(str(fig_dir / "guidance_sweep.png"), dpi=300, bbox_inches='tight')
        plt.close(fig)

        for w in guidance_scales:
            print(f"  w={w:.1f}: MSE={np.mean(guidance_mse[w]):.2e}, "
                  f"Diversity={np.mean(guidance_div[w]):.4f}")
        print("  ✓ Guidance sweep figure saved")

    # ── Solution degeneracy analysis ──
    # Select diverse test spectra for degeneracy visualization
    rng = np.random.default_rng(42)
    test_indices = rng.choice(len(test_spectra), size=5, replace=False)

    for idx_num, idx in enumerate(test_indices):
        target = test_spectra[idx]
        target_tensor = torch.tensor(target, dtype=torch.float32, device=device)

        # Generate many samples
        with torch.no_grad():
            generated = model.generate(target_tensor, n_samples=500).cpu().numpy()

        # Compute spectra
        thick, refi = denormalize_structure(generated, n_layers, d_min, d_max, n_min, n_max)
        target_batch = np.tile(target, (500, 1))
        computed = compute_spectrum_batch(thick, refi, wavelengths)
        mse_vals = np.mean((computed - target_batch) ** 2, axis=1)

        # Run degeneracy analysis
        deg = analyze_solution_degeneracy(
            generated, target, wavelengths, n_layers,
            d_min, d_max, n_min, n_max,
            mse_threshold=cfg["evaluation"]["mse_threshold"],
        )

        print(f"Spectrum {idx_num+1}: {deg['n_valid']}/{deg['n_total']} valid solutions, "
              f"{deg.get('n_clusters', 0)} clusters")

        # Degeneracy figure
        pca_coords = deg.get("pca_coords", None)
        fig = plot_solution_degeneracy(
            generated, mse_vals, pca_coords=pca_coords,
            title=f"Solution Degeneracy — Spectrum {idx_num+1}",
            save_path=str(fig_dir / f"degeneracy_{idx_num+1}.png"),
            mse_threshold=cfg["evaluation"]["mse_threshold"],
        )
        plt.close(fig)

        # Most diverse pair visualization
        if "most_diverse_pair" in deg and deg["n_valid"] >= 2:
            pair = deg["most_diverse_pair"]
            valid_mask = mse_vals < cfg["evaluation"]["mse_threshold"]
            valid_structures = generated[valid_mask]
            valid_thick, valid_refi = denormalize_structure(
                valid_structures, n_layers, d_min, d_max, n_min, n_max
            )

            i, j = pair["indices"]
            if i < len(valid_thick) and j < len(valid_thick):
                spec_i = compute_spectrum_batch(
                    valid_thick[i:i+1], valid_refi[i:i+1], wavelengths
                )[0]
                spec_j = compute_spectrum_batch(
                    valid_thick[j:j+1], valid_refi[j:j+1], wavelengths
                )[0]

                fig = plot_most_diverse_pair(
                    spec_i, spec_j, target, wavelengths,
                    valid_structures[i], valid_structures[j], n_layers,
                    save_path=str(fig_dir / f"diverse_pair_{idx_num+1}.png"),
                )
                plt.close(fig)

    print("✓ Degeneracy analysis complete\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fast", action="store_true", help="Quick run with small dataset")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.cpu:
        cfg["training"]["device"] = "cpu"
    elif not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        cfg["training"]["device"] = "cpu"

    if args.fast:
        cfg["dataset"]["n_samples"] = 5000
        cfg["training"]["n_epochs"] = 30
        cfg["evaluation"]["n_test_spectra"] = 20
        cfg["evaluation"]["n_samples_per_spectrum"] = 50

    # Directories
    root = Path(".")
    data_dir = root / "data"
    output_dir = root / "outputs"
    fig_dir = root / "figures"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    # Save config for reproducibility
    import shutil
    shutil.copy2(args.config, output_dir / "config_used.yaml")
    with open(output_dir / "seed.txt", "w") as f:
        f.write(str(cfg["training"]["seed"]))

    # Reproducibility
    import random
    seed = cfg["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  Inverse Photonic Design with Generative Models        ║")
    print("║  Full Pipeline                                         ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Device: {cfg['training']['device']:<47} ║")
    print(f"║  Dataset: {cfg['dataset']['n_samples']:<46} ║")
    print(f"║  Layers: {cfg['physics']['n_layers']:<47} ║")
    print(f"║  Epochs: {cfg['training']['n_epochs']:<47} ║")
    print("╚══════════════════════════════════════════════════════════╝")

    total_start = time.time()

    # Step 1: Validate physics
    run_tmm_validation(cfg, fig_dir)

    # Step 2: Generate data
    dataset, metadata = generate_data(cfg, data_dir)

    # Step 3: Train models
    if not args.skip_training:
        histories, train_loader, val_loader, test_loader = \
            train_all_models(cfg, dataset, data_dir, output_dir)
    else:
        from src.data.generator import create_data_loaders
        train_loader, val_loader, test_loader = create_data_loaders(
            dataset, batch_size=cfg["training"]["batch_size"],
        )

    # Step 4: Evaluate
    all_results = run_evaluation(cfg, dataset, metadata, test_loader, output_dir, fig_dir)

    # Step 5: Degeneracy analysis
    run_degeneracy_analysis(cfg, dataset, metadata, output_dir, fig_dir)

    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE — Total time: {total_elapsed/60:.1f} min")
    print(f"{'='*60}")
    print(f"  Figures: {fig_dir}/")
    print(f"  Models:  {output_dir}/")
    print(f"  Data:    {data_dir}/")


if __name__ == "__main__":
    main()
