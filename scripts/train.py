"""
Unified training script for all generative models.

Usage:
    python scripts/train.py --model cvae --config configs/default.yaml
    python scripts/train.py --model cnf --config configs/default.yaml
    python scripts/train.py --model diffusion --config configs/default.yaml
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import yaml
import json
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import time

from src.data.generator import generate_dataset, create_data_loaders, save_dataset
from src.models.cvae import ConditionalVAE
from src.models.cnf import ConditionalNormalizingFlow
from src.models.diffusion import ConditionalDiffusionModel
from src.models.tandem import TandemNetwork
from src.models.common import EarlyStopping, CosineWarmupScheduler
from src.visualization.plots import plot_training_curves


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def setup_model(model_name: str, cfg: dict, spectrum_dim: int, structure_dim: int):
    """Instantiate the specified model."""
    if model_name == "cvae":
        return ConditionalVAE(
            spectrum_dim=spectrum_dim,
            structure_dim=structure_dim,
            latent_dim=cfg["cvae"]["latent_dim"],
            hidden_dims=cfg["cvae"]["hidden_dims"],
            spectral_embed_dim=cfg["cvae"]["spectral_embed_dim"],
            dropout=cfg["cvae"]["dropout"],
            beta=cfg["cvae"]["beta"],
        )
    elif model_name == "cnf":
        return ConditionalNormalizingFlow(
            spectrum_dim=spectrum_dim,
            structure_dim=structure_dim,
            n_flow_layers=cfg["cnf"]["n_flow_layers"],
            hidden_dim=cfg["cnf"]["hidden_dim"],
            spectral_embed_dim=cfg["cnf"]["spectral_embed_dim"],
        )
    elif model_name == "diffusion":
        return ConditionalDiffusionModel(
            spectrum_dim=spectrum_dim,
            structure_dim=structure_dim,
            n_timesteps=cfg["diffusion"]["n_timesteps"],
            hidden_dim=cfg["diffusion"]["hidden_dim"],
            n_layers=cfg["diffusion"]["n_layers"],
            spectral_embed_dim=cfg["diffusion"]["spectral_embed_dim"],
            dropout=cfg["diffusion"]["dropout"],
            schedule=cfg["diffusion"]["schedule"],
        )
    elif model_name == "tandem":
        return TandemNetwork(
            spectrum_dim=spectrum_dim,
            structure_dim=structure_dim,
            hidden_dims=[256, 256, 128],
            dropout=0.1,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_cvae(model, train_loader, val_loader, cfg, save_dir):
    """Train the Conditional VAE."""
    device = cfg["training"]["device"]
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    n_epochs = cfg["training"]["n_epochs"]
    total_steps = n_epochs * len(train_loader)
    warmup_steps = cfg["training"]["warmup_epochs"] * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)
    early_stopping = EarlyStopping(patience=cfg["training"]["patience"])

    beta_warmup = cfg["cvae"]["beta_warmup_epochs"]
    max_beta = cfg["cvae"]["beta"]
    free_bits = cfg["cvae"].get("free_bits", 0.0)

    train_history = defaultdict(list)
    val_history = defaultdict(list)

    best_val_loss = float("inf")

    for epoch in range(n_epochs):
        model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        # Cyclical beta annealing: ramp up over beta_warmup, then hold
        beta = min(max_beta, max_beta * epoch / max(beta_warmup, 1))

        for spectra, structures in train_loader:
            spectra = spectra.to(device)
            structures = structures.to(device)

            output = model(spectra, structures)
            losses = ConditionalVAE.loss_function(
                output["reconstruction"], structures,
                output["mu"], output["log_var"], beta=beta,
                free_bits=free_bits,
            )

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k, v in losses.items():
                epoch_losses[k] += v.item()
            n_batches += 1

        # Validation
        model.eval()
        val_losses_sum = defaultdict(float)
        n_val = 0
        with torch.no_grad():
            for spectra, structures in val_loader:
                spectra = spectra.to(device)
                structures = structures.to(device)

                output = model(spectra, structures)
                losses = ConditionalVAE.loss_function(
                    output["reconstruction"], structures,
                    output["mu"], output["log_var"], beta=max_beta,
                    free_bits=free_bits,
                )
                for k, v in losses.items():
                    val_losses_sum[k] += v.item()
                n_val += 1

        # Log
        for k in epoch_losses:
            train_history[k].append(epoch_losses[k] / n_batches)
        for k in val_losses_sum:
            val_history[k].append(val_losses_sum[k] / n_val)

        val_loss = val_history["loss"][-1]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / "best_model.pt")

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch:3d} | "
                  f"Train Loss: {train_history['loss'][-1]:.5f} | "
                  f"Val Loss: {val_loss:.5f} | "
                  f"Recon: {val_history['recon_loss'][-1]:.5f} | "
                  f"KL: {val_history['kl_loss'][-1]:.5f} | "
                  f"β: {beta:.3f} | "
                  f"LR: {scheduler.get_lr()[0]:.2e}")

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    return dict(train_history), dict(val_history)


def train_cnf(model, train_loader, val_loader, cfg, save_dir):
    """Train the Conditional Normalizing Flow."""
    device = cfg["training"]["device"]
    model = model.to(device)

    # CNF uses its own LR and weight decay (lower LR + higher regularization for stability)
    cnf_lr = cfg["cnf"].get("learning_rate", cfg["training"]["learning_rate"])
    cnf_grad_clip = cfg["cnf"].get("grad_clip", 1.0)
    cnf_wd = cfg["cnf"].get("weight_decay", cfg["training"]["weight_decay"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cnf_lr,
        weight_decay=cnf_wd,
    )

    n_epochs = cfg["training"]["n_epochs"]
    total_steps = n_epochs * len(train_loader)
    warmup_steps = cfg["training"]["warmup_epochs"] * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)
    early_stopping = EarlyStopping(patience=cfg["training"]["patience"])

    train_history = defaultdict(list)
    val_history = defaultdict(list)
    best_val_loss = float("inf")

    for epoch in range(n_epochs):
        model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        for spectra, structures in train_loader:
            spectra = spectra.to(device)
            structures = structures.to(device)

            output = model(structures, spectra)
            losses = ConditionalNormalizingFlow.loss_function(output["log_prob"])

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cnf_grad_clip)
            optimizer.step()
            scheduler.step()

            for k, v in losses.items():
                epoch_losses[k] += v.item()
            n_batches += 1

        # Validation
        model.eval()
        val_losses_sum = defaultdict(float)
        n_val = 0
        with torch.no_grad():
            for spectra, structures in val_loader:
                spectra = spectra.to(device)
                structures = structures.to(device)
                output = model(structures, spectra)
                losses = ConditionalNormalizingFlow.loss_function(output["log_prob"])
                for k, v in losses.items():
                    val_losses_sum[k] += v.item()
                n_val += 1

        for k in epoch_losses:
            train_history[k].append(epoch_losses[k] / n_batches)
        for k in val_losses_sum:
            val_history[k].append(val_losses_sum[k] / n_val)

        val_loss = val_history["loss"][-1]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / "best_model.pt")

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch:3d} | "
                  f"Train NLL: {train_history['loss'][-1]:.4f} | "
                  f"Val NLL: {val_loss:.4f} | "
                  f"LR: {scheduler.get_lr()[0]:.2e}")

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    return dict(train_history), dict(val_history)


def train_diffusion(model, train_loader, val_loader, cfg, save_dir):
    """Train the Conditional Diffusion Model."""
    device = cfg["training"]["device"]
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    n_epochs = cfg["training"]["n_epochs"]
    total_steps = n_epochs * len(train_loader)
    warmup_steps = cfg["training"]["warmup_epochs"] * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)
    early_stopping = EarlyStopping(patience=cfg["training"]["patience"])

    train_history = defaultdict(list)
    val_history = defaultdict(list)
    best_val_loss = float("inf")

    for epoch in range(n_epochs):
        model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        for spectra, structures in train_loader:
            spectra = spectra.to(device)
            structures = structures.to(device)

            output = model(spectra, structures)
            losses = ConditionalDiffusionModel.loss_function(
                output["noise_pred"], output["noise_true"]
            )

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k, v in losses.items():
                epoch_losses[k] += v.item()
            n_batches += 1

        # Validation
        model.eval()
        val_losses_sum = defaultdict(float)
        n_val = 0
        with torch.no_grad():
            for spectra, structures in val_loader:
                spectra = spectra.to(device)
                structures = structures.to(device)
                output = model(spectra, structures)
                losses = ConditionalDiffusionModel.loss_function(
                    output["noise_pred"], output["noise_true"]
                )
                for k, v in losses.items():
                    val_losses_sum[k] += v.item()
                n_val += 1

        for k in epoch_losses:
            train_history[k].append(epoch_losses[k] / n_batches)
        for k in val_losses_sum:
            val_history[k].append(val_losses_sum[k] / n_val)

        val_loss = val_history["loss"][-1]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / "best_model.pt")

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch:3d} | "
                  f"Train MSE: {train_history['loss'][-1]:.6f} | "
                  f"Val MSE: {val_loss:.6f} | "
                  f"LR: {scheduler.get_lr()[0]:.2e}")

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    return dict(train_history), dict(val_history)


def train_tandem(model, train_loader, val_loader, cfg, save_dir):
    """Train the Tandem Network (deterministic inverse model)."""
    device = cfg["training"]["device"]
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    n_epochs = cfg["training"]["n_epochs"]
    total_steps = n_epochs * len(train_loader)
    warmup_steps = cfg["training"]["warmup_epochs"] * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)
    early_stopping = EarlyStopping(patience=cfg["training"]["patience"])

    train_history = defaultdict(list)
    val_history = defaultdict(list)
    best_val_loss = float("inf")

    for epoch in range(n_epochs):
        model.train()
        epoch_losses = defaultdict(float)
        n_batches = 0

        for spectra, structures in train_loader:
            spectra = spectra.to(device)
            structures = structures.to(device)

            prediction = model(spectra)
            losses = TandemNetwork.loss_function(prediction, structures)

            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            for k, v in losses.items():
                epoch_losses[k] += v.item()
            n_batches += 1

        # Validation
        model.eval()
        val_losses_sum = defaultdict(float)
        n_val = 0
        with torch.no_grad():
            for spectra, structures in val_loader:
                spectra = spectra.to(device)
                structures = structures.to(device)
                prediction = model(spectra)
                losses = TandemNetwork.loss_function(prediction, structures)
                for k, v in losses.items():
                    val_losses_sum[k] += v.item()
                n_val += 1

        for k in epoch_losses:
            train_history[k].append(epoch_losses[k] / n_batches)
        for k in val_losses_sum:
            val_history[k].append(val_losses_sum[k] / n_val)

        val_loss = val_history["loss"][-1]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_dir / "best_model.pt")

        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch:3d} | "
                  f"Train MSE: {train_history['loss'][-1]:.6f} | "
                  f"Val MSE: {val_loss:.6f} | "
                  f"LR: {scheduler.get_lr()[0]:.2e}")

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    return dict(train_history), dict(val_history)


TRAINERS = {
    "cvae": train_cvae,
    "cnf": train_cnf,
    "diffusion": train_diffusion,
    "tandem": train_tandem,
}


def main():
    parser = argparse.ArgumentParser(description="Train generative models")
    parser.add_argument("--model", type=str, required=True,
                        choices=["cvae", "cnf", "diffusion", "tandem"])
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_dir", type=str, default="data/")
    parser.add_argument("--output_dir", type=str, default="outputs/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir)
    save_dir = Path(args.output_dir) / args.model
    save_dir.mkdir(parents=True, exist_ok=True)

    # Seed
    torch.manual_seed(cfg["training"]["seed"])
    np.random.seed(cfg["training"]["seed"])

    # Device
    device = cfg["training"]["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        cfg["training"]["device"] = "cpu"

    # Generate or load dataset
    wavelengths = np.linspace(
        cfg["physics"]["wavelength_min"],
        cfg["physics"]["wavelength_max"],
        cfg["physics"]["n_wavelengths"],
    )

    if (data_dir / "spectra.npy").exists():
        print("Loading existing dataset...")
        from src.data.generator import load_dataset
        dataset, metadata = load_dataset(data_dir)
    else:
        print("Generating dataset...")
        dataset, metadata = generate_dataset(
            n_samples=cfg["dataset"]["n_samples"],
            n_layers=cfg["physics"]["n_layers"],
            wavelengths=wavelengths,
            d_min=cfg["physics"]["d_min"],
            d_max=cfg["physics"]["d_max"],
            n_min=cfg["physics"]["n_min"],
            n_max=cfg["physics"]["n_max"],
            n_substrate=cfg["physics"]["n_substrate"],
            seed=cfg["dataset"]["seed"],
        )
        save_dataset(dataset, metadata, data_dir)

    # Create loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        dataset,
        train_frac=cfg["dataset"]["train_frac"],
        val_frac=cfg["dataset"]["val_frac"],
        batch_size=cfg["training"]["batch_size"],
        seed=cfg["training"]["seed"],
    )

    # Setup model
    model = setup_model(
        args.model, cfg,
        spectrum_dim=dataset.spectrum_dim,
        structure_dim=dataset.structure_dim,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model}, Parameters: {n_params:,}")

    # Train
    print(f"\n{'='*60}")
    print(f"Training {args.model.upper()}")
    print(f"{'='*60}\n")

    trainer = TRAINERS[args.model]
    train_history, val_history = trainer(model, train_loader, val_loader, cfg, save_dir)

    # Save training curves
    fig = plot_training_curves(train_history, val_history, model_name=args.model.upper(),
                               save_path=str(save_dir / "training_curves.png"))
    plt.close(fig)

    # Save history
    with open(save_dir / "train_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in train_history.items()}, f)
    with open(save_dir / "val_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in val_history.items()}, f)

    print(f"\nTraining complete. Model saved to {save_dir}/best_model.pt")


if __name__ == "__main__":
    main()
