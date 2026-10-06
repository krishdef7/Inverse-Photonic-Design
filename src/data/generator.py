"""
Dataset generation for inverse photonic design.

Generates paired (spectrum, structure) data by:
1. Sampling random multilayer structures
2. Computing their optical response via TMM
3. Storing as normalized tensors for ML training
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, Optional
from pathlib import Path
import json

from src.physics.tmm import compute_spectrum_batch
from src.physics.materials import sample_refractive_index, sample_thickness


class PhotonicDataset(Dataset):
    """PyTorch dataset for (spectrum, structure) pairs.

    Each sample consists of:
        - spectrum: Reflectance spectrum R(λ), shape (n_wavelengths,)
        - structure: Concatenated [thicknesses, refractive_indices], shape (2 * n_layers,)

    All values are normalized to [0, 1] for stable training.
    """

    def __init__(
        self,
        spectra: np.ndarray,
        structures: np.ndarray,
        normalization_params: Optional[dict] = None,
    ):
        """
        Args:
            spectra: Shape (n_samples, n_wavelengths).
            structures: Shape (n_samples, 2 * n_layers) — [thicknesses | indices].
            normalization_params: Dict with min/max for structures normalization.
        """
        self.spectra = torch.tensor(spectra, dtype=torch.float32)
        self.structures = torch.tensor(structures, dtype=torch.float32)
        self.normalization_params = normalization_params

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, idx):
        return self.spectra[idx], self.structures[idx]

    @property
    def spectrum_dim(self):
        return self.spectra.shape[1]

    @property
    def structure_dim(self):
        return self.structures.shape[1]


def generate_dataset(
    n_samples: int = 50000,
    n_layers: int = 5,
    wavelengths: Optional[np.ndarray] = None,
    d_min: float = 20.0,
    d_max: float = 250.0,
    n_min: float = 1.3,
    n_max: float = 2.8,
    n_substrate: float = 1.52,
    n_superstrate: float = 1.0,
    seed: int = 42,
    normalize: bool = True,
) -> Tuple[PhotonicDataset, dict]:
    """Generate a dataset of random multilayer structures and their spectra.

    Args:
        n_samples: Number of samples to generate.
        n_layers: Number of layers per structure.
        wavelengths: Wavelength array in nm. Default: 400-800nm, 100 points.
        d_min, d_max: Thickness range in nm.
        n_min, n_max: Refractive index range.
        n_substrate: Substrate refractive index.
        n_superstrate: Superstrate refractive index.
        seed: Random seed for reproducibility.
        normalize: Whether to normalize structures to [0, 1].

    Returns:
        (dataset, metadata): PhotonicDataset and metadata dict.
    """
    rng = np.random.default_rng(seed)

    if wavelengths is None:
        wavelengths = np.linspace(400, 800, 100)

    print(f"Generating {n_samples} samples with {n_layers} layers...")

    # Sample random structures
    thicknesses = rng.uniform(d_min, d_max, size=(n_samples, n_layers))
    refractive_indices = rng.uniform(n_min, n_max, size=(n_samples, n_layers))

    # Compute spectra in batches (memory efficient)
    batch_size = 1000
    n_batches = (n_samples + batch_size - 1) // batch_size
    spectra = np.zeros((n_samples, len(wavelengths)))

    for i in range(n_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, n_samples)
        spectra[start:end] = compute_spectrum_batch(
            thicknesses[start:end],
            refractive_indices[start:end],
            wavelengths,
            n_substrate=n_substrate,
            n_superstrate=n_superstrate,
        )
        if (i + 1) % 10 == 0 or i == n_batches - 1:
            print(f"  Batch {i+1}/{n_batches} complete")

    # Concatenate structure parameters: [d1, ..., d_N, n1, ..., n_N]
    structures = np.concatenate([thicknesses, refractive_indices], axis=1)

    # Normalization
    norm_params = {
        "d_min": d_min, "d_max": d_max,
        "n_min": n_min, "n_max": n_max,
        "n_layers": n_layers,
    }

    if normalize:
        # Normalize thicknesses to [0, 1]
        structures[:, :n_layers] = (structures[:, :n_layers] - d_min) / (d_max - d_min)
        # Normalize refractive indices to [0, 1]
        structures[:, n_layers:] = (structures[:, n_layers:] - n_min) / (n_max - n_min)

    metadata = {
        "n_samples": n_samples,
        "n_layers": n_layers,
        "n_wavelengths": len(wavelengths),
        "wavelength_range": [float(wavelengths[0]), float(wavelengths[-1])],
        "wavelengths": wavelengths.tolist(),
        "d_range": [d_min, d_max],
        "n_range": [n_min, n_max],
        "n_substrate": n_substrate,
        "n_superstrate": n_superstrate,
        "normalized": normalize,
        "seed": seed,
        "spectrum_dim": len(wavelengths),
        "structure_dim": 2 * n_layers,
    }

    dataset = PhotonicDataset(spectra, structures, norm_params)
    print(f"Dataset generated: {n_samples} samples, spectra shape {spectra.shape}")

    return dataset, metadata


def denormalize_structure(
    structure: np.ndarray,
    n_layers: int,
    d_min: float, d_max: float,
    n_min: float, n_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert normalized [0,1] structure back to physical units.

    Args:
        structure: Shape (..., 2*n_layers), normalized.
        n_layers: Number of layers.
        d_min, d_max: Thickness range.
        n_min, n_max: Index range.

    Returns:
        (thicknesses, refractive_indices) in physical units.
    """
    s = np.array(structure)
    thicknesses = s[..., :n_layers] * (d_max - d_min) + d_min
    indices = s[..., n_layers:] * (n_max - n_min) + n_min
    return thicknesses, indices


def save_dataset(dataset: PhotonicDataset, metadata: dict, path: str):
    """Save dataset to disk."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    np.save(path / "spectra.npy", dataset.spectra.numpy())
    np.save(path / "structures.npy", dataset.structures.numpy())
    with open(path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Dataset saved to {path}")


def load_dataset(path: str) -> Tuple[PhotonicDataset, dict]:
    """Load dataset from disk."""
    path = Path(path)

    spectra = np.load(path / "spectra.npy")
    structures = np.load(path / "structures.npy")
    with open(path / "metadata.json", "r") as f:
        metadata = json.load(f)

    norm_params = {
        "d_min": metadata["d_range"][0],
        "d_max": metadata["d_range"][1],
        "n_min": metadata["n_range"][0],
        "n_max": metadata["n_range"][1],
        "n_layers": metadata["n_layers"],
    }

    dataset = PhotonicDataset(spectra, structures, norm_params)
    return dataset, metadata


def create_data_loaders(
    dataset: PhotonicDataset,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    batch_size: int = 256,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Split dataset and create DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    n = len(dataset)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)

    print(f"Data split: train={n_train}, val={n_val}, test={n_test}")
    return train_loader, val_loader, test_loader
