"""
Conditional Normalizing Flow (CNF) for Inverse Photonic Design.

Normalizing flows learn an invertible mapping between a simple base
distribution (Gaussian) and the complex target distribution p(structure | spectrum).
Unlike VAEs, flows provide exact likelihood computation and invertible mappings.

Architecture:
    A sequence of affine coupling layers (RealNVP-style), each conditioned on
    the target spectrum, with activation normalization (ActNorm) between layers.
    The flow transforms z ~ N(0,I) into structure parameters x through a chain
    of invertible, differentiable transformations.

References:
    L. Dinh et al., "Density estimation using Real-valued Non-Volume Preserving
    transformations" (RealNVP), ICLR 2017.
    D. P. Kingma & P. Dhariwal, "Glow: Generative Flow with Invertible 1x1
    Convolutions", NeurIPS 2018.
    L. Ardizzone et al., "Analyzing Inverse Problems with Invertible Neural
    Networks", ICLR 2019.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List
import numpy as np

from src.models.common import SpectralEmbedding


class AffineCouplingLayer(nn.Module):
    """Conditional affine coupling layer.

    Splits input into two halves (x1, x2). One half is passed through
    a conditioned neural network to produce scale (s) and translation (t)
    parameters that transform the other half:

        y1 = x1
        y2 = x2 * exp(s(x1, c)) + t(x1, c)

    The Jacobian is triangular, so log|det J| = sum(s).
    """

    def __init__(self, dim: int, condition_dim: int, hidden_dim: int = 256,
                 mask_type: str = "even"):
        super().__init__()
        self.dim = dim

        # Create binary mask
        if mask_type == "even":
            self.register_buffer("mask", torch.arange(dim).float() % 2)
        elif mask_type == "odd":
            self.register_buffer("mask", 1.0 - torch.arange(dim).float() % 2)
        else:
            raise ValueError(f"Unknown mask type: {mask_type}")

        # Network that produces scale and translation
        # Input: masked features + condition
        input_dim = dim + condition_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * dim),  # s and t
        )

        # Initialize last layer to near-identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: x -> y.

        Returns:
            (y, log_det_jacobian)
        """
        x_masked = x * self.mask
        h = self.net(torch.cat([x_masked, condition], dim=-1))
        s, t = h.chunk(2, dim=-1)

        # Soft clamp via tanh for numerical stability (avoids exp explosion)
        s = 2.0 * torch.tanh(s / 2.0)

        # Apply only to un-masked dimensions
        inv_mask = 1.0 - self.mask
        y = x_masked + inv_mask * (x * torch.exp(s) + t)

        log_det = (s * inv_mask).sum(dim=-1)
        return y, log_det

    def inverse(self, y: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Inverse pass: y -> x."""
        y_masked = y * self.mask
        h = self.net(torch.cat([y_masked, condition], dim=-1))
        s, t = h.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s / 2.0)

        inv_mask = 1.0 - self.mask
        x = y_masked + inv_mask * (y - t) * torch.exp(-s)
        return x


class ActNorm(nn.Module):
    """Activation normalization (data-dependent initialization).

    Initializes scale and bias so that the output of the first batch
    has zero mean and unit variance per channel.

    Reference: Kingma & Dhariwal, "Glow", NeurIPS 2018.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))

    def initialize(self, x: torch.Tensor):
        with torch.no_grad():
            mean = x.mean(dim=0)
            std = x.std(dim=0) + 1e-6
            self.bias.data = -mean
            self.log_scale.data = -torch.log(std)
            self.initialized.fill_(True)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.initialized.item() and self.training:
            self.initialize(x)

        y = (x + self.bias) * torch.exp(self.log_scale)
        log_det = self.log_scale.sum().expand(x.shape[0])
        return y, log_det

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y * torch.exp(-self.log_scale) - self.bias


class ConditionalNormalizingFlow(nn.Module):
    """Conditional Normalizing Flow for inverse photonic design.

    Chains multiple affine coupling layers with ActNorm to learn
    p(structure | spectrum) with exact log-likelihood.
    """

    def __init__(
        self,
        spectrum_dim: int = 100,
        structure_dim: int = 10,
        n_flow_layers: int = 12,
        hidden_dim: int = 256,
        spectral_embed_dim: int = 128,
    ):
        super().__init__()

        self.spectrum_dim = spectrum_dim
        self.structure_dim = structure_dim
        self.n_flow_layers = n_flow_layers

        # Spectral embedding
        self.spectrum_encoder = SpectralEmbedding(spectrum_dim, spectral_embed_dim)

        # Build flow layers
        self.flow_layers = nn.ModuleList()
        self.actnorm_layers = nn.ModuleList()

        for i in range(n_flow_layers):
            mask_type = "even" if i % 2 == 0 else "odd"
            self.actnorm_layers.append(ActNorm(structure_dim))
            self.flow_layers.append(
                AffineCouplingLayer(
                    dim=structure_dim,
                    condition_dim=spectral_embed_dim,
                    hidden_dim=hidden_dim,
                    mask_type=mask_type,
                )
            )

    def forward(self, structure: torch.Tensor, spectrum: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass: structure -> z (with log likelihood).

        Transforms structure x into latent z through the flow, computing
        the log-determinant of the Jacobian along the way.

        Returns:
            Dict with 'z', 'log_prob', 'log_det'.
        """
        c = self.spectrum_encoder(spectrum)

        z = structure
        total_log_det = torch.zeros(structure.shape[0], device=structure.device)

        for actnorm, coupling in zip(self.actnorm_layers, self.flow_layers):
            z, log_det_an = actnorm(z)
            total_log_det += log_det_an

            z, log_det_c = coupling(z, c)
            total_log_det += log_det_c

        # Log probability under the base distribution (standard Gaussian)
        log_prob_z = -0.5 * (z.pow(2) + np.log(2 * np.pi)).sum(dim=-1)

        # Total log probability: log p(x|c) = log p(z) + log|det dz/dx|
        log_prob = log_prob_z + total_log_det

        return {
            "z": z,
            "log_prob": log_prob,
            "log_det": total_log_det,
            "log_prob_z": log_prob_z,
        }

    def inverse(self, z: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        """Inverse pass: z -> structure (generation).

        Transforms samples from the base distribution through the
        inverse flow to generate structure parameters.
        """
        c = self.spectrum_encoder(spectrum)

        x = z
        for actnorm, coupling in reversed(list(zip(self.actnorm_layers, self.flow_layers))):
            x = coupling.inverse(x, c)
            x = actnorm.inverse(x)

        return x

    def generate(self, spectrum: torch.Tensor, n_samples: int = 1,
                 temperature: float = 1.0) -> torch.Tensor:
        """Generate structure samples conditioned on a target spectrum.

        Args:
            spectrum: Target spectrum, shape (batch, spectrum_dim) or (spectrum_dim,).
            n_samples: Number of samples per spectrum.
            temperature: Sampling temperature (lower = more deterministic).

        Returns:
            Generated structures, shape (batch * n_samples, structure_dim).
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                if spectrum.dim() == 1:
                    spectrum = spectrum.unsqueeze(0)

                batch_size = spectrum.shape[0]
                spectrum_rep = spectrum.repeat_interleave(n_samples, dim=0)

                z = torch.randn(batch_size * n_samples, self.structure_dim,
                                device=spectrum.device) * temperature

                structures = self.inverse(z, spectrum_rep)

            return torch.clamp(structures, 0.0, 1.0)
        finally:
            if was_training:
                self.train()

    @staticmethod
    def loss_function(log_prob: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Negative log-likelihood loss.

        Since flows provide exact log p(x|c), we simply minimize -E[log p(x|c)].
        """
        nll = -log_prob.mean()
        return {
            "loss": nll,
            "nll": nll,
        }
