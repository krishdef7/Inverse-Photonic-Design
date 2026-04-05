"""
Conditional Variational Autoencoder (cVAE) for Inverse Photonic Design.

The cVAE learns p(structure | spectrum) by modeling the joint distribution
in a latent space. Given a target spectrum, it generates multiple candidate
structures by sampling from the learned posterior.

Architecture:
    Encoder: q(z | structure, spectrum) — encodes both structure and spectrum
    Decoder: p(structure | z, spectrum) — decodes from latent + spectrum

This captures the one-to-many mapping inherent in inverse photonic design.

Reference:
    K. Sohn et al., "Learning Structured Output Representation using Deep
    Conditional Generative Models", NeurIPS 2015.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional

from src.models.common import MLPEncoder, MLPDecoder, SpectralEmbedding, ResidualBlock


class ConditionalVAE(nn.Module):
    """Conditional Variational Autoencoder for inverse photonic design.

    Given a target spectrum c, the model learns to generate structure
    parameters x by:
        1. Encoding: q(z|x,c) = N(mu(x,c), sigma(x,c))
        2. Decoding: p(x|z,c) = decoder(z, c)

    During inference, z ~ N(0, I) and the decoder generates x given (z, c).
    """

    def __init__(
        self,
        spectrum_dim: int = 100,
        structure_dim: int = 10,
        latent_dim: int = 32,
        hidden_dims: list = None,
        spectral_embed_dim: int = 128,
        dropout: float = 0.1,
        beta: float = 1.0,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.spectrum_dim = spectrum_dim
        self.structure_dim = structure_dim
        self.latent_dim = latent_dim
        self.beta = beta  # KL weight for beta-VAE

        # Spectral embedding (shared between encoder and decoder)
        self.spectrum_encoder = SpectralEmbedding(spectrum_dim, spectral_embed_dim)

        # Encoder: q(z | x, c)
        encoder_input_dim = structure_dim + spectral_embed_dim
        self.encoder = nn.Sequential(
            nn.Linear(encoder_input_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dims[1], dropout),
            ResidualBlock(hidden_dims[1], dropout),
        )
        self.fc_mu = nn.Linear(hidden_dims[1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[1], latent_dim)

        # Decoder: p(x | z, c)
        decoder_input_dim = latent_dim + spectral_embed_dim
        self.decoder = MLPDecoder(
            input_dim=decoder_input_dim,
            hidden_dims=list(reversed(hidden_dims)),
            output_dim=structure_dim,
            n_residual=2,
            dropout=dropout,
            output_activation="sigmoid",  # structures normalized to [0, 1]
        )

    def encode(self, structure: torch.Tensor, spectrum: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (structure, spectrum) -> (mu, log_var)."""
        c = self.spectrum_encoder(spectrum)
        x = torch.cat([structure, c], dim=-1)
        h = self.encoder(x)
        mu = self.fc_mu(h)
        log_var = self.fc_logvar(h)
        return mu, log_var

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + eps * std."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, spectrum: torch.Tensor) -> torch.Tensor:
        """Decode (z, spectrum) -> structure."""
        c = self.spectrum_encoder(spectrum)
        zc = torch.cat([z, c], dim=-1)
        return self.decoder(zc)

    def forward(self, spectrum: torch.Tensor, structure: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass: encode, reparameterize, decode.

        Args:
            spectrum: Target spectrum, shape (batch, spectrum_dim).
            structure: Ground truth structure, shape (batch, structure_dim).

        Returns:
            Dict with 'reconstruction', 'mu', 'log_var'.
        """
        mu, log_var = self.encode(structure, spectrum)
        z = self.reparameterize(mu, log_var)
        reconstruction = self.decode(z, spectrum)

        return {
            "reconstruction": reconstruction,
            "mu": mu,
            "log_var": log_var,
            "z": z,
        }

    def generate(self, spectrum: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Generate structure samples conditioned on a target spectrum.

        Args:
            spectrum: Target spectrum, shape (batch, spectrum_dim) or (spectrum_dim,).
            n_samples: Number of samples per spectrum.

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

                z = torch.randn(batch_size * n_samples, self.latent_dim,
                                device=spectrum.device)

                structures = self.decode(z, spectrum_rep)
            return structures
        finally:
            if was_training:
                self.train()

    @staticmethod
    def loss_function(
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        beta: float = 1.0,
        free_bits: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """ELBO loss = Reconstruction + beta * KL divergence.

        Uses MSE for reconstruction. Supports "free bits" (Kingma et al., 2016)
        to prevent posterior collapse by enforcing a minimum KL per dimension.
        """
        recon_loss = F.mse_loss(reconstruction, target, reduction="mean")

        # KL per dimension: shape (batch, latent_dim)
        kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())

        if free_bits > 0:
            # Clamp each dimension's KL to at least free_bits nats
            # This forces the encoder to use the latent space
            kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)

        # Sum over latent dims, mean over batch
        kl_loss = torch.mean(kl_per_dim.sum(dim=-1))

        total_loss = recon_loss + beta * kl_loss

        return {
            "loss": total_loss,
            "recon_loss": recon_loss,
            "kl_loss": kl_loss,
        }
