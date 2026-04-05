"""
Tandem Network (Deterministic Inverse Model) Baseline.

A simple MLP that directly maps spectrum → structure parameters.
This is the canonical neural inverse design baseline (Liu et al., 2018).

The tandem network finds ONE solution per spectrum. Comparing it against
the generative models demonstrates that:
  1. Generative models capture multiple valid solutions (diversity)
  2. The inverse problem is genuinely ill-posed (tandem averages over modes)
  3. Mode-averaging produces physically meaningless "compromise" structures

This baseline is essential — without it, the claim that generative models
are needed has no empirical support.

Reference:
    D. Liu et al., "Training Deep Neural Networks for the Inverse Design of
    Nanophotonic Structures", ACS Photonics, 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class TandemNetwork(nn.Module):
    """Direct inverse model: spectrum → structure (deterministic).

    Architecture: MLP with skip connections. Maps a reflectance spectrum
    to structure parameters directly, producing a single point estimate.
    """

    def __init__(
        self,
        spectrum_dim: int = 100,
        structure_dim: int = 10,
        hidden_dims: list = None,
        dropout: float = 0.1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [256, 256, 128]

        self.spectrum_dim = spectrum_dim
        self.structure_dim = structure_dim

        layers = []
        in_dim = spectrum_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        self.encoder = nn.Sequential(*layers)
        self.output = nn.Sequential(
            nn.Linear(in_dim, structure_dim),
            nn.Sigmoid(),  # structures normalized to [0, 1]
        )

    def forward(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Map spectrum to structure parameters.

        Args:
            spectrum: Shape (batch, spectrum_dim).

        Returns:
            Predicted structure, shape (batch, structure_dim).
        """
        h = self.encoder(spectrum)
        return self.output(h)

    def generate(self, spectrum: torch.Tensor, n_samples: int = 1) -> torch.Tensor:
        """Generate structures — for API compatibility with generative models.

        Note: always returns the SAME structure regardless of n_samples,
        because this is a deterministic model. This is the key limitation
        that motivates generative approaches.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                if spectrum.dim() == 1:
                    spectrum = spectrum.unsqueeze(0)
                pred = self.forward(spectrum)
                # Repeat the same prediction n_samples times
                return pred.repeat_interleave(n_samples, dim=0)
        finally:
            if was_training:
                self.train()

    @staticmethod
    def loss_function(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Simple MSE loss between predicted and ground-truth structures."""
        loss = F.mse_loss(prediction, target)
        return {"loss": loss, "mse": loss}
