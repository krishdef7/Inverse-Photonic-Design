"""
Shared neural network components for generative models.

Provides reusable building blocks: MLP encoder/decoder, residual blocks,
spectral embedding, and training utilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional


class ResidualBlock(nn.Module):
    """Residual MLP block with optional layer normalization."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class MLPEncoder(nn.Module):
    """MLP encoder with residual blocks.

    Maps input to a hidden representation, then to mu and log_var
    for variational inference (or just to a hidden state for other uses).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        n_residual: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        # Residual blocks at the bottleneck
        for _ in range(n_residual):
            layers.append(ResidualBlock(in_dim, dropout))

        self.encoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(in_dim, output_dim)

    def forward(self, x):
        h = self.encoder(x)
        return self.fc_out(h)


class MLPDecoder(nn.Module):
    """MLP decoder with residual blocks.

    Maps latent + condition to output space (structure parameters).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        n_residual: int = 2,
        dropout: float = 0.1,
        output_activation: Optional[str] = "sigmoid",
    ):
        super().__init__()

        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = h_dim

        for _ in range(n_residual):
            layers.append(ResidualBlock(in_dim, dropout))

        self.decoder = nn.Sequential(*layers)
        self.fc_out = nn.Linear(in_dim, output_dim)

        if output_activation == "sigmoid":
            self.output_act = nn.Sigmoid()
        elif output_activation == "tanh":
            self.output_act = nn.Tanh()
        elif output_activation is None:
            self.output_act = nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {output_activation}")

    def forward(self, x):
        h = self.decoder(x)
        return self.output_act(self.fc_out(h))


class SpectralEmbedding(nn.Module):
    """Learned embedding for spectral inputs.

    Uses 1D convolutions to extract local spectral features before
    feeding into the main network. This captures local spectral
    correlations that a plain MLP might miss.
    """

    def __init__(self, spectrum_dim: int, embed_dim: int = 128, n_channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, n_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(n_channels, n_channels, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(embed_dim // n_channels),
        )
        self.fc = nn.Linear(n_channels * (embed_dim // n_channels), embed_dim)

    def forward(self, spectrum):
        # spectrum: (batch, spectrum_dim)
        x = spectrum.unsqueeze(1)  # (batch, 1, spectrum_dim)
        x = self.conv(x)           # (batch, n_channels, pooled)
        x = x.flatten(1)           # (batch, n_channels * pooled)
        return self.fc(x)          # (batch, embed_dim)


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 15, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.should_stop


class CosineWarmupScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int,
                 min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            scale = self.step_count / self.warmup_steps
        else:
            progress = (self.step_count - self.warmup_steps) / \
                       (self.total_steps - self.warmup_steps)
            scale = 0.5 * (1.0 + np.cos(np.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * scale)

    def get_lr(self):
        return [pg['lr'] for pg in self.optimizer.param_groups]
