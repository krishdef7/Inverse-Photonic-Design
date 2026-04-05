"""
Conditional Denoising Diffusion Probabilistic Model (DDPM) for Inverse Photonic Design.

Diffusion models learn to reverse a gradual noising process, generating samples
by iteratively denoising from pure Gaussian noise. Conditioned on a target
spectrum, the model generates structure parameters through T denoising steps.

This is the most expressive of our three generative models and has shown
state-of-the-art results in many generative tasks.

Reference:
    J. Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020.
    J. Song et al., "Denoising Diffusion Implicit Models" (DDIM), ICLR 2021.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional

from src.models.common import SpectralEmbedding, ResidualBlock


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal timestep embedding, following the Transformer convention.

    Maps scalar timestep t to a vector of sinusoidal features.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class NoisePredictor(nn.Module):
    """Neural network that predicts noise given noisy structure, timestep, and spectrum.

    Architecture: MLP with timestep and spectral conditioning via FiLM
    (Feature-wise Linear Modulation).
    """

    def __init__(
        self,
        structure_dim: int = 10,
        time_embed_dim: int = 128,
        spectral_embed_dim: int = 128,
        hidden_dim: int = 512,
        n_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.time_embedding = SinusoidalPositionEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Input projection
        self.input_proj = nn.Linear(structure_dim, hidden_dim)

        # Conditioned residual blocks with FiLM
        self.blocks = nn.ModuleList()
        self.film_layers = nn.ModuleList()  # FiLM conditioning

        for _ in range(n_layers):
            self.blocks.append(nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            ))
            # FiLM: produces scale and shift from time + spectrum
            self.film_layers.append(
                nn.Linear(hidden_dim + spectral_embed_dim, 2 * hidden_dim)
            )

        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, structure_dim),
        )

    def forward(self, x_noisy: torch.Tensor, t: torch.Tensor,
                spectrum_embed: torch.Tensor) -> torch.Tensor:
        """Predict noise given noisy structure, timestep, and spectral embedding.

        Args:
            x_noisy: Noisy structure, shape (batch, structure_dim).
            t: Timestep, shape (batch,).
            spectrum_embed: Spectral embedding, shape (batch, spectral_embed_dim).

        Returns:
            Predicted noise, shape (batch, structure_dim).
        """
        # Embed timestep
        t_emb = self.time_embedding(t)
        t_emb = self.time_mlp(t_emb)

        # Condition vector
        cond = torch.cat([t_emb, spectrum_embed], dim=-1)

        # Process through conditioned blocks
        h = self.input_proj(x_noisy)
        for block, film in zip(self.blocks, self.film_layers):
            # FiLM modulation
            film_params = film(cond)
            gamma, beta = film_params.chunk(2, dim=-1)
            # Residual connection with FiLM
            h = h + block(h) * (1 + gamma) + beta

        return self.output_proj(h)


class ConditionalDiffusionModel(nn.Module):
    """Conditional DDPM for inverse photonic design.

    Learns to generate structure parameters conditioned on target spectra
    through iterative denoising. Supports classifier-free guidance (CFG)
    for controllable accuracy-diversity tradeoff.

    Reference:
        J. Ho & T. Salimans, "Classifier-Free Diffusion Guidance", 2022.
    """

    def __init__(
        self,
        spectrum_dim: int = 100,
        structure_dim: int = 10,
        n_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        hidden_dim: int = 512,
        n_layers: int = 6,
        spectral_embed_dim: int = 128,
        dropout: float = 0.1,
        schedule: str = "cosine",
        cond_drop_prob: float = 0.1,
    ):
        super().__init__()

        self.spectrum_dim = spectrum_dim
        self.structure_dim = structure_dim
        self.n_timesteps = n_timesteps
        self.cond_drop_prob = cond_drop_prob

        # Spectral embedding
        self.spectrum_encoder = SpectralEmbedding(spectrum_dim, spectral_embed_dim)

        # Noise predictor
        self.noise_predictor = NoisePredictor(
            structure_dim=structure_dim,
            spectral_embed_dim=spectral_embed_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
        )

        # Noise schedule
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, n_timesteps)
        elif schedule == "cosine":
            betas = self._cosine_beta_schedule(n_timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # Register as buffers (not parameters)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

        # Posterior variance for q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)

    @staticmethod
    def _cosine_beta_schedule(n_timesteps: int, s: float = 0.008) -> torch.Tensor:
        """Cosine noise schedule (Nichol & Dhariwal, 2021)."""
        steps = n_timesteps + 1
        t = torch.linspace(0, n_timesteps, steps)
        f_t = torch.cos((t / n_timesteps + s) / (1 + s) * np.pi / 2) ** 2
        alphas_cumprod = f_t / f_t[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return torch.clamp(betas, 0.0001, 0.9999)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward diffusion: add noise to x_0 at timestep t.

        q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t][:, None]

        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

    def forward(self, spectrum: torch.Tensor, structure: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Training forward pass: add noise and predict it.

        During training, the spectrum conditioning is randomly dropped
        (replaced with zeros) with probability cond_drop_prob to enable
        classifier-free guidance at inference time.
        """
        batch_size = structure.shape[0]
        device = structure.device

        # Sample random timesteps
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=device)

        # Sample noise and add to structure
        noise = torch.randn_like(structure)
        x_noisy = self.q_sample(structure, t, noise)

        # Classifier-free guidance: randomly drop conditioning
        spectrum_embed = self.spectrum_encoder(spectrum)
        if self.training and self.cond_drop_prob > 0:
            drop_mask = torch.rand(batch_size, 1, device=device) < self.cond_drop_prob
            spectrum_embed = spectrum_embed * (~drop_mask).float()

        noise_pred = self.noise_predictor(x_noisy, t.float(), spectrum_embed)

        return {
            "noise_pred": noise_pred,
            "noise_true": noise,
            "t": t,
        }

    @torch.no_grad()
    def p_sample(self, x_t: torch.Tensor, t: int, spectrum_embed: torch.Tensor) -> torch.Tensor:
        """Single reverse diffusion step: x_t -> x_{t-1}."""
        batch_size = x_t.shape[0]
        t_tensor = torch.full((batch_size,), t, device=x_t.device, dtype=torch.float)

        # Predict noise
        noise_pred = self.noise_predictor(x_t, t_tensor, spectrum_embed)

        # Compute x_{t-1}
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alphas_cumprod[t]
        beta_t = self.betas[t]

        # Mean of p(x_{t-1} | x_t)
        mean = self.sqrt_recip_alphas[t] * (
            x_t - beta_t / self.sqrt_one_minus_alphas_cumprod[t] * noise_pred
        )

        if t > 0:
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(self.posterior_variance[t])
            x_prev = mean + sigma * noise
        else:
            x_prev = mean

        return x_prev

    @torch.no_grad()
    def generate(self, spectrum: torch.Tensor, n_samples: int = 1,
                 return_trajectory: bool = False) -> torch.Tensor:
        """Generate structures via full reverse diffusion."""
        was_training = self.training
        self.eval()
        try:
            if spectrum.dim() == 1:
                spectrum = spectrum.unsqueeze(0)

            batch_size = spectrum.shape[0]
            spectrum_rep = spectrum.repeat_interleave(n_samples, dim=0)
            spectrum_embed = self.spectrum_encoder(spectrum_rep)
            total_samples = batch_size * n_samples

            x = torch.randn(total_samples, self.structure_dim, device=spectrum.device)
            trajectory = [x.clone()] if return_trajectory else None

            for t in reversed(range(self.n_timesteps)):
                x = self.p_sample(x, t, spectrum_embed)
                if return_trajectory:
                    trajectory.append(x.clone())

            x = torch.clamp(x, 0.0, 1.0)

            if return_trajectory:
                return x, trajectory
            return x
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def ddim_sample(self, spectrum: torch.Tensor, n_samples: int = 1,
                    n_steps: int = 50, eta: float = 0.0) -> torch.Tensor:
        """DDIM accelerated sampling (fewer steps than full DDPM)."""
        was_training = self.training
        self.eval()
        try:
            if spectrum.dim() == 1:
                spectrum = spectrum.unsqueeze(0)

            batch_size = spectrum.shape[0]
            spectrum_rep = spectrum.repeat_interleave(n_samples, dim=0)
            spectrum_embed = self.spectrum_encoder(spectrum_rep)
            total_samples = batch_size * n_samples

            step_size = self.n_timesteps // n_steps
            timesteps = list(range(0, self.n_timesteps, step_size))[::-1]

            x = torch.randn(total_samples, self.structure_dim, device=spectrum.device)

            for i, t in enumerate(timesteps):
                t_tensor = torch.full((total_samples,), t, device=x.device, dtype=torch.float)
                noise_pred = self.noise_predictor(x, t_tensor, spectrum_embed)
                alpha_bar_t = self.alphas_cumprod[t]

                x_0_pred = (x - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
                x_0_pred = torch.clamp(x_0_pred, -1, 1)

                if i < len(timesteps) - 1:
                    t_next = timesteps[i + 1]
                    alpha_bar_next = self.alphas_cumprod[t_next]
                else:
                    alpha_bar_next = torch.tensor(1.0, device=x.device)

                sigma = eta * torch.sqrt(
                    (1 - alpha_bar_next) / (1 - alpha_bar_t) *
                    (1 - alpha_bar_t / alpha_bar_next)
                )
                noise = torch.randn_like(x) if i < len(timesteps) - 1 else 0

                x = (torch.sqrt(alpha_bar_next) * x_0_pred +
                     torch.sqrt(1 - alpha_bar_next - sigma**2) * noise_pred +
                     sigma * noise)

            return torch.clamp(x, 0.0, 1.0)
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def ddim_sample_guided(self, spectrum: torch.Tensor, n_samples: int = 1,
                           n_steps: int = 50, guidance_scale: float = 1.0) -> torch.Tensor:
        """DDIM sampling with classifier-free guidance.

        Higher guidance_scale → better spectral accuracy but less diversity.
        guidance_scale=0 → unconditional; guidance_scale=1 → standard conditional.

        Args:
            spectrum: Target spectrum.
            n_samples: Number of samples per spectrum.
            n_steps: Number of DDIM steps.
            guidance_scale: CFG weight w. w=0 is unconditional, w=1 is standard,
                           w>1 pushes toward higher fidelity.

        Returns:
            Generated structures.

        Reference:
            J. Ho & T. Salimans, "Classifier-Free Diffusion Guidance", 2022.
        """
        was_training = self.training
        self.eval()
        try:
            if spectrum.dim() == 1:
                spectrum = spectrum.unsqueeze(0)

            batch_size = spectrum.shape[0]
            spectrum_rep = spectrum.repeat_interleave(n_samples, dim=0)
            total_samples = batch_size * n_samples

            # Compute conditional and unconditional embeddings
            spectrum_embed_cond = self.spectrum_encoder(spectrum_rep)
            spectrum_embed_uncond = torch.zeros_like(spectrum_embed_cond)

            step_size = self.n_timesteps // n_steps
            timesteps = list(range(0, self.n_timesteps, step_size))[::-1]

            x = torch.randn(total_samples, self.structure_dim, device=spectrum.device)

            for i, t in enumerate(timesteps):
                t_tensor = torch.full((total_samples,), t, device=x.device, dtype=torch.float)

                # Predict noise with and without conditioning
                noise_cond = self.noise_predictor(x, t_tensor, spectrum_embed_cond)
                noise_uncond = self.noise_predictor(x, t_tensor, spectrum_embed_uncond)

                # Classifier-free guidance: interpolate
                noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

                alpha_bar_t = self.alphas_cumprod[t]
                x_0_pred = (x - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
                x_0_pred = torch.clamp(x_0_pred, -1, 1)

                if i < len(timesteps) - 1:
                    alpha_bar_next = self.alphas_cumprod[timesteps[i + 1]]
                else:
                    alpha_bar_next = torch.tensor(1.0, device=x.device)

                x = (torch.sqrt(alpha_bar_next) * x_0_pred +
                     torch.sqrt(1 - alpha_bar_next) * noise_pred)

            return torch.clamp(x, 0.0, 1.0)
        finally:
            if was_training:
                self.train()

    @staticmethod
    def loss_function(noise_pred: torch.Tensor, noise_true: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Simple MSE loss between predicted and true noise."""
        loss = F.mse_loss(noise_pred, noise_true)
        return {"loss": loss, "mse": loss}
