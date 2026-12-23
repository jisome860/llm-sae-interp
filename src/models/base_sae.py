"""Base Sparse Autoencoder (SAE) with unit-norm decoder constraints and gradient projection."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEOutput:
    """Structured output returned by all SAE variants."""

    x_hat: torch.Tensor
    latents: torch.Tensor
    pre_acts: torch.Tensor
    loss: torch.Tensor
    mse_loss: torch.Tensor
    aux_loss: torch.Tensor
    l0: torch.Tensor
    metrics: dict[str, torch.Tensor] = field(default_factory=dict)


class BaseSAE(nn.Module, ABC):
    """Abstract base class for Sparse Autoencoders.

    Decoder weight matrix ``W_dec`` has shape ``(d_in, d_hidden)``, so each column
    ``W_dec[:, i]`` represents the unit-norm dictionary feature direction ``d_i``
    in residual stream space ``R^{d_in}``.
    """

    variant: str = "base"

    def __init__(
        self,
        d_in: int,
        expansion_factor: int = 8,
        tie_init: bool = True,
    ) -> None:
        super().__init__()
        if d_in <= 0:
            raise ValueError(f"d_in must be positive, got {d_in}")
        if expansion_factor <= 0:
            raise ValueError(f"expansion_factor must be positive, got {expansion_factor}")

        self.d_in = int(d_in)
        self.expansion_factor = int(expansion_factor)
        self.d_hidden = self.d_in * self.expansion_factor
        self.tie_init = bool(tie_init)

        # Encoder: pre_acts = W_enc (x - b_dec) + b_enc
        self.W_enc = nn.Parameter(torch.empty(self.d_hidden, self.d_in))
        self.b_enc = nn.Parameter(torch.zeros(self.d_hidden))

        # Decoder: x_hat = W_dec @ latents + b_dec (columns of W_dec are feature directions)
        self.W_dec = nn.Parameter(torch.empty(self.d_in, self.d_hidden))
        self.b_dec = nn.Parameter(torch.zeros(self.d_in))

        # Global RMS input scaling factor (saved in checkpoint; 1.0 = identity)
        self.register_buffer(
            "input_scale",
            torch.ones((), dtype=torch.float32),
        )

        # Per-feature inactivity tracking buffers (for dead-latent monitoring and AuxK revival)
        self.register_buffer(
            "tokens_since_active",
            torch.zeros(self.d_hidden, dtype=torch.long),
        )
        self.register_buffer(
            "total_tokens_seen",
            torch.zeros((), dtype=torch.long),
        )

        self._init_weights(tie_init=self.tie_init)

    def _init_weights(self, tie_init: bool = True) -> None:
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        self.normalize_decoder_weights()

        if tie_init:
            with torch.no_grad():
                self.W_enc.copy_(self.W_dec.T)
        else:
            nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))

        nn.init.zeros_(self.b_enc)
        nn.init.zeros_(self.b_dec)

    @torch.no_grad()
    def set_input_scale_from_activations(
        self,
        acts: torch.Tensor,
        eps: float = 1e-6,
    ) -> float:
        """Estimate and store global per-element RMS scale ``sqrt(mean(x^2))``."""
        rms = acts.detach().to(dtype=torch.float32).pow(2).mean().sqrt().clamp_min(eps)
        self.input_scale.fill_(float(rms.item()))
        return float(self.input_scale.item())

    def scale_input(self, x: torch.Tensor) -> torch.Tensor:
        """Scale raw residual-stream activations into RMS-normalized SAE space."""
        return x / self.input_scale.to(device=x.device, dtype=x.dtype)

    def unscale_output(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Map RMS-normalized reconstructions back to original residual-stream scale."""
        return x_norm * self.input_scale.to(device=x_norm.device, dtype=x_norm.dtype)

    def pre_activate(self, x: torch.Tensor) -> torch.Tensor:
        """Compute pre-activation encoder projections ``W_enc (x_norm - b_dec) + b_enc``."""
        x_norm = self.scale_input(x)
        return F.linear(x_norm - self.b_dec, self.W_enc, self.b_enc)

    def pre_activate_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Compute pre-activations from already-scaled inputs ``x_norm``."""
        return F.linear(x_norm - self.b_dec, self.W_enc, self.b_enc)

    @abstractmethod
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input activations into sparse latents.

        Returns:
            A tuple ``(latents, pre_acts)`` each of shape ``(..., d_hidden)``.
        """

    def decode_normalized(self, latents: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations in RMS-normalized space."""
        return F.linear(latents, self.W_dec, self.b_dec)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Reconstruct residual-stream activations in original unscaled space."""
        return self.unscale_output(self.decode_normalized(latents))

    @abstractmethod
    def forward(self, x: torch.Tensor, sparsity_scale: float = 1.0) -> SAEOutput:
        """Run a full encode-decode pass and compute losses and diagnostics."""

    @torch.no_grad()
    def normalize_decoder_weights(self, eps: float = 1e-8) -> None:
        """Normalize every column of ``W_dec`` to unit L2 norm."""
        norms = self.W_dec.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
        self.W_dec.div_(norms)

    @torch.no_grad()
    def remove_parallel_decoder_grad(self, eps: float = 1e-8) -> None:
        """Project out gradient components parallel to each decoder column.

        Must be called after ``loss.backward()`` and before ``optimizer.step()``.
        """
        if self.W_dec.grad is None:
            return
        unit_dec = self.W_dec / self.W_dec.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
        parallel_comp = (self.W_dec.grad * unit_dec).sum(dim=0, keepdim=True) * unit_dec
        self.W_dec.grad.sub_(parallel_comp)

    @torch.no_grad()
    def update_activity_stats(self, latents: torch.Tensor) -> None:
        """Update per-feature token inactivity counters from a batch of sparse latents."""
        flat = latents.detach().reshape(-1, self.d_hidden)
        n_tokens = flat.shape[0]
        if n_tokens == 0:
            return
        fired = (flat > 0).any(dim=0)
        self.tokens_since_active.add_(n_tokens)
        self.tokens_since_active.masked_fill_(fired, 0)
        self.total_tokens_seen.add_(n_tokens)

    @torch.no_grad()
    def reset_activity_stats(self) -> None:
        """Reset dead-feature tracking counters."""
        self.tokens_since_active.zero_()
        self.total_tokens_seen.zero_()

    def dead_latent_mask(self, dead_token_threshold: int) -> torch.Tensor:
        """Return boolean mask of shape ``(d_hidden,)`` for currently dead latents."""
        return self.tokens_since_active >= int(dead_token_threshold)

    @torch.no_grad()
    def get_decoder_direction(self, feature_idx: int, eps: float = 1e-8) -> torch.Tensor:
        """Return unit-normalized decoder vector ``d_i`` (``||d_i||_2 = 1``)."""
        vec = self.W_dec[:, feature_idx]
        return vec / vec.norm(p=2).clamp_min(eps)

    @torch.no_grad()
    def get_steering_direction(
        self,
        feature_idx: int,
        scale_by_input_rms: bool = True,
        eps: float = 1e-8,
    ) -> torch.Tensor:
        """Return decoder direction optionally scaled by ``input_scale`` for residual steering."""
        unit_vec = self.get_decoder_direction(feature_idx, eps=eps)
        if scale_by_input_rms:
            return unit_vec * self.input_scale.to(device=unit_vec.device, dtype=unit_vec.dtype)
        return unit_vec

    @staticmethod
    def compute_l0(latents: torch.Tensor) -> torch.Tensor:
        """Average number of active (strictly positive) features per token."""
        return (latents > 0).to(latents.dtype).sum(dim=-1).mean()

    @staticmethod
    def compute_fvu(x: torch.Tensor, x_hat: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Fraction of Variance Unexplained (FVU) across a batch of activations."""
        x_flat = x.reshape(-1, x.shape[-1])
        x_hat_flat = x_hat.reshape(-1, x_hat.shape[-1])
        recon_mse_per_token = (x_flat - x_hat_flat).pow(2).sum(dim=-1).mean()
        total_var_per_token = (
            (x_flat - x_flat.mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean()
        )
        return recon_mse_per_token / total_var_per_token.clamp_min(eps)

    def get_config(self) -> dict[str, Any]:
        """Return serializable model configuration."""
        return {
            "variant": self.variant,
            "d_in": self.d_in,
            "expansion_factor": self.expansion_factor,
            "tie_init": self.tie_init,
        }

    def save_checkpoint(
        self,
        path: str | Path,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Save SAE weights, architecture config, and optional metadata."""
        ckpt_path = Path(path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "variant": self.variant,
            "config": self.get_config(),
            "state_dict": self.state_dict(),
        }
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, ckpt_path)
        return ckpt_path
