"""JumpReLU Sparse Autoencoder with Straight-Through Estimator (Rajamanoharan et al., 2024)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_sae import BaseSAE, SAEOutput


def _rectangle_kernel(u: torch.Tensor) -> torch.Tensor:
    """Unit-width rectangle KDE kernel K(u) = 1(|u| < 0.5)."""
    return ((u > -0.5) & (u < 0.5)).to(u.dtype)


def _reduce_leading_dims(tensor: torch.Tensor, target_ndim: int = 1) -> torch.Tensor:
    """Sum over all leading batch/sequence dimensions so shape matches ``(d_hidden,)``."""
    n_leading = tensor.ndim - target_ndim
    if n_leading <= 0:
        return tensor
    return tensor.sum(dim=tuple(range(n_leading)))


class _StepSTE(torch.autograd.Function):
    """Heaviside step function H(x - theta) with rectangle-kernel STE gradients."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        threshold: torch.Tensor,
        bandwidth: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = float(bandwidth)
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        kernel = _rectangle_kernel((x - threshold) / bandwidth) / bandwidth
        grad_x = kernel * grad_output
        grad_threshold = _reduce_leading_dims(-kernel * grad_output)
        return grad_x, grad_threshold, None


class _JumpReLUSTE(torch.autograd.Function):
    """JumpReLU activation x * H(x - theta) with STE gradients for theta."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        threshold: torch.Tensor,
        bandwidth: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = float(bandwidth)
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        x, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        grad_x = (x > threshold).to(x.dtype) * grad_output
        kernel = _rectangle_kernel((x - threshold) / bandwidth) / bandwidth
        grad_threshold = _reduce_leading_dims(-threshold * kernel * grad_output)
        return grad_x, grad_threshold, None


class JumpReLUSAE(BaseSAE):
    """JumpReLU Sparse Autoencoder with learnable per-feature thresholds ``theta``.

    Forward:
        pre_acts = W_enc (z - b_dec) + b_enc
        theta = exp(log_threshold) > 0
        h(z) = pre_acts * I(pre_acts > theta)
        z_hat = W_dec h(z) + b_dec

    Loss:
        L = MSE(z, z_hat) + (sparsity_coef * sparsity_scale) * E[||H_STE(pre_acts - theta)||_0]
    """

    variant: str = "jumprelu"

    def __init__(
        self,
        d_in: int,
        expansion_factor: int = 8,
        initial_threshold: float = 0.001,
        bandwidth: float = 0.001,
        sparsity_coef: float = 1.0e-3,
        tie_init: bool = True,
    ) -> None:
        super().__init__(d_in=d_in, expansion_factor=expansion_factor, tie_init=tie_init)
        if initial_threshold <= 0.0:
            raise ValueError(
                f"initial_threshold must be positive, got {initial_threshold}"
            )
        if bandwidth <= 0.0:
            raise ValueError(f"bandwidth must be positive, got {bandwidth}")
        if sparsity_coef < 0.0:
            raise ValueError(
                f"sparsity_coef must be non-negative, got {sparsity_coef}"
            )

        self.initial_threshold = float(initial_threshold)
        self.bandwidth = float(bandwidth)
        self.sparsity_coef = float(sparsity_coef)

        self.log_threshold = nn.Parameter(
            torch.full((self.d_hidden,), math.log(self.initial_threshold))
        )

    @property
    def threshold(self) -> torch.Tensor:
        """Positive per-feature JumpReLU thresholds ``theta = exp(log_threshold)``."""
        return torch.exp(self.log_threshold.clamp(min=-20.0, max=10.0))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre_acts = self.pre_activate(x)
        latents = _JumpReLUSTE.apply(pre_acts, self.threshold, self.bandwidth)
        return latents, pre_acts

    def forward(self, x: torch.Tensor, sparsity_scale: float = 1.0) -> SAEOutput:
        x_norm = self.scale_input(x)
        pre_acts = self.pre_activate_normalized(x_norm)
        theta = self.threshold
        latents = _JumpReLUSTE.apply(pre_acts, theta, self.bandwidth)
        x_hat_norm = self.decode_normalized(latents)
        x_hat = self.unscale_output(x_hat_norm)

        mse_loss = F.mse_loss(x_hat_norm, x_norm)
        l0_ste = _StepSTE.apply(pre_acts, theta, self.bandwidth).sum(dim=-1).mean()
        aux_loss = (self.sparsity_coef * float(sparsity_scale)) * l0_ste
        loss = mse_loss + aux_loss

        if self.training:
            self.update_activity_stats(latents)

        l0 = self.compute_l0(latents)
        with torch.no_grad():
            fvu = self.compute_fvu(x, x_hat)
            raw_mse = F.mse_loss(x_hat, x)
            mean_theta = theta.mean()

        return SAEOutput(
            x_hat=x_hat,
            latents=latents,
            pre_acts=pre_acts,
            loss=loss,
            mse_loss=mse_loss,
            aux_loss=aux_loss,
            l0=l0,
            metrics={
                "l0_ste": l0_ste.detach(),
                "mean_threshold": mean_theta,
                "raw_mse": raw_mse,
                "fvu": fvu,
            },
        )

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "initial_threshold": self.initial_threshold,
                "bandwidth": self.bandwidth,
                "sparsity_coef": self.sparsity_coef,
            }
        )
        return cfg
