"""Standard ReLU + L1 Sparse Autoencoder (baseline)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .base_sae import BaseSAE, SAEOutput


class L1SAE(BaseSAE):
    """Standard ReLU + L1 Sparse Autoencoder.

    Forward:
        h(z) = ReLU(W_enc (z - b_dec) + b_enc)
        z_hat = W_dec h(z) + b_dec

    Loss:
        L = MSE(z, z_hat) + (l1_coef * sparsity_scale) * E[||h(z)||_1]
    """

    variant: str = "l1"

    def __init__(
        self,
        d_in: int,
        expansion_factor: int = 8,
        l1_coef: float = 5.0e-3,
        tie_init: bool = True,
        enc_init_scale: float = 0.1,
    ) -> None:
        super().__init__(d_in=d_in, expansion_factor=expansion_factor, tie_init=tie_init)
        if l1_coef < 0.0:
            raise ValueError(f"l1_coef must be non-negative, got {l1_coef}")
        if enc_init_scale <= 0.0:
            raise ValueError(f"enc_init_scale must be positive, got {enc_init_scale}")
        self.l1_coef = float(l1_coef)
        self.enc_init_scale = float(enc_init_scale)
        if self.enc_init_scale != 1.0:
            with torch.no_grad():
                self.W_enc.mul_(self.enc_init_scale)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre_acts = self.pre_activate(x)
        latents = F.relu(pre_acts)
        return latents, pre_acts

    def forward(self, x: torch.Tensor, sparsity_scale: float = 1.0) -> SAEOutput:
        x_norm = self.scale_input(x)
        pre_acts = self.pre_activate_normalized(x_norm)
        latents = F.relu(pre_acts)
        x_hat_norm = self.decode_normalized(latents)
        x_hat = self.unscale_output(x_hat_norm)

        mse_loss = F.mse_loss(x_hat_norm, x_norm)
        l1_norm = latents.abs().sum(dim=-1).mean()
        effective_l1_coef = self.l1_coef * float(sparsity_scale)
        aux_loss = effective_l1_coef * l1_norm
        loss = mse_loss + aux_loss

        if self.training:
            self.update_activity_stats(latents)

        l0 = self.compute_l0(latents)
        with torch.no_grad():
            fvu = self.compute_fvu(x, x_hat)
            raw_mse = F.mse_loss(x_hat, x)

        return SAEOutput(
            x_hat=x_hat,
            latents=latents,
            pre_acts=pre_acts,
            loss=loss,
            mse_loss=mse_loss,
            aux_loss=aux_loss,
            l0=l0,
            metrics={
                "l1_norm": l1_norm.detach(),
                "raw_mse": raw_mse,
                "fvu": fvu,
            },
        )

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg["l1_coef"] = self.l1_coef
        cfg["enc_init_scale"] = self.enc_init_scale
        return cfg
