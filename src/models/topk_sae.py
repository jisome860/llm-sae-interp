"""TopK Sparse Autoencoder with AuxK dead-latent revival loss (Gao et al., 2024)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .base_sae import BaseSAE, SAEOutput


class TopKSAE(BaseSAE):
    """TopK-SAE with AuxK auxiliary loss for reviving dead latents.

    Forward:
        pre_acts = W_enc (z - b_dec) + b_enc
        h(z) = TopK(ReLU(pre_acts), k)
        z_hat = W_dec h(z) + b_dec

    AuxK loss:
        For features inactive for at least ``dead_token_threshold`` tokens, selects
        the top ``auxk_k`` dead features to reconstruct the detached residual
        ``e = z - z_hat.detach()`` without bias:
        L_aux = MSE(e, W_dec[:, dead] @ TopK(ReLU(pre_acts[:, dead]), auxk_k))
    """

    variant: str = "topk"

    def __init__(
        self,
        d_in: int,
        expansion_factor: int = 8,
        k: int = 64,
        auxk_k: int | None = 512,
        auxk_coef: float = 1.0 / 32.0,
        dead_token_threshold: int = 2_000_000,
        tie_init: bool = True,
    ) -> None:
        super().__init__(d_in=d_in, expansion_factor=expansion_factor, tie_init=tie_init)
        if not (1 <= k <= self.d_hidden):
            raise ValueError(f"k must be in [1, {self.d_hidden}], got {k}")
        if auxk_coef < 0.0:
            raise ValueError(f"auxk_coef must be non-negative, got {auxk_coef}")
        if dead_token_threshold <= 0:
            raise ValueError(
                f"dead_token_threshold must be positive, got {dead_token_threshold}"
            )

        self.k = int(k)
        default_auxk = min(512, self.d_hidden)
        self.auxk_k = min(int(auxk_k) if auxk_k is not None else default_auxk, self.d_hidden)
        if self.auxk_k < 1:
            raise ValueError(f"auxk_k must be >= 1, got {self.auxk_k}")
        self.auxk_coef = float(auxk_coef)
        self.dead_token_threshold = int(dead_token_threshold)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre_acts = self.pre_activate(x)
        relu_acts = F.relu(pre_acts)
        topk_vals, topk_idx = torch.topk(relu_acts, k=self.k, dim=-1)
        latents = torch.zeros_like(relu_acts).scatter_(-1, topk_idx, topk_vals)
        return latents, pre_acts

    def _compute_auxk_loss(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        pre_acts: torch.Tensor,
        dead_mask: torch.Tensor,
    ) -> torch.Tensor:
        dead_indices = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
        num_dead = dead_indices.numel()
        if num_dead == 0 or self.auxk_coef <= 0.0:
            return x.new_zeros(())

        k_aux = min(self.auxk_k, num_dead)
        dead_pre_acts = pre_acts.index_select(-1, dead_indices)
        dead_relu = F.relu(dead_pre_acts)
        aux_vals, aux_local_idx = torch.topk(dead_relu, k=k_aux, dim=-1)
        aux_latents = torch.zeros_like(dead_relu).scatter_(-1, aux_local_idx, aux_vals)

        dead_w_dec = self.W_dec.index_select(1, dead_indices)
        residual_hat = F.linear(aux_latents, dead_w_dec)
        residual_target = (x - x_hat).detach()
        return F.mse_loss(residual_hat, residual_target)

    def forward(self, x: torch.Tensor, sparsity_scale: float = 1.0) -> SAEOutput:
        x_norm = self.scale_input(x)
        pre_acts = self.pre_activate_normalized(x_norm)
        relu_acts = F.relu(pre_acts)
        topk_vals, topk_idx = torch.topk(relu_acts, k=self.k, dim=-1)
        latents = torch.zeros_like(relu_acts).scatter_(-1, topk_idx, topk_vals)
        x_hat_norm = self.decode_normalized(latents)
        x_hat = self.unscale_output(x_hat_norm)

        mse_loss = F.mse_loss(x_hat_norm, x_norm)

        if self.training:
            self.update_activity_stats(latents)

        dead_mask = self.dead_latent_mask(self.dead_token_threshold)
        auxk_mse = self._compute_auxk_loss(x_norm, x_hat_norm, pre_acts, dead_mask)
        aux_loss = (self.auxk_coef * float(sparsity_scale)) * auxk_mse
        loss = mse_loss + aux_loss

        l0 = self.compute_l0(latents)
        with torch.no_grad():
            fvu = self.compute_fvu(x, x_hat)
            raw_mse = F.mse_loss(x_hat, x)
            dead_frac = dead_mask.to(x.dtype).mean()

        return SAEOutput(
            x_hat=x_hat,
            latents=latents,
            pre_acts=pre_acts,
            loss=loss,
            mse_loss=mse_loss,
            aux_loss=aux_loss,
            l0=l0,
            metrics={
                "auxk_mse": auxk_mse.detach(),
                "dead_latents_frac": dead_frac,
                "raw_mse": raw_mse,
                "fvu": fvu,
            },
        )

    def get_config(self) -> dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "k": self.k,
                "auxk_k": self.auxk_k,
                "auxk_coef": self.auxk_coef,
                "dead_token_threshold": self.dead_token_threshold,
            }
        )
        return cfg
