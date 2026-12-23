"""SAE model registry, factory builder, and checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .base_sae import BaseSAE, SAEOutput
from .jumprelu_sae import JumpReLUSAE
from .l1_sae import L1SAE
from .topk_sae import TopKSAE

SAE_REGISTRY: dict[str, type[BaseSAE]] = {
    "l1": L1SAE,
    "topk": TopKSAE,
    "jumprelu": JumpReLUSAE,
}


def build_sae(
    sae_cfg: dict[str, Any],
    d_in: int | None = None,
    variant: str | None = None,
) -> BaseSAE:
    """Instantiate an SAE variant from the ``sae`` section of ``configs/default.yaml``.

    Args:
        sae_cfg: Configuration dictionary (either the ``sae`` sub-dict or the full config).
        d_in: Optional override for residual stream dimension.
        variant: Optional override for SAE variant (``"l1"``, ``"topk"``, ``"jumprelu"``).
    """
    cfg = sae_cfg["sae"] if "sae" in sae_cfg else sae_cfg
    resolved_variant = (variant or cfg.get("variant", "topk")).lower()
    if resolved_variant not in SAE_REGISTRY:
        raise ValueError(
            f"Unknown SAE variant '{resolved_variant}'. Expected one of {sorted(SAE_REGISTRY)}"
        )

    resolved_d_in = int(d_in if d_in is not None else cfg["d_in"])
    expansion_factor = int(cfg.get("expansion_factor", 8))
    tie_init = bool(cfg.get("tie_init", True))

    if resolved_variant == "l1":
        sub = cfg.get("l1", {})
        return L1SAE(
            d_in=resolved_d_in,
            expansion_factor=expansion_factor,
            l1_coef=float(sub.get("l1_coef", 5.0e-3)),
            tie_init=tie_init,
        )

    if resolved_variant == "topk":
        sub = cfg.get("topk", {})
        return TopKSAE(
            d_in=resolved_d_in,
            expansion_factor=expansion_factor,
            k=int(sub.get("k", 64)),
            auxk_k=sub.get("auxk_k", 512),
            auxk_coef=float(sub.get("auxk_coef", 1.0 / 32.0)),
            dead_token_threshold=int(sub.get("dead_token_threshold", 2_000_000)),
            tie_init=tie_init,
        )

    if resolved_variant == "jumprelu":
        sub = cfg.get("jumprelu", {})
        return JumpReLUSAE(
            d_in=resolved_d_in,
            expansion_factor=expansion_factor,
            initial_threshold=float(sub.get("initial_threshold", 0.001)),
            bandwidth=float(sub.get("bandwidth", 0.001)),
            sparsity_coef=float(sub.get("sparsity_coef", 1.0e-3)),
            tie_init=tie_init,
        )

    raise AssertionError(f"Unhandled variant: {resolved_variant}")


def load_sae_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[BaseSAE, dict[str, Any]]:
    """Load any saved SAE checkpoint and return ``(model, checkpoint_payload)``."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    config = dict(payload["config"])
    variant = config.pop("variant", payload.get("variant", "")).lower()
    if variant not in SAE_REGISTRY:
        raise ValueError(f"Unsupported checkpoint variant '{variant}'")

    model_cls = SAE_REGISTRY[variant]
    model = model_cls(**config)
    state_dict = dict(payload["state_dict"])
    # Backwards compatibility for checkpoints saved before input_scale buffer was added
    if "input_scale" not in state_dict:
        state_dict["input_scale"] = torch.ones((), dtype=torch.float32)
    model.load_state_dict(state_dict)
    model.to(map_location)
    return model, payload


__all__ = [
    "SAEOutput",
    "BaseSAE",
    "L1SAE",
    "TopKSAE",
    "JumpReLUSAE",
    "SAE_REGISTRY",
    "build_sae",
    "load_sae_checkpoint",
]
