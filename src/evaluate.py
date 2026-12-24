"""Stage 2 evaluation script for trained SAE checkpoints.

Computes and saves structured JSON/CSV metrics required by AGENTS.md:
- Reconstruction MSE (original residual-stream scale & normalized scale)
- Fraction of Variance Unexplained (FVU)
- L0 Sparsity (mean active features per token)
- Dead Latents (%) on the held-out validation set
- CE Loss Recovered (%) via forward-hook replacement vs. zero ablation
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.activation_store import (
    build_streaming_splits,
    collect_validation_activations,
    get_transformer_layers,
    load_base_model_and_tokenizer,
    resolve_device,
)
from src.models import BaseSAE, load_sae_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sae.evaluate")


@contextmanager
def patch_residual_stream(
    model: nn.Module,
    layer_idx: int,
    patch_fn: Callable[[torch.Tensor], torch.Tensor],
) -> Iterator[None]:
    """Attach a forward hook at ``layer_idx`` replacing ``resid_post`` with ``patch_fn(resid_post)``."""
    layers = get_transformer_layers(model)
    target_layer = layers[layer_idx]

    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, tuple):
            hidden = output[0]
            patched = patch_fn(hidden).to(dtype=hidden.dtype, device=hidden.device)
            return (patched,) + output[1:]
        patched = patch_fn(output).to(dtype=output.dtype, device=output.device)
        return patched

    handle = target_layer.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def evaluate_reconstruction_and_sparsity(
    sae: BaseSAE,
    val_acts_cpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate MSE, normalized MSE, FVU, L0 sparsity, and Dead Latents (%) on held-out activations."""
    sae.eval()
    n_total = val_acts_cpu.shape[0]
    d_in = sae.d_in

    total_sq_err = 0.0
    total_l0_sum = 0.0
    ever_active = torch.zeros(sae.d_hidden, dtype=torch.bool, device=device)

    val_mean = val_acts_cpu.to(dtype=torch.float32).mean(dim=0, keepdim=True)
    total_var = 0.0

    for start in range(0, n_total, batch_size):
        batch_cpu = val_acts_cpu[start : start + batch_size]
        x = batch_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
        out = sae(x)

        total_sq_err += (x - out.x_hat).pow(2).sum().item()
        total_l0_sum += (out.latents > 0).to(torch.float32).sum().item()
        ever_active |= (out.latents > 0).any(dim=0)

        x_centered = batch_cpu.to(dtype=torch.float32) - val_mean
        total_var += x_centered.pow(2).sum().item()

    mse = total_sq_err / (n_total * d_in)
    input_scale = float(getattr(sae, "input_scale", torch.tensor(1.0)).item())
    norm_mse = mse / max(input_scale * input_scale, 1e-12)
    fvu = total_sq_err / max(total_var, 1e-8)
    l0 = total_l0_sum / n_total
    active_features = int(ever_active.sum().item())
    dead_latents_pct = 100.0 * (1.0 - active_features / sae.d_hidden)

    return {
        "val_tokens": int(n_total),
        "mse": mse,
        "norm_mse": norm_mse,
        "input_scale": input_scale,
        "fvu": fvu,
        "l0": l0,
        "active_features": active_features,
        "total_features": int(sae.d_hidden),
        "dead_latents_pct": dead_latents_pct,
    }


@torch.inference_mode()
def compute_causal_lm_ce(
    model: nn.Module,
    val_chunks: list[torch.Tensor],
    device: torch.device,
    batch_size: int,
    max_batches: int,
    layer_idx: int | None = None,
    patch_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    skip_first_token: bool = True,
) -> float:
    """Compute average next-token cross-entropy loss over validation chunks."""
    total_nll = 0.0
    total_tokens = 0
    num_batches = min(max_batches, (len(val_chunks) + batch_size - 1) // batch_size)

    def _run_batches() -> None:
        nonlocal total_nll, total_tokens
        for b_idx in range(num_batches):
            batch_chunks = val_chunks[b_idx * batch_size : (b_idx + 1) * batch_size]
            input_ids = torch.stack(batch_chunks, dim=0).to(device, non_blocking=True)
            outputs = model(input_ids=input_ids, use_cache=False)
            start_pos = 1 if (skip_first_token and input_ids.shape[1] > 2) else 0
            logits = outputs.logits[:, start_pos:-1, :].float()
            targets = input_ids[:, start_pos + 1 :]
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            total_tokens += int(targets.numel())

    if patch_fn is not None and layer_idx is not None:
        with patch_residual_stream(model, layer_idx=layer_idx, patch_fn=patch_fn):
            _run_batches()
    else:
        _run_batches()

    return total_nll / max(total_tokens, 1)


@torch.inference_mode()
def evaluate_ce_loss_recovered(
    base_model: nn.Module,
    sae: BaseSAE,
    val_chunks: list[torch.Tensor],
    layer_idx: int,
    device: torch.device,
    model_batch_size: int,
    ce_eval_batches: int,
    skip_first_token: bool = True,
    max_norm_ratio: float | None = 5.0,
) -> dict[str, float]:
    """Compute original CE, SAE-patched CE, zero-ablated CE, and CE Loss Recovered (%)."""
    sae.eval()

    def _sae_patch(h: torch.Tensor) -> torch.Tensor:
        out = h.clone()
        start_pos = 1 if (skip_first_token and h.shape[1] > 1) else 0
        sub = h[:, start_pos:, :].float()
        if max_norm_ratio is not None and max_norm_ratio > 0.0:
            norms = sub.norm(p=2, dim=-1)
            med = norms.median().clamp_min(1e-6)
            normal_mask = norms <= (float(max_norm_ratio) * med)
            recon = sae(sub).x_hat
            patched_sub = torch.where(normal_mask.unsqueeze(-1), recon, sub)
        else:
            patched_sub = sae(sub).x_hat
        out[:, start_pos:, :] = patched_sub.to(dtype=h.dtype)
        return out

    def _zero_patch(h: torch.Tensor) -> torch.Tensor:
        out = h.clone()
        start_pos = 1 if (skip_first_token and h.shape[1] > 1) else 0
        sub = h[:, start_pos:, :]
        if max_norm_ratio is not None and max_norm_ratio > 0.0:
            norms = sub.float().norm(p=2, dim=-1)
            med = norms.median().clamp_min(1e-6)
            normal_mask = norms <= (float(max_norm_ratio) * med)
            patched_sub = torch.where(normal_mask.unsqueeze(-1), torch.zeros_like(sub), sub)
        else:
            patched_sub = torch.zeros_like(sub)
        out[:, start_pos:, :] = patched_sub
        return out

    logger.info("Computing baseline CE loss (%d batches)...", ce_eval_batches)
    ce_orig = compute_causal_lm_ce(
        base_model,
        val_chunks=val_chunks,
        device=device,
        batch_size=model_batch_size,
        max_batches=ce_eval_batches,
        skip_first_token=skip_first_token,
    )

    logger.info("Computing SAE-patched CE loss at layer %d...", layer_idx)
    ce_sae = compute_causal_lm_ce(
        base_model,
        val_chunks=val_chunks,
        device=device,
        batch_size=model_batch_size,
        max_batches=ce_eval_batches,
        layer_idx=layer_idx,
        patch_fn=_sae_patch,
        skip_first_token=skip_first_token,
    )

    logger.info("Computing zero-ablation CE loss at layer %d...", layer_idx)
    ce_zero = compute_causal_lm_ce(
        base_model,
        val_chunks=val_chunks,
        device=device,
        batch_size=model_batch_size,
        max_batches=ce_eval_batches,
        layer_idx=layer_idx,
        patch_fn=_zero_patch,
        skip_first_token=skip_first_token,
    )

    denom = ce_zero - ce_orig
    if abs(denom) < 1e-8:
        ce_recovered_pct = 0.0
    else:
        ce_recovered_pct = 100.0 * (ce_zero - ce_sae) / denom

    return {
        "ce_orig": ce_orig,
        "ce_sae": ce_sae,
        "ce_zero": ce_zero,
        "ce_diff": ce_sae - ce_orig,
        "ce_loss_recovered_pct": ce_recovered_pct,
        "ce_eval_batches": int(
            min(ce_eval_batches, (len(val_chunks) + model_batch_size - 1) // model_batch_size)
        ),
    }


def append_summary_csv(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a flat metrics row to an ablation summary CSV, creating header if needed."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "variant",
        "base_model",
        "layer_idx",
        "d_in",
        "d_hidden",
        "expansion_factor",
        "val_tokens",
        "mse",
        "norm_mse",
        "fvu",
        "l0",
        "dead_latents_pct",
        "ce_orig",
        "ce_sae",
        "ce_zero",
        "ce_diff",
        "ce_loss_recovered_pct",
        "checkpoint",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained SAE checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained SAE checkpoint (.pt).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Fallback YAML config if checkpoint does not embed full_config.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use fast local validation budget (10k tokens, 8 CE batches).",
    )
    parser.add_argument("--val-tokens", type=int, default=None, help="Override validation token count.")
    parser.add_argument("--ce-eval-batches", type=int, default=None, help="Override CE evaluation batch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override SAE eval batch size.")
    parser.add_argument("--output-json", type=str, default=None, help="Output JSON file path.")
    parser.add_argument("--summary-csv", type=str, default=None, help="Optional CSV file to append results.")
    parser.add_argument("--device", type=str, default=None, help="Explicit device override (cuda/cpu).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    device = resolve_device(args.device)

    ckpt_path = Path(args.checkpoint)
    sae, payload = load_sae_checkpoint(ckpt_path, map_location=device)
    sae = sae.to(device=device, dtype=torch.float32)
    sae.eval()

    extra = payload.get("extra", {})
    if "full_config" in extra:
        cfg = extra["full_config"]
    else:
        with Path(args.config).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    eval_cfg = cfg.get("evaluation", {})
    data_cfg = dict(cfg["data"])
    if args.debug:
        dbg = cfg.get("debug", {})
        val_tokens = int(args.val_tokens or dbg.get("val_tokens", 10_000))
        data_cfg["seq_len"] = int(dbg.get("seq_len", data_cfg.get("seq_len", 128)))
        data_cfg["shuffle_buffer_docs"] = int(
            dbg.get("shuffle_buffer_docs", 0)
        )
        model_batch_size = int(dbg.get("model_batch_size", 4))
        ce_eval_batches = int(args.ce_eval_batches or 8)
        sae_batch_size = int(args.batch_size or dbg.get("batch_size", 512))
    else:
        val_tokens = int(args.val_tokens or eval_cfg.get("val_tokens", 200_000))
        model_batch_size = int(data_cfg.get("model_batch_size", 8))
        ce_eval_batches = int(args.ce_eval_batches or eval_cfg.get("ce_eval_batches", 32))
        sae_batch_size = int(args.batch_size or cfg.get("training", {}).get("batch_size", 4096))

    layer_idx = int(cfg["base_model"]["layer_idx"])
    run_name = ckpt_path.parent.name

    logger.info(
        "Evaluating '%s' (%s) | checkpoint=%s | model=%s | layer=%d | device=%s",
        run_name,
        sae.variant,
        ckpt_path,
        cfg["base_model"]["name"],
        layer_idx,
        device,
    )

    seed = int(cfg.get("seed", 42))
    skip_first_token = bool(data_cfg.get("skip_first_token", True))
    max_norm_ratio = data_cfg.get("max_norm_ratio", 5.0)
    if max_norm_ratio is not None:
        max_norm_ratio = float(max_norm_ratio)
    base_model, tokenizer, _ = load_base_model_and_tokenizer(cfg["base_model"], device=device)
    val_chunks, _ = build_streaming_splits(
        data_cfg, tokenizer=tokenizer, val_tokens=val_tokens, seed=seed
    )

    val_acts_cpu = collect_validation_activations(
        model=base_model,
        val_chunks=val_chunks,
        layer_idx=layer_idx,
        model_device=device,
        model_batch_size=model_batch_size,
        max_tokens=val_tokens,
        store_dtype=torch.float16,
        skip_first_token=skip_first_token,
        max_norm_ratio=max_norm_ratio,
    )

    recon_metrics = evaluate_reconstruction_and_sparsity(
        sae=sae,
        val_acts_cpu=val_acts_cpu,
        batch_size=sae_batch_size,
        device=device,
    )
    ce_metrics = evaluate_ce_loss_recovered(
        base_model=base_model,
        sae=sae,
        val_chunks=val_chunks,
        layer_idx=layer_idx,
        device=device,
        model_batch_size=model_batch_size,
        ce_eval_batches=ce_eval_batches,
        skip_first_token=skip_first_token,
        max_norm_ratio=max_norm_ratio,
    )

    results: dict[str, Any] = {
        "run_name": run_name,
        "checkpoint": str(ckpt_path),
        "variant": sae.variant,
        "sae_config": sae.get_config(),
        "base_model": cfg["base_model"]["name"],
        "layer_idx": layer_idx,
        "d_in": sae.d_in,
        "d_hidden": sae.d_hidden,
        "expansion_factor": sae.expansion_factor,
        "step": extra.get("step"),
        "tokens_seen": extra.get("tokens_seen"),
        **recon_metrics,
        **ce_metrics,
        "eval_elapsed_sec": round(time.time() - t_start, 2),
    }

    eval_logs_dir = Path(cfg.get("paths", {}).get("eval_logs_dir", "outputs/eval_logs"))
    out_json = Path(args.output_json) if args.output_json else (eval_logs_dir / f"{run_name}_eval.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    if args.summary_csv:
        append_summary_csv(Path(args.summary_csv), results)

    logger.info(
        "Eval done in %.1fs | MSE=%.4f (norm=%.5f) | FVU=%.4f | L0=%.2f | Dead=%.2f%% | CE orig=%.4f sae=%.4f zero=%.4f | CE Recovered=%.2f%%",
        results["eval_elapsed_sec"],
        results["mse"],
        results["norm_mse"],
        results["fvu"],
        results["l0"],
        results["dead_latents_pct"],
        results["ce_orig"],
        results["ce_sae"],
        results["ce_zero"],
        results["ce_loss_recovered_pct"],
    )
    logger.info("Saved evaluation report to %s", out_json)


def _flush_and_exit_zero() -> None:
    """Flush all log handlers/streams and exit cleanly without blocking on HF streaming GC."""
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
    _flush_and_exit_zero()
