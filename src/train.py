"""Unified SAE training entrypoint supporting L1, TopK (+AuxK), and JumpReLU variants.

Supports:
- ``--debug`` mode for fast local 8GB VRAM verification (< 2 min on RTX 4060).
- Full Kaggle T4 / local GPU training with checkpointing and ``--resume`` continuation.
- CLI overrides for ablation sweeps (variant, expansion_factor, k, l1_coef, sparsity_coef).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm

# Allow running both `python src/train.py` and `python -m src.train`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.activation_store import (
    StreamingActivationStore,
    build_streaming_splits,
    collect_validation_activations,
    load_base_model_and_tokenizer,
    resolve_device,
)
from src.models import BaseSAE, build_sae

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sae.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply ``--debug`` preset and explicit CLI overrides to the loaded YAML config."""
    cfg = copy.deepcopy(cfg)

    if args.debug:
        dbg = cfg.get("debug", {})
        cfg["data"]["train_tokens"] = int(dbg.get("train_tokens", 50_000))
        cfg["data"]["val_tokens"] = int(dbg.get("val_tokens", 10_000))
        cfg["data"]["shuffle_buffer_docs"] = int(dbg.get("shuffle_buffer_docs", 200))
        cfg["data"]["seq_len"] = int(dbg.get("seq_len", 128))
        cfg["data"]["model_batch_size"] = int(dbg.get("model_batch_size", 4))
        cfg["data"]["activation_buffer_size"] = int(
            dbg.get("activation_buffer_size", 8192)
        )
        cfg["training"]["batch_size"] = int(dbg.get("batch_size", 512))
        if "lr" in dbg:
            cfg["training"]["lr"] = float(dbg["lr"])
        cfg["training"]["lr_warmup_steps"] = int(dbg.get("lr_warmup_steps", 10))
        cfg["training"]["log_every_steps"] = int(dbg.get("log_every_steps", 10))
        cfg["training"]["eval_every_steps"] = int(dbg.get("eval_every_steps", 25))
        cfg["training"]["checkpoint_every_steps"] = int(
            dbg.get("checkpoint_every_steps", 50)
        )
        cfg["sae"]["topk"]["dead_token_threshold"] = int(
            dbg.get("dead_token_threshold", 8192)
        )
        cfg["sae"]["l1"]["l1_warmup_steps"] = int(dbg.get("l1_warmup_steps", 20))
        cfg["sae"]["jumprelu"]["sparsity_warmup_steps"] = int(
            dbg.get("sparsity_warmup_steps", 20)
        )

    if args.variant is not None:
        cfg["sae"]["variant"] = args.variant.lower()
    if args.expansion_factor is not None:
        cfg["sae"]["expansion_factor"] = int(args.expansion_factor)
    if args.k is not None:
        cfg["sae"]["topk"]["k"] = int(args.k)
    if args.l1_coef is not None:
        cfg["sae"]["l1"]["l1_coef"] = float(args.l1_coef)
    if args.sparsity_coef is not None:
        cfg["sae"]["jumprelu"]["sparsity_coef"] = float(args.sparsity_coef)
    if args.train_tokens is not None:
        cfg["data"]["train_tokens"] = int(args.train_tokens)
    if args.layer_idx is not None:
        cfg["base_model"]["layer_idx"] = int(args.layer_idx)
    if args.lr is not None:
        cfg["training"]["lr"] = float(args.lr)
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = int(args.batch_size)
    if args.load_in_4bit:
        cfg["base_model"]["load_in_4bit"] = True
    if args.save_dir is not None:
        cfg["paths"]["checkpoints_dir"] = str(args.save_dir)

    return cfg


def compute_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_ratio: float,
) -> float:
    """Linear warmup -> constant plateau -> linear cooldown over the final ``decay_ratio``."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    decay_steps = int(total_steps * decay_ratio)
    decay_start = max(warmup_steps, total_steps - decay_steps)
    if decay_steps > 0 and step >= decay_start:
        remaining = max(0, total_steps - step)
        return max(0.05, float(remaining) / float(decay_steps))
    return 1.0


def compute_sparsity_scale(step: int, variant: str, sae_cfg: dict[str, Any]) -> float:
    """Linear warmup for L1 / JumpReLU sparsity penalty; 1.0 for TopK."""
    if variant == "l1":
        warmup = int(sae_cfg.get("l1", {}).get("l1_warmup_steps", 0))
    elif variant == "jumprelu":
        warmup = int(sae_cfg.get("jumprelu", {}).get("sparsity_warmup_steps", 0))
    else:
        return 1.0

    if warmup <= 0 or step >= warmup:
        return 1.0
    return float(step + 1) / float(warmup)


@torch.no_grad()
def evaluate_on_activations(
    sae: BaseSAE,
    val_acts_cpu: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute validation MSE, L0, FVU, and Dead Latents (%) on held-out activations."""
    was_training = sae.training
    sae.eval()

    n_total = val_acts_cpu.shape[0]
    total_sq_err = 0.0
    total_l0_sum = 0.0
    ever_active = torch.zeros(sae.d_hidden, dtype=torch.bool, device=device)

    # First pass mean for FVU denominator
    val_mean = val_acts_cpu.to(dtype=torch.float32).mean(dim=0, keepdim=True)
    total_var = 0.0

    for start in range(0, n_total, batch_size):
        batch_cpu = val_acts_cpu[start : start + batch_size]
        x = batch_cpu.to(device=device, dtype=torch.float32, non_blocking=True)
        out = sae(x)

        bsz = x.shape[0]
        total_sq_err += (x - out.x_hat).pow(2).sum().item()
        total_l0_sum += (out.latents > 0).to(torch.float32).sum().item()
        ever_active |= (out.latents > 0).any(dim=0)

        x_centered = batch_cpu.to(dtype=torch.float32) - val_mean
        total_var += x_centered.pow(2).sum().item()

    val_mse = total_sq_err / (n_total * sae.d_in)
    input_scale = float(sae.input_scale.item())
    val_norm_mse = val_mse / max(input_scale * input_scale, 1e-12)
    val_l0 = total_l0_sum / n_total
    val_fvu = total_sq_err / max(total_var, 1e-8)
    val_dead_pct = 100.0 * (1.0 - ever_active.float().mean().item())

    if was_training:
        sae.train()

    return {
        "val_mse": val_mse,
        "val_norm_mse": val_norm_mse,
        "val_l0": val_l0,
        "val_fvu": val_fvu,
        "val_dead_pct": val_dead_pct,
    }


def make_run_name(cfg: dict[str, Any], debug: bool) -> str:
    variant = cfg["sae"]["variant"]
    layer_idx = cfg["base_model"]["layer_idx"]
    exp = cfg["sae"]["expansion_factor"]
    parts = [variant, f"L{layer_idx}", f"x{exp}"]
    if variant == "topk":
        parts.append(f"k{cfg['sae']['topk']['k']}")
    elif variant == "l1":
        parts.append(f"a{cfg['sae']['l1']['l1_coef']:.1e}")
    elif variant == "jumprelu":
        parts.append(f"s{cfg['sae']['jumprelu']['sparsity_coef']:.1e}")
    if debug:
        parts.append("debug")
    return "_".join(parts)


def save_training_checkpoint(
    path: Path,
    sae: BaseSAE,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    tokens_seen: int,
    best_val_mse: float,
    cfg: dict[str, Any],
    include_optimizer: bool = False,
) -> Path:
    extra: dict[str, Any] = {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_mse": best_val_mse,
        "full_config": cfg,
    }
    if include_optimizer and optimizer is not None:
        extra["optimizer_state_dict"] = optimizer.state_dict()
    return sae.save_checkpoint(path, extra=extra)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sparse Autoencoders on LLM residual streams.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--variant",
        type=str,
        choices=["l1", "topk", "jumprelu"],
        default=None,
        help="Override SAE variant.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable fast local 8GB VRAM smoke-test mode (50k train tokens).",
    )
    parser.add_argument("--expansion-factor", type=int, default=None, help="Override expansion factor (e.g. 4, 8, 16).")
    parser.add_argument("--k", type=int, default=None, help="Override TopK k (e.g. 32, 64, 128).")
    parser.add_argument("--l1-coef", type=float, default=None, help="Override L1 sparsity coefficient.")
    parser.add_argument("--sparsity-coef", type=float, default=None, help="Override JumpReLU sparsity coefficient.")
    parser.add_argument("--train-tokens", type=int, default=None, help="Override total training tokens.")
    parser.add_argument("--layer-idx", type=int, default=None, help="Override target transformer layer index.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override SAE token batch size.")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base LLM in 4-bit quantization.")
    parser.add_argument("--run-name", type=str, default=None, help="Custom run name for checkpoints and logs.")
    parser.add_argument("--save-dir", type=str, default=None, help="Override checkpoints output directory.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume training from.")
    parser.add_argument("--device", type=str, default=None, help="Explicit device override (e.g. cuda, cpu).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    device = resolve_device(args.device)
    variant = cfg["sae"]["variant"]
    run_name = args.run_name or make_run_name(cfg, debug=args.debug)

    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"]) / run_name
    eval_logs_dir = Path(cfg["paths"]["eval_logs_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eval_logs_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl_path = eval_logs_dir / f"{run_name}_train_log.jsonl"

    logger.info(
        "Starting run '%s' | variant=%s | model=%s | layer=%d | device=%s | debug=%s",
        run_name,
        variant,
        cfg["base_model"]["name"],
        cfg["base_model"]["layer_idx"],
        device,
        args.debug,
    )

    # 1. Load frozen base LLM and auto-detect residual stream width
    base_model, tokenizer, model_dtype = load_base_model_and_tokenizer(cfg["base_model"], device=device)
    d_in = int(base_model.config.hidden_size)
    cfg["sae"]["d_in"] = d_in
    logger.info("Base model loaded (%s, hidden_size=%d).", model_dtype, d_in)

    # 2. Build non-overlapping validation and streaming training token splits
    val_tokens = int(cfg["data"]["val_tokens"])
    skip_first_token = bool(cfg["data"].get("skip_first_token", True))
    max_norm_ratio = cfg["data"].get("max_norm_ratio", 5.0)
    if max_norm_ratio is not None:
        max_norm_ratio = float(max_norm_ratio)
    val_chunks, train_chunk_iter = build_streaming_splits(
        cfg["data"], tokenizer=tokenizer, val_tokens=val_tokens, seed=seed
    )
    logger.info(
        "Collecting validation activations (%d tokens, skip_first_token=%s, max_norm_ratio=%s)...",
        val_tokens,
        skip_first_token,
        max_norm_ratio,
    )
    val_acts_cpu = collect_validation_activations(
        model=base_model,
        val_chunks=val_chunks,
        layer_idx=int(cfg["base_model"]["layer_idx"]),
        model_device=device,
        model_batch_size=int(cfg["data"]["model_batch_size"]),
        max_tokens=val_tokens,
        store_dtype=torch.float16,
        skip_first_token=skip_first_token,
        max_norm_ratio=max_norm_ratio,
    )
    logger.info("Validation activations ready: shape=%s", tuple(val_acts_cpu.shape))

    # 3. Initialize streaming activation store
    train_batch_size = int(cfg["training"]["batch_size"])
    train_tokens = int(cfg["data"]["train_tokens"])
    total_steps = max(1, math.ceil(train_tokens / train_batch_size))

    act_store = StreamingActivationStore(
        model=base_model,
        layer_idx=int(cfg["base_model"]["layer_idx"]),
        token_chunk_iter=train_chunk_iter,
        model_device=device,
        sae_device=device,
        model_batch_size=int(cfg["data"]["model_batch_size"]),
        sae_batch_size=train_batch_size,
        buffer_size=int(cfg["data"]["activation_buffer_size"]),
        buffer_dtype=torch.float16,
        skip_first_token=skip_first_token,
        max_norm_ratio=max_norm_ratio,
        seed=seed,
    )

    # 4. Build SAE in float32 for numerical stability & optimizer
    sae = build_sae(cfg["sae"], d_in=d_in, variant=variant).to(device=device, dtype=torch.float32)
    base_lr = float(cfg["training"]["lr"])
    betas = tuple(float(b) for b in cfg["training"].get("betas", [0.9, 0.999]))
    weight_decay = float(cfg["training"].get("weight_decay", 0.0))
    grad_clip_norm = float(cfg["training"].get("grad_clip_norm", 1.0))

    optimizer = torch.optim.Adam(
        sae.parameters(),
        lr=base_lr,
        betas=betas,
        weight_decay=weight_decay,
    )

    start_step = 0
    tokens_seen = 0
    best_val_mse = float("inf")

    if args.resume:
        resume_path = Path(args.resume)
        logger.info("Resuming training from checkpoint: %s", resume_path)
        payload = torch.load(resume_path, map_location=device, weights_only=False)
        state_dict = dict(payload["state_dict"])
        if "input_scale" not in state_dict:
            state_dict["input_scale"] = torch.ones((), dtype=torch.float32)
        sae.load_state_dict(state_dict)
        extra = payload.get("extra", {})
        if "optimizer_state_dict" in extra:
            optimizer.load_state_dict(extra["optimizer_state_dict"])
        start_step = int(extra.get("step", 0))
        tokens_seen = int(extra.get("tokens_seen", start_step * train_batch_size))
        best_val_mse = float(extra.get("best_val_mse", float("inf")))
        logger.info("Resumed at step=%d, tokens_seen=%d, best_val_mse=%.6f", start_step, tokens_seen, best_val_mse)
    else:
        # Estimate global RMS input scale and initialize b_dec in normalized space
        with torch.no_grad():
            sample_acts = val_acts_cpu[: min(8192, val_acts_cpu.shape[0])].to(
                device=device, dtype=torch.float32
            )
            if bool(cfg["sae"].get("normalize_input", True)):
                rms_scale = sae.set_input_scale_from_activations(sample_acts)
                logger.info("Initialized SAE global RMS input_scale = %.4f", rms_scale)
            init_mean = sae.scale_input(sample_acts).mean(dim=0)
            sae.b_dec.copy_(init_mean)

    lr_warmup_steps = int(cfg["training"].get("lr_warmup_steps", 500))
    lr_decay_ratio = float(cfg["training"].get("lr_decay_ratio", 0.2))
    log_every = max(1, int(cfg["training"].get("log_every_steps", 50)))
    eval_every = max(1, int(cfg["training"].get("eval_every_steps", 500)))
    ckpt_every = max(1, int(cfg["training"].get("checkpoint_every_steps", 1000)))

    logger.info(
        "SAE initialized: %s (d_in=%d, d_hidden=%d, params=%.2fM) | total_steps=%d | batch_size=%d",
        sae.__class__.__name__,
        sae.d_in,
        sae.d_hidden,
        sum(p.numel() for p in sae.parameters()) / 1e6,
        total_steps,
        train_batch_size,
    )

    sae.train()
    t_start = time.time()
    pbar = tqdm(range(start_step, total_steps), initial=start_step, total=total_steps, desc=run_name)

    with log_jsonl_path.open("a", encoding="utf-8") as log_f:
        for step in pbar:
            try:
                x = act_store.next_batch()
            except StopIteration:
                logger.warning("Training stream exhausted early at step %d.", step)
                break

            # Update learning rate schedule
            lr_scale = compute_lr_scale(step, total_steps, lr_warmup_steps, lr_decay_ratio)
            current_lr = base_lr * lr_scale
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            sparsity_scale = compute_sparsity_scale(step, variant, cfg["sae"])

            optimizer.zero_grad(set_to_none=True)
            out = sae(x, sparsity_scale=sparsity_scale)
            out.loss.backward()

            # Core SAE geometric constraint: remove gradient parallel to decoder columns
            sae.remove_parallel_decoder_grad()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(sae.parameters(), grad_clip_norm)

            optimizer.step()
            # Core SAE geometric constraint: re-normalize decoder columns to unit L2 norm
            sae.normalize_decoder_weights()

            tokens_seen += x.shape[0]
            step_num = step + 1

            should_log = (step_num % log_every == 0) or (step_num == 1) or (step_num == total_steps)
            should_eval = (step_num % eval_every == 0) or (step_num == total_steps)
            should_ckpt = (step_num % ckpt_every == 0) or (step_num == total_steps)

            if should_log or should_eval:
                record: dict[str, Any] = {
                    "step": step_num,
                    "tokens_seen": tokens_seen,
                    "lr": current_lr,
                    "sparsity_scale": sparsity_scale,
                    "loss": float(out.loss.item()),
                    "mse_loss": float(out.mse_loss.item()),
                    "aux_loss": float(out.aux_loss.item()),
                    "l0": float(out.l0.item()),
                    "elapsed_sec": round(time.time() - t_start, 2),
                }
                for m_key, m_val in out.metrics.items():
                    record[m_key] = float(m_val.item())

                if should_eval:
                    val_metrics = evaluate_on_activations(
                        sae=sae,
                        val_acts_cpu=val_acts_cpu,
                        batch_size=train_batch_size,
                        device=device,
                    )
                    record.update(val_metrics)
                    if val_metrics["val_mse"] < best_val_mse:
                        best_val_mse = val_metrics["val_mse"]
                        save_training_checkpoint(
                            ckpt_dir / "best.pt",
                            sae=sae,
                            optimizer=None,
                            step=step_num,
                            tokens_seen=tokens_seen,
                            best_val_mse=best_val_mse,
                            cfg=cfg,
                            include_optimizer=False,
                        )
                    logger.info(
                        "Step %d/%d | tokens=%d | train_nmse=%.4f l0=%.1f | val_nmse=%.4f (raw=%.2f) val_fvu=%.4f val_l0=%.1f val_dead=%.1f%%",
                        step_num,
                        total_steps,
                        tokens_seen,
                        record["mse_loss"],
                        record["l0"],
                        val_metrics["val_norm_mse"],
                        val_metrics["val_mse"],
                        val_metrics["val_fvu"],
                        val_metrics["val_l0"],
                        val_metrics["val_dead_pct"],
                    )

                pbar.set_postfix(
                    mse=f"{record['mse_loss']:.4f}",
                    l0=f"{record['l0']:.1f}",
                    fvu=f"{record.get('fvu', 0.0):.3f}",
                )
                log_f.write(json.dumps(record) + "\n")
                log_f.flush()

            if should_ckpt and not args.debug:
                save_training_checkpoint(
                    ckpt_dir / "latest.pt",
                    sae=sae,
                    optimizer=optimizer,
                    step=step_num,
                    tokens_seen=tokens_seen,
                    best_val_mse=best_val_mse,
                    cfg=cfg,
                    include_optimizer=True,
                )

    final_path = save_training_checkpoint(
        ckpt_dir / "final.pt",
        sae=sae,
        optimizer=None,
        step=total_steps,
        tokens_seen=tokens_seen,
        best_val_mse=best_val_mse,
        cfg=cfg,
        include_optimizer=False,
    )
    elapsed = time.time() - t_start
    logger.info(
        "Training finished in %.1fs | tokens_seen=%d | best_val_mse=%.6f | saved=%s",
        elapsed,
        tokens_seen,
        best_val_mse,
        final_path,
    )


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
