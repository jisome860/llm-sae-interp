"""Stage 4 Inference-Time Activation Steering via Forward Hook on Layer 16.

Applies additive intervention during autoregressive generation:
    z' = z + c * v_i
where v_i = sae.get_steering_direction(feature_idx, scale_by_input_rms=True)
automatically accounts for the SAE's stored RMS ``input_scale`` buffer.

Qwen3-1.7B compatibility:
    Uses plain-text fixed-prompt continuation (without chat templates) so Qwen3
    does not emit extraneous ``<think>...</think>`` reasoning chains that would
    confound qualitative and perplexity comparisons across steering strengths.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.activation_store import (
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
logger = logging.getLogger("sae.steering")

DEFAULT_PROMPTS: list[str] = [
    "In modern scientific research, one of the most important principles is that",
    "The historian opened the manuscript on the desk and noticed that",
    "When designing reliable software systems, engineers often emphasize",
]


@contextmanager
def steering_forward_hook(
    model: nn.Module,
    layer_idx: int,
    direction: torch.Tensor,
    coeff: float,
    skip_first_token_on_prefill: bool = True,
) -> Iterator[None]:
    """Attach an additive activation-steering hook ``z' = z + c * v`` at ``layer_idx``."""
    if abs(coeff) < 1e-12:
        yield
        return

    layers = get_transformer_layers(model)
    target_layer = layers[layer_idx]
    delta = (float(coeff) * direction).detach()

    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        d_cast = delta.to(device=hidden.device, dtype=hidden.dtype)

        # Preserve position-0 attention sink during multi-token prefill; steer all generated steps
        if skip_first_token_on_prefill and hidden.ndim == 3 and hidden.shape[1] > 1:
            steered = hidden.clone()
            steered[:, 1:, :] = steered[:, 1:, :] + d_cast
        else:
            steered = hidden + d_cast

        if is_tuple:
            return (steered,) + output[1:]
        return steered

    handle = target_layer.register_forward_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def compute_continuation_ppl(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> float:
    """Compute perplexity of the generated continuation under the unsteered base LLM."""
    if full_ids.shape[1] <= prompt_len + 1:
        return float("nan")
    outputs = model(input_ids=full_ids, use_cache=False)
    # Logits at position t predict token t+1; continuation tokens occupy [prompt_len : seq_len]
    start_logit = max(0, prompt_len - 1)
    logits = outputs.logits[:, start_logit:-1, :].float()
    targets = full_ids[:, start_logit + 1 :]
    nll = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        reduction="mean",
    ).item()
    return float(math.exp(min(nll, 20.0)))


@torch.inference_mode()
def generate_steered_continuation(
    model: nn.Module,
    tokenizer: Any,
    layer_idx: int,
    direction: torch.Tensor,
    prompt: str,
    coeff: float,
    max_new_tokens: int = 96,
    do_sample: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
) -> dict[str, Any]:
    """Run one steered continuation and measure its base-model fluency perplexity."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_len = int(input_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": bool(do_sample),
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    with steering_forward_hook(
        model=model,
        layer_idx=layer_idx,
        direction=direction,
        coeff=coeff,
        skip_first_token_on_prefill=True,
    ):
        output_ids = model.generate(**gen_kwargs)

    gen_ids = output_ids[0, prompt_len:]
    continuation = tokenizer.decode(gen_ids.tolist(), skip_special_tokens=True)
    ppl = compute_continuation_ppl(model, output_ids, prompt_len=prompt_len)

    return {
        "coeff": float(coeff),
        "prompt": prompt,
        "continuation": continuation,
        "full_text": prompt + continuation,
        "num_generated_tokens": int(gen_ids.shape[0]),
        "base_model_ppl": round(ppl, 3) if math.isfinite(ppl) else None,
    }


def load_autointerp_metadata(jsonl_path: str | Path | None) -> dict[int, dict[str, Any]]:
    """Optionally load feature explanations/F1 scores from a Stage 3 AutoInterp JSONL log."""
    meta: dict[int, dict[str, Any]] = {}
    if not jsonl_path:
        return meta
    p = Path(jsonl_path)
    if not p.exists():
        logger.warning("AutoInterp JSONL not found: %s", p)
        return meta
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    meta[int(rec["feature_id"])] = rec
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Activation steering sweep for trained SAE features.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained SAE checkpoint (.pt).")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Fallback YAML config.")
    parser.add_argument(
        "--features",
        type=int,
        nargs="+",
        default=None,
        help="List of SAE feature indices to steer (auto-picked from AutoInterp or top norm if omitted).",
    )
    parser.add_argument(
        "--autointerp-jsonl",
        type=str,
        default=None,
        help="Optional AutoInterp JSONL to attach explanations and auto-pick top-F1 features.",
    )
    parser.add_argument(
        "--coefficients",
        type=float,
        nargs="+",
        default=None,
        help="Steering strength coefficients c (default from configs/default.yaml).",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        nargs="+",
        default=None,
        help="Fixed plain-text continuation prompts.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max new tokens per continuation.")
    parser.add_argument("--greedy", action="store_true", help="Use deterministic greedy decoding.")
    parser.add_argument("--raw-unit-direction", action="store_true", help="Do not scale d_i by input_scale.")
    parser.add_argument("--debug", action="store_true", help="Fast local smoke test (2 features, 1 prompt, 64 tokens).")
    parser.add_argument("--output-json", type=str, default=None, help="Output JSON report path.")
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
    for p in sae.parameters():
        p.requires_grad_(False)

    extra = payload.get("extra", {})
    if "full_config" in extra:
        cfg = extra["full_config"]
    else:
        with Path(args.config).open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    steer_cfg = cfg.get("steering", {})
    seed = int(cfg.get("seed", 42))
    layer_idx = int(cfg["base_model"]["layer_idx"])
    run_name = ckpt_path.parent.name

    coefficients = (
        [float(c) for c in args.coefficients]
        if args.coefficients is not None
        else [float(c) for c in steer_cfg.get("coefficients", [-3.0, -1.5, 0.0, 1.5, 3.0])]
    )
    max_new_tokens = int(
        args.max_new_tokens
        if args.max_new_tokens is not None
        else (64 if args.debug else steer_cfg.get("max_new_tokens", 128))
    )
    temperature = float(steer_cfg.get("temperature", 0.7))
    top_p = float(steer_cfg.get("top_p", 0.9))
    do_sample = not args.greedy
    scale_by_rms = not args.raw_unit_direction

    prompts = list(args.prompts) if args.prompts else (DEFAULT_PROMPTS[:1] if args.debug else DEFAULT_PROMPTS)

    ai_meta = load_autointerp_metadata(args.autointerp_jsonl)
    if args.features is not None:
        feature_ids = [int(fid) for fid in args.features]
    elif ai_meta:
        ranked = sorted(ai_meta.values(), key=lambda r: (r["f1"], r["accuracy"], r["max_act"]), reverse=True)
        n_pick = 2 if args.debug else min(5, len(ranked))
        feature_ids = [int(r["feature_id"]) for r in ranked[:n_pick]]
    else:
        feature_ids = [0, 1] if args.debug else [0, 1, 2]

    for fid in feature_ids:
        if not (0 <= fid < sae.d_hidden):
            raise ValueError(f"Feature index {fid} out of range [0, {sae.d_hidden})")

    logger.info(
        "Steering sweep | run=%s | layer=%d | features=%s | coeffs=%s | scale_by_rms=%s (input_scale=%.3f)",
        run_name,
        layer_idx,
        feature_ids,
        coefficients,
        scale_by_rms,
        float(sae.input_scale.item()),
    )

    base_model, tokenizer, _ = load_base_model_and_tokenizer(cfg["base_model"], device=device)

    feature_reports: list[dict[str, Any]] = []
    for fid in feature_ids:
        direction = sae.get_steering_direction(fid, scale_by_input_rms=scale_by_rms).to(device=device)
        meta = ai_meta.get(fid, {})
        explanation = meta.get("explanation", "")
        logger.info("Steering Feature #%05d | dir_norm=%.3f | %s", fid, float(direction.norm().item()), explanation[:100])

        prompt_sweeps: list[dict[str, Any]] = []
        for p_idx, prompt in enumerate(prompts):
            runs: list[dict[str, Any]] = []
            for coeff in coefficients:
                res = generate_steered_continuation(
                    model=base_model,
                    tokenizer=tokenizer,
                    layer_idx=layer_idx,
                    direction=direction,
                    prompt=prompt,
                    coeff=coeff,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    seed=seed + p_idx,
                    device=device,
                )
                runs.append(res)
                logger.info(
                    "  feat=#%05d c=%+5.2f | PPL=%7s | %s",
                    fid,
                    coeff,
                    f"{res['base_model_ppl']:.2f}" if res["base_model_ppl"] is not None else "N/A",
                    res["continuation"].replace("\n", " ")[:95],
                )
            prompt_sweeps.append({"prompt": prompt, "sweep": runs})

        # Compute mean PPL per coefficient across prompts for convenient plotting
        mean_ppl_by_coeff: dict[str, float | None] = {}
        for coeff in coefficients:
            vals = [
                r["base_model_ppl"]
                for ps in prompt_sweeps
                for r in ps["sweep"]
                if abs(r["coeff"] - coeff) < 1e-9 and r["base_model_ppl"] is not None
            ]
            mean_ppl_by_coeff[str(coeff)] = round(sum(vals) / len(vals), 3) if vals else None

        feature_reports.append(
            {
                "feature_id": fid,
                "explanation": explanation,
                "autointerp_f1": meta.get("f1"),
                "autointerp_accuracy": meta.get("accuracy"),
                "direction_l2_norm": round(float(direction.norm().item()), 4),
                "mean_ppl_by_coeff": mean_ppl_by_coeff,
                "prompt_sweeps": prompt_sweeps,
            }
        )

    eval_logs_dir = Path(cfg.get("paths", {}).get("eval_logs_dir", "outputs/eval_logs"))
    eval_logs_dir.mkdir(parents=True, exist_ok=True)
    out_json = (
        Path(args.output_json)
        if args.output_json
        else (eval_logs_dir / f"{run_name}_steering.json")
    )

    report = {
        "run_name": run_name,
        "checkpoint": str(ckpt_path),
        "base_model": cfg["base_model"]["name"],
        "layer_idx": layer_idx,
        "input_scale": round(float(sae.input_scale.item()), 4),
        "scale_by_input_rms": scale_by_rms,
        "coefficients": coefficients,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature if do_sample else None,
        "top_p": top_p if do_sample else None,
        "elapsed_sec": round(time.time() - t_start, 2),
        "features": feature_reports,
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info("Steering sweep completed in %.1fs -> saved %s", report["elapsed_sec"], out_json)


if __name__ == "__main__":
    main()
