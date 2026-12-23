"""Stage 3 Automated Interpretability (AutoInterp) via async GPT-6.3 Astra API.

COMPLIANCE (ZERO DISTILLATION):
    - Strictly read-only with respect to trained, frozen SAE checkpoints.
    - External LLM API responses are written ONLY to ``outputs/eval_logs/`` for
      post-hoc evaluation tables and paper plots; NEVER fed back into training.

Key engineering features:
    - Async concurrency bounded by ``asyncio.Semaphore(min(max_concurrency, 50))``.
    - Exponential backoff with jitter on network, 429/5xx, and JSON parse errors.
    - Incremental per-feature JSONL persistence with automatic ``feature_id`` resume.
    - Two-step blind evaluation:
        Step A (Explain): Top-5 activating snippets -> one-sentence explanation.
        Step B (Score):   Explanation + shuffled 5 held-out positives & 5 negatives
                          with identical ``<<token>>`` highlighting -> Accuracy & F1.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import torch
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.activation_store import (
    build_streaming_splits,
    extract_layer_activations,
    load_base_model_and_tokenizer,
    resolve_device,
)
from src.models import BaseSAE, load_sae_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sae.autointerp")


# ---------------------------------------------------------------------------
# API configuration & robust response parsing helpers
# ---------------------------------------------------------------------------

def normalize_v1_base_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    if not url:
        raise ValueError("OPENAI_BASE_URL is empty in .env")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def build_astra_headers() -> dict[str, str]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    actor_raw = os.getenv("ASTRA_ACTOR_AUTH_HEADER", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing in .env")

    headers: dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if actor_raw:
        parsed = False
        if ":" in actor_raw:
            left, right = actor_raw.split(":", 1)
            left_clean = left.strip()
            if left_clean and " " not in left_clean and (
                left_clean.lower().startswith("x-") or "auth" in left_clean.lower()
            ):
                headers[left_clean] = right.strip()
                parsed = True
        if not parsed:
            headers["x-openai-actor-authorization"] = actor_raw
    return headers


def extract_response_text(data: dict[str, Any]) -> str:
    """Extract plain text from OpenAI Responses API or Chat Completions payloads."""
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"].strip()

    output_items = data.get("output")
    if isinstance(output_items, list):
        parts: list[str] = []
        for item in output_items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        parts.append(block["text"])
            elif isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts).strip()

    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message", {})
        if isinstance(msg.get("content"), str):
            return msg["content"].strip()
    return ""


def parse_json_robust(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM text, tolerating code fences or extra prose."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response text")

    # 1. Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # 2. Markdown ```json ... ``` block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        obj = json.loads(fence_match.group(1))
        if isinstance(obj, dict):
            return obj

    # 3. Balanced outermost braces fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start : end + 1]
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not extract valid JSON object from response: {text[:240]!r}")


def parse_predictions(parsed: dict[str, Any], n_items: int) -> list[int]:
    """Parse Step B blind scoring predictions into a list of length ``n_items`` of 0/1 ints."""
    preds_raw = parsed.get("predictions")
    if preds_raw is None:
        # Fallback aliases
        for alias in ("scores", "results", "labels", "answers"):
            if alias in parsed:
                preds_raw = parsed[alias]
                break

    if not isinstance(preds_raw, list):
        raise ValueError(f"Expected 'predictions' list, got {type(preds_raw).__name__}")

    def _to_bin(val: Any) -> int:
        if isinstance(val, bool):
            return int(val)
        if isinstance(val, (int, float)):
            return 1 if val >= 0.5 else 0
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("1", "true", "yes", "active", "positive"):
                return 1
            if low in ("0", "false", "no", "inactive", "negative"):
                return 0
        raise ValueError(f"Unrecognized binary label value: {val!r}")

    # Format A: list of dicts [{"id": 1, "active": true}, ...]
    if preds_raw and isinstance(preds_raw[0], dict):
        by_id: dict[int, int] = {}
        for idx, item in enumerate(preds_raw):
            raw_id = item.get("id", idx + 1)
            item_id = int(raw_id)
            val = None
            for key in ("active", "activates", "label", "prediction", "pred", "score"):
                if key in item:
                    val = item[key]
                    break
            if val is None:
                raise ValueError(f"Missing label key in prediction dict: {item}")
            by_id[item_id] = _to_bin(val)

        # Accept either 1-based (1..n) or 0-based (0..n-1) IDs
        if all(i in by_id for i in range(1, n_items + 1)):
            return [by_id[i] for i in range(1, n_items + 1)]
        if all(i in by_id for i in range(n_items)):
            return [by_id[i] for i in range(n_items)]
        raise ValueError(
            f"Prediction IDs {sorted(by_id.keys())} do not cover 1..{n_items}"
        )

    # Format B: plain list of 0/1 or bools of length n_items
    if len(preds_raw) != n_items:
        raise ValueError(f"Expected {n_items} predictions, got {len(preds_raw)}")
    return [_to_bin(v) for v in preds_raw]


def compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    """Compute TP, FP, TN, FN, Accuracy, Precision, Recall, and F1."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty lists of equal length")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def load_completed_jsonl(jsonl_path: Path) -> dict[int, dict[str, Any]]:
    """Load already-evaluated feature records from an existing JSONL log for resume."""
    completed: dict[int, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                fid = int(rec["feature_id"])
                if rec.get("status") == "ok":
                    completed[fid] = rec
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                logger.warning(
                    "Ignoring malformed line %d in %s during resume.", line_no, jsonl_path
                )
    return completed


# ---------------------------------------------------------------------------
# Snippet extraction from frozen base LLM + frozen SAE
# ---------------------------------------------------------------------------

def format_highlighted_snippet(
    tokenizer: Any,
    seq_ids: torch.Tensor,
    target_pos: int,
    window_tokens: int = 32,
) -> tuple[str, str]:
    """Decode a context window around ``target_pos`` with ``<<token>>`` highlighting."""
    seq_len = int(seq_ids.shape[0])
    half = max(4, window_tokens // 2)
    left = max(0, target_pos - half)
    right = min(seq_len, target_pos + half + 1)

    before_text = tokenizer.decode(seq_ids[left:target_pos].tolist(), skip_special_tokens=False)
    target_text = tokenizer.decode([int(seq_ids[target_pos].item())], skip_special_tokens=False)
    after_text = tokenizer.decode(seq_ids[target_pos + 1 : right].tolist(), skip_special_tokens=False)

    snippet = f"{before_text}<<{target_text}>>{after_text}".replace("\r", " ")
    # Keep newlines compact for clean prompt rendering
    snippet = re.sub(r"\n{3,}", "\n\n", snippet).strip()
    return snippet, target_text


@torch.inference_mode()
def collect_feature_examples(
    base_model: Any,
    tokenizer: Any,
    sae: BaseSAE,
    val_chunks: list[torch.Tensor],
    layer_idx: int,
    device: torch.device,
    num_features: int,
    top_k_examples: int = 10,
    num_neg_examples: int = 5,
    context_window_tokens: int = 32,
    model_batch_size: int = 4,
    skip_first_token: bool = True,
    max_norm_ratio: float | None = 5.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select active SAE features and collect Top-K positive + random negative snippets."""
    sae.eval()
    rng = random.Random(seed)
    start_pos = 1 if skip_first_token else 0

    # Pass 1: compute per-feature fire counts & max activations across validation chunks
    d_hidden = sae.d_hidden
    fire_counts = torch.zeros(d_hidden, dtype=torch.long, device=device)
    act_sums = torch.zeros(d_hidden, dtype=torch.float32, device=device)
    max_acts = torch.zeros(d_hidden, dtype=torch.float32, device=device)
    total_valid_tokens = 0

    logger.info("Pass 1/2: Scanning %d validation sequences to rank active features...", len(val_chunks))
    for b_start in range(0, len(val_chunks), model_batch_size):
        batch_chunks = val_chunks[b_start : b_start + model_batch_size]
        input_ids = torch.stack(batch_chunks, dim=0).to(device, non_blocking=True)
        acts = extract_layer_activations(base_model, input_ids=input_ids, layer_idx=layer_idx, early_stop=True)
        sub = acts[:, start_pos:, :].float()

        # Build normal-token mask (excluding massive-activation outliers)
        if max_norm_ratio is not None and max_norm_ratio > 0.0:
            norms = sub.norm(p=2, dim=-1)
            med = norms.median().clamp_min(1e-6)
            valid_mask = norms <= (float(max_norm_ratio) * med)
        else:
            valid_mask = torch.ones(sub.shape[:2], dtype=torch.bool, device=device)

        flat_valid = sub[valid_mask]
        if flat_valid.numel() == 0:
            continue
        latents, _ = sae.encode(flat_valid)
        pos_mask = latents > 0
        fire_counts += pos_mask.sum(dim=0)
        act_sums += latents.sum(dim=0)
        max_acts = torch.maximum(max_acts, latents.max(dim=0).values)
        total_valid_tokens += int(flat_valid.shape[0])

    fire_counts_cpu = fire_counts.cpu()
    max_acts_cpu = max_acts.cpu()
    act_sums_cpu = act_sums.cpu()
    fire_rates = fire_counts_cpu.float() / max(total_valid_tokens, 1)

    # Prefer features with >= top_k_examples firings and non-trivial selectivity (fire_rate < 0.25)
    candidates = torch.nonzero(
        (fire_counts_cpu >= top_k_examples) & (fire_rates <= 0.25),
        as_tuple=False,
    ).squeeze(-1).tolist()

    if len(candidates) < num_features:
        logger.warning(
            "Only %d features matched strict selectivity; relaxing to fire_counts >= %d.",
            len(candidates),
            max(2, top_k_examples // 2),
        )
        candidates = torch.nonzero(
            fire_counts_cpu >= max(2, top_k_examples // 2),
            as_tuple=False,
        ).squeeze(-1).tolist()

    if not candidates:
        raise RuntimeError("No active SAE features found on validation sequences.")

    # Rank by a balanced activity/strength score, then take top pool & sample deterministically
    candidates.sort(
        key=lambda fid: float(max_acts_cpu[fid].item()) * min(1.0, float(fire_counts_cpu[fid].item()) / 20.0),
        reverse=True,
    )
    pool_size = min(len(candidates), max(num_features * 3, num_features))
    top_pool = candidates[:pool_size]
    if len(top_pool) > num_features:
        selected_ids = sorted(rng.sample(top_pool, num_features))
    else:
        selected_ids = sorted(top_pool[:num_features])

    logger.info(
        "Selected %d active features from %d candidates (valid_tokens=%d).",
        len(selected_ids),
        len(candidates),
        total_valid_tokens,
    )

    # Pass 2: collect per-sequence best activations for selected features + negative pool
    sel_tensor = torch.tensor(selected_ids, dtype=torch.long, device=device)
    # Per feature: list of (act_val, seq_idx, tok_pos) — max 1 peak per sequence for diversity
    per_feature_peaks: dict[int, list[tuple[float, int, int]]] = {fid: [] for fid in selected_ids}
    # Reservoir of negative positions per feature
    per_feature_negs: dict[int, list[tuple[int, int]]] = {fid: [] for fid in selected_ids}
    neg_seen: dict[int, int] = {fid: 0 for fid in selected_ids}
    neg_reservoir_size = max(num_neg_examples * 4, 20)

    logger.info("Pass 2/2: Extracting Top-%d positive & %d negative snippets per feature...", top_k_examples, num_neg_examples)
    for b_start in range(0, len(val_chunks), model_batch_size):
        batch_chunks = val_chunks[b_start : b_start + model_batch_size]
        input_ids = torch.stack(batch_chunks, dim=0).to(device, non_blocking=True)
        acts = extract_layer_activations(base_model, input_ids=input_ids, layer_idx=layer_idx, early_stop=True)
        sub = acts[:, start_pos:, :].float()
        B, T_sub, _ = sub.shape

        if max_norm_ratio is not None and max_norm_ratio > 0.0:
            norms = sub.norm(p=2, dim=-1)
            med = norms.median().clamp_min(1e-6)
            valid_mask = norms <= (float(max_norm_ratio) * med)
        else:
            valid_mask = torch.ones((B, T_sub), dtype=torch.bool, device=device)

        latents_full, _ = sae.encode(sub)
        sel_latents = latents_full.index_select(-1, sel_tensor)  # (B, T_sub, F_sel)
        sel_latents = sel_latents.masked_fill(~valid_mask.unsqueeze(-1), 0.0)

        # Max activation per sequence for each selected feature
        seq_max_vals, seq_max_pos = sel_latents.max(dim=1)  # (B, F_sel)
        seq_max_vals_cpu = seq_max_vals.cpu()
        seq_max_pos_cpu = seq_max_pos.cpu()
        valid_mask_cpu = valid_mask.cpu()
        sel_latents_zero_cpu = (sel_latents == 0).cpu()

        for b_local in range(B):
            seq_idx = b_start + b_local
            valid_positions = torch.nonzero(valid_mask_cpu[b_local], as_tuple=False).squeeze(-1).tolist()
            if not valid_positions:
                continue

            for f_local, fid in enumerate(selected_ids):
                peak_val = float(seq_max_vals_cpu[b_local, f_local].item())
                if peak_val > 0.0:
                    tok_pos = int(seq_max_pos_cpu[b_local, f_local].item()) + start_pos
                    per_feature_peaks[fid].append((peak_val, seq_idx, tok_pos))
                else:
                    # Sequence has zero activation for this feature -> candidate negative snippet
                    chosen_pos = rng.choice(valid_positions) + start_pos
                    neg_seen[fid] += 1
                    res = per_feature_negs[fid]
                    if len(res) < neg_reservoir_size:
                        res.append((seq_idx, chosen_pos))
                    else:
                        j = rng.randint(0, neg_seen[fid] - 1)
                        if j < neg_reservoir_size:
                            res[j] = (seq_idx, chosen_pos)

            # Also allow non-activating tokens inside partially active sequences if negs are scarce
            for f_local, fid in enumerate(selected_ids):
                if len(per_feature_negs[fid]) < num_neg_examples:
                    zero_pos = torch.nonzero(
                        valid_mask_cpu[b_local] & sel_latents_zero_cpu[b_local, :, f_local],
                        as_tuple=False,
                    ).squeeze(-1).tolist()
                    if zero_pos:
                        per_feature_negs[fid].append((seq_idx, rng.choice(zero_pos) + start_pos))

    feature_bundles: list[dict[str, Any]] = []
    for fid in selected_ids:
        peaks = sorted(per_feature_peaks[fid], key=lambda t: t[0], reverse=True)
        if len(peaks) < 2:
            continue
        top_peaks = peaks[:top_k_examples]
        pos_examples = []
        for act_val, seq_idx, tok_pos in top_peaks:
            snippet, trig = format_highlighted_snippet(
                tokenizer, val_chunks[seq_idx], tok_pos, window_tokens=context_window_tokens
            )
            pos_examples.append(
                {
                    "activation": round(act_val, 4),
                    "seq_idx": seq_idx,
                    "tok_pos": tok_pos,
                    "trigger_token": trig,
                    "snippet": snippet,
                }
            )

        negs = per_feature_negs[fid]
        rng.shuffle(negs)
        neg_examples = []
        for seq_idx, tok_pos in negs[:num_neg_examples]:
            snippet, trig = format_highlighted_snippet(
                tokenizer, val_chunks[seq_idx], tok_pos, window_tokens=context_window_tokens
            )
            neg_examples.append(
                {
                    "activation": 0.0,
                    "seq_idx": seq_idx,
                    "tok_pos": tok_pos,
                    "trigger_token": trig,
                    "snippet": snippet,
                }
            )

        n_fire = int(fire_counts_cpu[fid].item())
        feature_bundles.append(
            {
                "feature_id": fid,
                "fire_count": n_fire,
                "fire_rate": round(n_fire / max(total_valid_tokens, 1), 6),
                "mean_active_val": round(float(act_sums_cpu[fid].item()) / max(n_fire, 1), 4),
                "max_act": round(float(max_acts_cpu[fid].item()), 4),
                "pos_examples": pos_examples,
                "neg_examples": neg_examples,
            }
        )

    return feature_bundles


# ---------------------------------------------------------------------------
# Async GPT-6.3 Astra AutoInterp runner
# ---------------------------------------------------------------------------

def build_explain_prompt(explain_examples: list[dict[str, Any]]) -> str:
    lines = [
        "You are a mechanistic interpretability researcher analyzing a single Sparse Autoencoder (SAE) feature extracted from layer 16 of Qwen3-1.7B.",
        "Below are the top activating text excerpts where this feature fires strongly. The exact triggering token is wrapped in <<double angle brackets>>.",
        "",
    ]
    for idx, ex in enumerate(explain_examples, start=1):
        lines.append(f"Example {idx} (activation={ex['activation']:.2f}):")
        lines.append(ex["snippet"])
        lines.append("")
    lines.extend(
        [
            "Task: Identify the specific semantic, syntactic, or lexical pattern shared by the <<highlighted>> tokens in context.",
            'Respond ONLY with a single valid JSON object of the exact form: {"explanation": "<one concise English sentence describing when this feature activates>"}',
        ]
    )
    return "\n".join(lines)


def build_score_prompt(explanation: str, blind_items: list[dict[str, Any]]) -> str:
    lines = [
        "You are blindly evaluating an explanation of a Sparse Autoencoder (SAE) feature.",
        f'Candidate feature explanation: "{explanation}"',
        "",
        "Below are numbered text excerpts. In each excerpt, ONE target token is marked inside <<double angle brackets>>.",
        "For each excerpt, predict whether the SAE feature activates (1) or does NOT activate (0) on the <<marked>> token based strictly on the candidate explanation.",
        "",
    ]
    for item in blind_items:
        lines.append(f"Excerpt {item['id']}:")
        lines.append(item["snippet"])
        lines.append("")
    lines.extend(
        [
            "Respond ONLY with a single valid JSON object of the exact form:",
            '{"predictions": [{"id": 1, "active": 1}, {"id": 2, "active": 0}, ...]}',
            f"You MUST include exactly {len(blind_items)} entries covering IDs 1 through {len(blind_items)}.",
        ]
    )
    return "\n".join(lines)


async def call_astra_json(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    endpoint: str,
    wire_api: str,
    model_name: str,
    prompt: str,
    max_retries: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Call GPT-6.3 Astra asynchronously with semaphore concurrency and exponential backoff."""
    if wire_api == "responses":
        payload: dict[str, Any] = {"model": model_name, "input": prompt}
    else:
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
        }

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            async with semaphore:
                resp = await client.post(endpoint, json=payload)

            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}: {resp.text[:200]}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            body = resp.json()
            text = extract_response_text(body)
            parsed = parse_json_robust(text)
            usage = body.get("usage", {})
            return parsed, usage if isinstance(usage, dict) else {}

        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 >= max_retries:
                break
            backoff = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.75))
            logger.warning(
                "Astra request retry %d/%d after %.1fs due to: %s",
                attempt + 1,
                max_retries,
                backoff,
                str(exc)[:180],
            )
            await asyncio.sleep(backoff)

    raise RuntimeError(f"Astra API call failed after {max_retries} attempts: {last_err}")


async def evaluate_single_feature(
    bundle: dict[str, Any],
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    write_lock: asyncio.Lock,
    jsonl_path: Path,
    endpoint: str,
    wire_api: str,
    model_name: str,
    explain_examples_n: int,
    score_pos_n: int,
    score_neg_n: int,
    max_retries: int,
    seed: int,
) -> dict[str, Any]:
    """Run Step A (Explain) -> Step B (Blind Score) for one feature and persist incrementally."""
    fid = int(bundle["feature_id"])
    t0 = time.time()

    pos = bundle["pos_examples"]
    neg = bundle["neg_examples"]
    n_exp = min(explain_examples_n, max(1, len(pos) // 2))
    explain_set = pos[:n_exp]
    score_pos_set = pos[n_exp : n_exp + score_pos_n]
    score_neg_set = neg[:score_neg_n]

    if not score_pos_set or not score_neg_set:
        rec = {
            "feature_id": fid,
            "status": "skipped",
            "reason": f"insufficient examples (pos={len(score_pos_set)}, neg={len(score_neg_set)})",
        }
        return rec

    try:
        # Step A: Explain
        explain_prompt = build_explain_prompt(explain_set)
        exp_json, exp_usage = await call_astra_json(
            client=client,
            semaphore=semaphore,
            endpoint=endpoint,
            wire_api=wire_api,
            model_name=model_name,
            prompt=explain_prompt,
            max_retries=max_retries,
        )
        explanation = str(exp_json.get("explanation", "")).strip()
        if not explanation:
            raise ValueError(f"Empty 'explanation' field in response: {exp_json}")

        # Step B: Blind Score on shuffled held-out positive + negative snippets
        rng = random.Random(seed + fid)
        blind_items: list[dict[str, Any]] = []
        for ex in score_pos_set:
            blind_items.append({"label": 1, "snippet": ex["snippet"], "activation": ex["activation"]})
        for ex in score_neg_set:
            blind_items.append({"label": 0, "snippet": ex["snippet"], "activation": 0.0})
        rng.shuffle(blind_items)
        for idx, item in enumerate(blind_items, start=1):
            item["id"] = idx

        score_prompt = build_score_prompt(explanation, blind_items)
        y_pred: list[int] | None = None
        score_usage: dict[str, Any] = {}
        parse_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                score_json, score_usage = await call_astra_json(
                    client=client,
                    semaphore=semaphore,
                    endpoint=endpoint,
                    wire_api=wire_api,
                    model_name=model_name,
                    prompt=score_prompt,
                    max_retries=max_retries,
                )
                y_pred = parse_predictions(score_json, len(blind_items))
                break
            except ValueError as exc:
                parse_err = exc
                if attempt + 1 >= max_retries:
                    break
                await asyncio.sleep(1.0 + attempt)

        if y_pred is None:
            raise ValueError(f"Failed to parse Step B predictions: {parse_err}")

        y_true = [int(item["label"]) for item in blind_items]
        metrics = compute_binary_metrics(y_true, y_pred)

        record: dict[str, Any] = {
            "feature_id": fid,
            "status": "ok",
            "fire_count": bundle["fire_count"],
            "fire_rate": bundle["fire_rate"],
            "max_act": bundle["max_act"],
            "explanation": explanation,
            "n_explain_examples": len(explain_set),
            "n_score_pos": len(score_pos_set),
            "n_score_neg": len(score_neg_set),
            "y_true": y_true,
            "y_pred": y_pred,
            **metrics,
            "top_triggers": [ex["trigger_token"] for ex in explain_set],
            "explain_snippets": [ex["snippet"] for ex in explain_set[:3]],
            "elapsed_sec": round(time.time() - t0, 2),
            "usage": {
                "explain_tokens": exp_usage.get("total_tokens"),
                "score_tokens": score_usage.get("total_tokens"),
            },
        }
    except Exception as exc:
        logger.error("Feature %d failed: %s", fid, exc)
        record = {
            "feature_id": fid,
            "status": "error",
            "error": str(exc)[:400],
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # Incremental durable write to JSONL for crash-safe resume
    async with write_lock:
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()

    if record.get("status") == "ok":
        logger.info(
            "Feature #%05d | F1=%.3f Acc=%.3f | %s",
            fid,
            record["f1"],
            record["accuracy"],
            record["explanation"][:110],
        )
    return record


async def run_autointerp_async(
    bundles: list[dict[str, Any]],
    jsonl_path: Path,
    completed: dict[int, dict[str, Any]],
    max_concurrency: int,
    explain_examples_n: int,
    score_pos_n: int,
    score_neg_n: int,
    max_retries: int,
    request_timeout_sec: float,
    seed: int,
) -> list[dict[str, Any]]:
    base_v1 = normalize_v1_base_url(os.getenv("OPENAI_BASE_URL", ""))
    wire_api = os.getenv("ASTRA_WIRE_API", "responses").strip().lower()
    model_name = os.getenv("ASTRA_MODEL", "gpt-6.3-astra").strip()
    headers = build_astra_headers()
    endpoint = f"{base_v1}/responses" if wire_api == "responses" else f"{base_v1}/chat/completions"

    pending = [b for b in bundles if int(b["feature_id"]) not in completed]
    logger.info(
        "AutoInterp API runner | model=%s | wire_api=%s | concurrency=%d | total=%d | resumed=%d | pending=%d",
        model_name,
        wire_api,
        max_concurrency,
        len(bundles),
        len(completed),
        len(pending),
    )

    if not pending:
        return list(completed.values())

    semaphore = asyncio.Semaphore(max_concurrency)
    write_lock = asyncio.Lock()
    timeout = httpx.Timeout(
        connect=20.0,
        read=request_timeout_sec,
        write=20.0,
        pool=20.0,
    )
    limits = httpx.Limits(
        max_connections=max_concurrency + 10,
        max_keepalive_connections=max_concurrency,
    )

    async with httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits) as client:
        tasks = [
            evaluate_single_feature(
                bundle=b,
                client=client,
                semaphore=semaphore,
                write_lock=write_lock,
                jsonl_path=jsonl_path,
                endpoint=endpoint,
                wire_api=wire_api,
                model_name=model_name,
                explain_examples_n=explain_examples_n,
                score_pos_n=score_pos_n,
                score_neg_n=score_neg_n,
                max_retries=max_retries,
                seed=seed,
            )
            for b in pending
        ]
        await asyncio.gather(*tasks)

    all_ok = load_completed_jsonl(jsonl_path)
    return list(all_ok.values())


def summarize_autointerp(
    records: list[dict[str, Any]],
    run_name: str,
    ckpt_path: Path,
    jsonl_path: Path,
    elapsed_sec: float,
) -> dict[str, Any]:
    ok_records = [r for r in records if r.get("status") == "ok"]
    f1s = sorted(float(r["f1"]) for r in ok_records)
    accs = sorted(float(r["accuracy"]) for r in ok_records)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    def _median(xs: list[float]) -> float:
        if not xs:
            return 0.0
        mid = len(xs) // 2
        if len(xs) % 2 == 1:
            return round(xs[mid], 4)
        return round(0.5 * (xs[mid - 1] + xs[mid]), 4)

    top_features = sorted(ok_records, key=lambda r: (r["f1"], r["accuracy"], r["max_act"]), reverse=True)[:15]
    return {
        "run_name": run_name,
        "checkpoint": str(ckpt_path),
        "jsonl_log": str(jsonl_path),
        "num_scored": len(ok_records),
        "mean_f1": _mean(f1s),
        "median_f1": _median(f1s),
        "mean_accuracy": _mean(accs),
        "median_accuracy": _median(accs),
        "frac_f1_ge_0_7": round(sum(1 for v in f1s if v >= 0.7) / max(len(f1s), 1), 4),
        "frac_f1_ge_0_8": round(sum(1 for v in f1s if v >= 0.8) / max(len(f1s), 1), 4),
        "elapsed_sec": round(elapsed_sec, 2),
        "top_interpreted_features": [
            {
                "feature_id": r["feature_id"],
                "f1": r["f1"],
                "accuracy": r["accuracy"],
                "max_act": r["max_act"],
                "explanation": r["explanation"],
                "top_triggers": r.get("top_triggers", []),
            }
            for r in top_features
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-training AutoInterp via async GPT-6.3 Astra.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to frozen SAE checkpoint (.pt).")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Fallback YAML config.")
    parser.add_argument("--debug", action="store_true", help="Fast smoke test (5 active features, 10k val tokens).")
    parser.add_argument("--num-features", type=int, default=None, help="Number of active features to evaluate.")
    parser.add_argument("--val-tokens", type=int, default=None, help="Validation token budget for snippet mining.")
    parser.add_argument("--max-concurrency", type=int, default=None, help="Max concurrent API requests (capped at 50).")
    parser.add_argument("--output-jsonl", type=str, default=None, help="Incremental JSONL log path (supports resume).")
    parser.add_argument("--device", type=str, default=None, help="Explicit device override (cuda/cpu).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.time()
    load_dotenv(PROJECT_ROOT / ".env", override=False)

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

    ai_cfg = cfg.get("autointerp", {})
    data_cfg = dict(cfg["data"])
    seed = int(cfg.get("seed", 42))

    if args.debug:
        dbg = cfg.get("debug", {})
        num_features = int(args.num_features or 5)
        val_tokens = int(args.val_tokens or dbg.get("val_tokens", 10_000))
        data_cfg["seq_len"] = int(dbg.get("seq_len", 128))
        data_cfg["shuffle_buffer_docs"] = int(dbg.get("shuffle_buffer_docs", 0))
        model_batch_size = int(dbg.get("model_batch_size", 4))
    else:
        num_features = int(args.num_features or ai_cfg.get("num_features", 200))
        val_tokens = int(args.val_tokens or cfg.get("evaluation", {}).get("val_tokens", 200_000))
        model_batch_size = int(data_cfg.get("model_batch_size", 8))

    env_conc = int(os.getenv("ASTRA_MAX_CONCURRENCY", str(ai_cfg.get("max_concurrency", 50))))
    requested_conc = int(args.max_concurrency or env_conc)
    max_concurrency = max(1, min(requested_conc, 50))

    layer_idx = int(cfg["base_model"]["layer_idx"])
    run_name = ckpt_path.parent.name
    eval_logs_dir = Path(cfg.get("paths", {}).get("eval_logs_dir", "outputs/eval_logs"))
    eval_logs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(args.output_jsonl) if args.output_jsonl else (eval_logs_dir / f"{run_name}_autointerp.jsonl")
    summary_path = jsonl_path.with_name(jsonl_path.stem + "_summary.json")

    completed = load_completed_jsonl(jsonl_path)
    if completed:
        logger.info("Found %d already-completed features in %s (will resume).", len(completed), jsonl_path)

    base_model, tokenizer, _ = load_base_model_and_tokenizer(cfg["base_model"], device=device)
    val_chunks, _ = build_streaming_splits(data_cfg, tokenizer=tokenizer, val_tokens=val_tokens, seed=seed)

    skip_first_token = bool(data_cfg.get("skip_first_token", True))
    max_norm_ratio = data_cfg.get("max_norm_ratio", 5.0)
    if max_norm_ratio is not None:
        max_norm_ratio = float(max_norm_ratio)

    bundles = collect_feature_examples(
        base_model=base_model,
        tokenizer=tokenizer,
        sae=sae,
        val_chunks=val_chunks,
        layer_idx=layer_idx,
        device=device,
        num_features=num_features,
        top_k_examples=int(ai_cfg.get("top_k_examples", 10)),
        num_neg_examples=int(ai_cfg.get("score_neg_examples", 5)),
        context_window_tokens=int(ai_cfg.get("context_window_tokens", 32)),
        model_batch_size=model_batch_size,
        skip_first_token=skip_first_token,
        max_norm_ratio=max_norm_ratio,
        seed=seed,
    )

    # Free GPU memory before running async API calls
    del base_model, sae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_records = asyncio.run(
        run_autointerp_async(
            bundles=bundles,
            jsonl_path=jsonl_path,
            completed=completed,
            max_concurrency=max_concurrency,
            explain_examples_n=int(ai_cfg.get("explain_examples", 5)),
            score_pos_n=int(ai_cfg.get("score_pos_examples", 5)),
            score_neg_n=int(ai_cfg.get("score_neg_examples", 5)),
            max_retries=int(ai_cfg.get("max_retries", 5)),
            request_timeout_sec=float(ai_cfg.get("request_timeout_sec", 60)),
            seed=seed,
        )
    )

    summary = summarize_autointerp(
        records=all_records,
        run_name=run_name,
        ckpt_path=ckpt_path,
        jsonl_path=jsonl_path,
        elapsed_sec=time.time() - t_start,
    )
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(
        "AutoInterp finished in %.1fs | scored=%d | mean_F1=%.4f (median=%.4f) | mean_Acc=%.4f | summary=%s",
        summary["elapsed_sec"],
        summary["num_scored"],
        summary["mean_f1"],
        summary["median_f1"],
        summary["mean_accuracy"],
        summary_path,
    )


if __name__ == "__main__":
    main()
