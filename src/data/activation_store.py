"""Streaming residual-stream activation extraction and shuffled buffer for SAE training."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.nn as nn
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


class _EarlyStopForward(Exception):
    """Internal control-flow exception to stop LLM forward right after the target layer."""


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve computation device, defaulting to CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    """Adaptively choose base-model precision according to hardware capabilities.

    - ``"auto"``: ``bfloat16`` on Ampere/Ada/Hopper GPUs (compute capability >= 8.0),
      ``float16`` on T4/Volta/Turing GPUs, and ``float32`` on CPU.
    """
    normalized = str(dtype_str).lower().strip()
    if device.type != "cuda":
        if normalized in ("auto", "float32", "fp32"):
            return torch.float32
        if normalized in ("bfloat16", "bf16"):
            return torch.bfloat16
        return torch.float32

    if normalized == "auto":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if normalized in ("bfloat16", "bf16"):
        return torch.bfloat16
    if normalized in ("float16", "fp16"):
        return torch.float16
    if normalized in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype setting: {dtype_str}")


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the list of transformer decoder blocks across common HF architectures."""
    candidates = [
        ("model", "layers"),       # Qwen2, Qwen2.5, Qwen3, Llama, Mistral, Gemma
        ("transformer", "h"),      # GPT-2, Qwen1
        ("gpt_neox", "layers"),    # Pythia / GPT-NeoX
        ("layers",),               # Minimal test models
    ]
    for path in candidates:
        curr: Any = model
        found = True
        for attr in path:
            if hasattr(curr, attr):
                curr = getattr(curr, attr)
            else:
                found = False
                break
        if found and isinstance(curr, nn.ModuleList):
            return curr
    raise AttributeError(
        f"Could not locate transformer layer ModuleList on model of type {type(model).__name__}"
    )


def load_base_model_and_tokenizer(
    base_cfg: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, Any, torch.dtype]:
    """Load and freeze the base HuggingFace causal LM and tokenizer."""
    model_name = base_cfg["name"]
    layer_idx = int(base_cfg["layer_idx"])
    load_in_4bit = bool(base_cfg.get("load_in_4bit", False))
    dtype = resolve_dtype(base_cfg.get("dtype", "auto"), device)

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    if load_in_4bit and device.type == "cuda":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs["device_map"] = "auto"
        logger.info("Loading base model %s in 4-bit (compute dtype=%s)", model_name, dtype)
    else:
        tf_major = int(transformers.__version__.split(".")[0])
        dtype_kwarg = "dtype" if tf_major >= 5 else "torch_dtype"
        load_kwargs[dtype_kwarg] = dtype
        logger.info("Loading base model %s in %s on %s", model_name, dtype, device)

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if not (load_in_4bit and device.type == "cuda"):
        model.to(device)

    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    layers = get_transformer_layers(model)
    if not (0 <= layer_idx < len(layers)):
        raise ValueError(
            f"layer_idx={layer_idx} out of range for {model_name} with {len(layers)} layers"
        )

    return model, tokenizer, dtype


@contextmanager
def capture_residual_stream(
    model: nn.Module,
    layer_idx: int,
    early_stop: bool = True,
) -> Iterator[dict[str, torch.Tensor]]:
    """Context manager attaching a Forward Hook to capture ``resid_post`` at ``layer_idx``.

    When ``early_stop=True``, raises an internal signal immediately after ``layer_idx``
    completes so deeper layers and ``lm_head`` are skipped, drastically reducing VRAM
    usage and wall-clock time during activation extraction.
    """
    layers = get_transformer_layers(model)
    target_layer = layers[layer_idx]
    captured: dict[str, torch.Tensor] = {}

    def _hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        captured["resid_post"] = hidden.detach()
        if early_stop:
            raise _EarlyStopForward()

    handle = target_layer.register_forward_hook(_hook)
    try:
        yield captured
    finally:
        handle.remove()


@torch.inference_mode()
def extract_layer_activations(
    model: nn.Module,
    input_ids: torch.Tensor,
    layer_idx: int,
    attention_mask: torch.Tensor | None = None,
    early_stop: bool = True,
) -> torch.Tensor:
    """Run the frozen base model on ``input_ids`` and return ``(B, T, d_in)`` activations."""
    with capture_residual_stream(model, layer_idx=layer_idx, early_stop=early_stop) as cap:
        try:
            kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            model(**kwargs)
        except _EarlyStopForward:
            pass

    if "resid_post" not in cap:
        raise RuntimeError(
            f"Forward hook at layer {layer_idx} did not capture any activations."
        )
    return cap["resid_post"]


def iter_packed_token_chunks(
    dataset_iter: Iterator[dict[str, Any]],
    tokenizer: Any,
    seq_len: int,
    text_column: str = "text",
) -> Iterator[torch.Tensor]:
    """Stream text documents, pack token IDs with EOS separators, and yield ``(seq_len,)`` chunks."""
    eos_id = tokenizer.eos_token_id
    token_buf: list[int] = []

    for sample in dataset_iter:
        text = sample.get(text_column, "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        token_buf.extend(ids)
        if eos_id is not None:
            token_buf.append(eos_id)

        while len(token_buf) >= seq_len:
            chunk = token_buf[:seq_len]
            del token_buf[:seq_len]
            yield torch.tensor(chunk, dtype=torch.long)


def build_streaming_splits(
    data_cfg: dict[str, Any],
    tokenizer: Any,
    val_tokens: int,
    seed: int = 42,
) -> tuple[list[torch.Tensor], Iterator[torch.Tensor]]:
    """Build deterministic non-overlapping validation chunks and a streaming training chunk iterator.

    Applies deterministic document-level streaming shuffle so validation and training
    buffers draw i.i.d. samples across topics/domains while preserving 0% overlap.
    """
    seq_len = int(data_cfg["seq_len"])
    text_column = str(data_cfg.get("text_column", "text"))
    shuffle_buffer_docs = int(data_cfg.get("shuffle_buffer_docs", 1000))

    ds = load_dataset(
        data_cfg["dataset_name"],
        name=data_cfg.get("dataset_config"),
        split=data_cfg.get("split", "train"),
        streaming=bool(data_cfg.get("streaming", True)),
    )
    if shuffle_buffer_docs > 1:
        ds = ds.shuffle(seed=int(seed), buffer_size=shuffle_buffer_docs)

    chunk_iter = iter_packed_token_chunks(
        iter(ds),
        tokenizer=tokenizer,
        seq_len=seq_len,
        text_column=text_column,
    )

    n_val_chunks = max(1, (int(val_tokens) + seq_len - 1) // seq_len)
    val_chunks: list[torch.Tensor] = []
    for _ in range(n_val_chunks):
        try:
            val_chunks.append(next(chunk_iter))
        except StopIteration:
            break

    logger.info(
        "Prepared %d validation sequences (%d tokens); remaining stream reserved for training.",
        len(val_chunks),
        len(val_chunks) * seq_len,
    )
    return val_chunks, chunk_iter


def filter_massive_activation_outliers(
    flat_acts: torch.Tensor,
    max_norm_ratio: float | None = 5.0,
) -> torch.Tensor:
    """Drop tokens whose L2 norm exceeds ``max_norm_ratio * median_norm`` (attention-sink outliers)."""
    if max_norm_ratio is None or max_norm_ratio <= 0.0 or flat_acts.shape[0] < 4:
        return flat_acts
    norms = flat_acts.float().norm(p=2, dim=-1)
    median_norm = norms.median().clamp_min(1e-6)
    keep_mask = norms <= (float(max_norm_ratio) * median_norm)
    if keep_mask.all():
        return flat_acts
    if not keep_mask.any():
        return flat_acts
    return flat_acts[keep_mask]


class StreamingActivationStore:
    """Memory-bounded activation extractor with CPU shuffle buffer for SAE training.

    Activations are extracted from the frozen base LLM in small GPU micro-batches,
    stored in CPU RAM in half precision (``buffer_dtype``) to avoid GPU VRAM pressure,
    shuffled once the buffer fills, and served as ``float32`` mini-batches on the SAE device.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_idx: int,
        token_chunk_iter: Iterator[torch.Tensor],
        model_device: torch.device,
        sae_device: torch.device,
        model_batch_size: int = 8,
        sae_batch_size: int = 4096,
        buffer_size: int = 131072,
        buffer_dtype: torch.dtype = torch.float16,
        skip_first_token: bool = True,
        max_norm_ratio: float | None = 5.0,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.layer_idx = int(layer_idx)
        self.token_chunk_iter = token_chunk_iter
        self.model_device = model_device
        self.sae_device = sae_device
        self.model_batch_size = int(model_batch_size)
        self.sae_batch_size = int(sae_batch_size)
        self.buffer_size = max(int(buffer_size), self.sae_batch_size)
        self.buffer_dtype = buffer_dtype
        self.skip_first_token = bool(skip_first_token)
        self.max_norm_ratio = max_norm_ratio

        self._rng = torch.Generator().manual_seed(int(seed))
        self._buffer: torch.Tensor | None = None
        self._cursor: int = 0
        self._exhausted: bool = False

    def _next_token_batch(self) -> torch.Tensor | None:
        chunks: list[torch.Tensor] = []
        for _ in range(self.model_batch_size):
            try:
                chunks.append(next(self.token_chunk_iter))
            except StopIteration:
                break
        if not chunks:
            return None
        return torch.stack(chunks, dim=0)

    def _refill_buffer(self) -> None:
        collected: list[torch.Tensor] = []
        total_tokens = 0

        # Preserve any leftover tail from the previous buffer
        if self._buffer is not None and self._cursor < self._buffer.shape[0]:
            leftover = self._buffer[self._cursor :]
            collected.append(leftover)
            total_tokens += leftover.shape[0]

        while total_tokens < self.buffer_size:
            token_batch = self._next_token_batch()
            if token_batch is None:
                self._exhausted = True
                break

            input_ids = token_batch.to(self.model_device, non_blocking=True)
            acts = extract_layer_activations(
                self.model,
                input_ids=input_ids,
                layer_idx=self.layer_idx,
                early_stop=True,
            )
            if self.skip_first_token and acts.shape[1] > 1:
                acts = acts[:, 1:, :]
            flat_acts = acts.reshape(-1, acts.shape[-1])
            flat_acts = filter_massive_activation_outliers(
                flat_acts, max_norm_ratio=self.max_norm_ratio
            )
            flat_acts = flat_acts.to(device="cpu", dtype=self.buffer_dtype)
            collected.append(flat_acts)
            total_tokens += flat_acts.shape[0]

        if not collected:
            self._buffer = None
            self._cursor = 0
            return

        merged = torch.cat(collected, dim=0)
        perm = torch.randperm(merged.shape[0], generator=self._rng)
        self._buffer = merged[perm]
        self._cursor = 0

    def next_batch(self) -> torch.Tensor:
        """Return the next shuffled activation mini-batch of shape ``(B, d_in)`` in ``float32``."""
        if (
            self._buffer is None
            or (self._buffer.shape[0] - self._cursor) < self.sae_batch_size
        ):
            if not self._exhausted:
                self._refill_buffer()

        if self._buffer is None or self._cursor >= self._buffer.shape[0]:
            raise StopIteration("Token stream exhausted.")

        end = min(self._cursor + self.sae_batch_size, self._buffer.shape[0])
        batch = self._buffer[self._cursor : end]
        self._cursor = end
        return batch.to(device=self.sae_device, dtype=torch.float32, non_blocking=True)


@torch.inference_mode()
def collect_validation_activations(
    model: nn.Module,
    val_chunks: list[torch.Tensor],
    layer_idx: int,
    model_device: torch.device,
    model_batch_size: int = 8,
    max_tokens: int | None = None,
    store_dtype: torch.dtype = torch.float16,
    skip_first_token: bool = True,
    max_norm_ratio: float | None = 5.0,
) -> torch.Tensor:
    """Extract and concatenate validation activations on CPU RAM for fast periodic evaluation."""
    collected: list[torch.Tensor] = []
    total_tokens = 0

    for start in range(0, len(val_chunks), model_batch_size):
        batch_chunks = val_chunks[start : start + model_batch_size]
        input_ids = torch.stack(batch_chunks, dim=0).to(model_device, non_blocking=True)
        acts = extract_layer_activations(
            model,
            input_ids=input_ids,
            layer_idx=layer_idx,
            early_stop=True,
        )
        if skip_first_token and acts.shape[1] > 1:
            acts = acts[:, 1:, :]
        flat = acts.reshape(-1, acts.shape[-1])
        flat = filter_massive_activation_outliers(flat, max_norm_ratio=max_norm_ratio)
        flat = flat.to(device="cpu", dtype=store_dtype)
        collected.append(flat)
        total_tokens += flat.shape[0]
        if max_tokens is not None and total_tokens >= max_tokens:
            break

    if not collected:
        raise RuntimeError("No validation activations were collected.")

    all_acts = torch.cat(collected, dim=0)
    if max_tokens is not None and all_acts.shape[0] > max_tokens:
        all_acts = all_acts[:max_tokens]
    return all_acts
