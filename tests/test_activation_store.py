"""Offline unit tests for ResidualActivationHook, token packing, and StreamingActivationStore."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.data.activation_store import (
    StreamingActivationStore,
    collect_validation_activations,
    extract_layer_activations,
    iter_packed_token_chunks,
    resolve_dtype,
)


class _DummyBlock(nn.Module):
    def __init__(self, d_model: int, return_tuple: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.return_tuple = return_tuple
        self.call_count = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor]:
        self.call_count += 1
        out = self.proj(x)
        return (out,) if self.return_tuple else out


class _DummyCausalLM(nn.Module):
    """Minimal HuggingFace-style model with ``model.layers`` and ``lm_head``."""

    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 16,
        n_layers: int = 6,
        return_tuple: bool = True,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_DummyBlock(d_model, return_tuple=return_tuple) for _ in range(n_layers)]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head_calls = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.model.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        self.lm_head_calls += 1
        return self.lm_head(h)


class _DummyTokenizer:
    eos_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [((ord(ch) % 60) + 1) for ch in text]


class TestActivationStore(unittest.TestCase):
    def test_extract_layer_activations_early_stop_tuple_and_tensor(self) -> None:
        for return_tuple in (True, False):
            with self.subTest(return_tuple=return_tuple):
                model = _DummyCausalLM(n_layers=6, d_model=16, return_tuple=return_tuple).eval()
                input_ids = torch.randint(0, 64, (2, 8))

                acts_early = extract_layer_activations(
                    model, input_ids=input_ids, layer_idx=2, early_stop=True
                )
                self.assertEqual(acts_early.shape, (2, 8, 16))
                # Layers 0, 1, 2 executed once; layers 3, 4, 5 and lm_head skipped
                self.assertEqual([b.call_count for b in model.model.layers], [1, 1, 1, 0, 0, 0])
                self.assertEqual(model.lm_head_calls, 0)

                acts_full = extract_layer_activations(
                    model, input_ids=input_ids, layer_idx=2, early_stop=False
                )
                self.assertTrue(torch.allclose(acts_early, acts_full, atol=1e-6))
                self.assertEqual(model.lm_head_calls, 1)

    def test_iter_packed_token_chunks(self) -> None:
        tok = _DummyTokenizer()
        docs = [{"text": "abcdef"}, {"text": ""}, {"text": "ghijklmnop"}]
        chunks = list(iter_packed_token_chunks(iter(docs), tokenizer=tok, seq_len=5))
        # "abcdef"(6) + eos(1) + "ghijklmnop"(10) + eos(1) = 18 tokens -> 3 chunks of length 5
        self.assertEqual(len(chunks), 3)
        for c in chunks:
            self.assertEqual(c.shape, (5,))
            self.assertEqual(c.dtype, torch.long)

    def test_streaming_activation_store_and_validation_collector(self) -> None:
        model = _DummyCausalLM(n_layers=4, d_model=16).eval()
        chunks = [torch.randint(0, 64, (8,)) for _ in range(12)]  # 96 tokens total

        val_acts = collect_validation_activations(
            model=model,
            val_chunks=chunks[:4],
            layer_idx=1,
            model_device=torch.device("cpu"),
            model_batch_size=2,
            max_tokens=20,
            store_dtype=torch.float16,
            skip_first_token=False,
        )
        self.assertEqual(val_acts.shape, (20, 16))
        self.assertEqual(val_acts.dtype, torch.float16)

        val_acts_skip0 = collect_validation_activations(
            model=model,
            val_chunks=chunks[:4],
            layer_idx=1,
            model_device=torch.device("cpu"),
            model_batch_size=2,
            max_tokens=None,
            store_dtype=torch.float16,
            skip_first_token=True,
        )
        # 4 chunks * (8 - 1) tokens = 28 tokens when skipping position 0
        self.assertEqual(val_acts_skip0.shape, (28, 16))

        store = StreamingActivationStore(
            model=model,
            layer_idx=1,
            token_chunk_iter=iter(chunks[4:]),  # 8 chunks * 8 = 64 tokens
            model_device=torch.device("cpu"),
            sae_device=torch.device("cpu"),
            model_batch_size=2,
            sae_batch_size=16,
            buffer_size=32,
            buffer_dtype=torch.float16,
            skip_first_token=False,
            seed=42,
        )

        batches = []
        for _ in range(4):
            b = store.next_batch()
            self.assertEqual(b.shape, (16, 16))
            self.assertEqual(b.dtype, torch.float32)
            batches.append(b)
        self.assertEqual(sum(b.shape[0] for b in batches), 64)

        with self.assertRaises(StopIteration):
            store.next_batch()

    def test_resolve_dtype_cpu(self) -> None:
        self.assertEqual(resolve_dtype("auto", torch.device("cpu")), torch.float32)


if __name__ == "__main__":
    unittest.main()
