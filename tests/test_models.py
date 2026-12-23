"""Unit tests for BaseSAE, L1SAE, TopKSAE, JumpReLUSAE, and config/checkpoint integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from src.models import (
    JumpReLUSAE,
    L1SAE,
    TopKSAE,
    build_sae,
    load_sae_checkpoint,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _make_synthetic_batch(
    batch_size: int = 32, d_in: int = 16, seed: int = 0
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, d_in, generator=g)


class TestSAEModels(unittest.TestCase):
    def test_build_from_default_yaml_and_shapes(self) -> None:
        with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f)

        for variant in ("l1", "topk", "jumprelu"):
            for expansion_factor in (4, 8, 16):
                with self.subTest(variant=variant, expansion_factor=expansion_factor):
                    cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
                    cfg["sae"]["expansion_factor"] = expansion_factor
                    if variant == "topk":
                        cfg["sae"]["topk"]["k"] = 8
                        cfg["sae"]["topk"]["auxk_k"] = 16

                    model = build_sae(cfg, d_in=16, variant=variant)
                    self.assertEqual(model.d_in, 16)
                    self.assertEqual(model.d_hidden, 16 * expansion_factor)

                    col_norms = model.W_dec.norm(p=2, dim=0)
                    self.assertTrue(
                        torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)
                    )

                    x_2d = _make_synthetic_batch(12, 16, seed=1)
                    out_2d = model(x_2d)
                    self.assertEqual(out_2d.x_hat.shape, (12, 16))
                    self.assertEqual(out_2d.latents.shape, (12, model.d_hidden))
                    self.assertEqual(out_2d.pre_acts.shape, (12, model.d_hidden))
                    self.assertTrue(torch.isfinite(out_2d.loss).item())
                    self.assertTrue((out_2d.latents >= 0).all().item())

                    x_3d = _make_synthetic_batch(24, 16, seed=2).reshape(4, 6, 16)
                    out_3d = model(x_3d)
                    self.assertEqual(out_3d.x_hat.shape, (4, 6, 16))
                    self.assertEqual(out_3d.latents.shape, (4, 6, model.d_hidden))
                    self.assertTrue(torch.isfinite(out_3d.loss).item())

    def test_decoder_norm_and_parallel_grad_projection(self) -> None:
        models = {
            "l1": L1SAE(d_in=16, expansion_factor=4, l1_coef=1e-2),
            "topk": TopKSAE(
                d_in=16, expansion_factor=4, k=8, auxk_k=16, dead_token_threshold=100
            ),
            "jumprelu": JumpReLUSAE(
                d_in=16,
                expansion_factor=4,
                initial_threshold=0.05,
                bandwidth=0.1,
                sparsity_coef=1e-2,
            ),
        }

        for variant, model in models.items():
            with self.subTest(variant=variant):
                x = _make_synthetic_batch(32, 16, seed=3)
                out = model(x)
                out.loss.backward()

                self.assertIsNotNone(model.W_dec.grad)
                model.remove_parallel_decoder_grad()

                unit_dec = model.W_dec / model.W_dec.norm(p=2, dim=0, keepdim=True)
                dots = (unit_dec * model.W_dec.grad).sum(dim=0)
                self.assertTrue(
                    torch.allclose(dots, torch.zeros_like(dots), atol=1e-5)
                )

                with torch.no_grad():
                    model.W_dec.mul_(2.5)
                model.normalize_decoder_weights()
                col_norms = model.W_dec.norm(p=2, dim=0)
                self.assertTrue(
                    torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-6)
                )

    def test_l1_sae_sparsity_scale_and_loss(self) -> None:
        model = L1SAE(d_in=16, expansion_factor=4, l1_coef=0.05)
        x = _make_synthetic_batch(20, 16, seed=4)

        out_full = model(x, sparsity_scale=1.0)
        out_half = model(x, sparsity_scale=0.5)
        out_zero = model(x, sparsity_scale=0.0)

        self.assertTrue(torch.allclose(out_half.aux_loss, 0.5 * out_full.aux_loss, atol=1e-6))
        self.assertTrue(
            torch.allclose(out_zero.aux_loss, torch.zeros_like(out_zero.aux_loss), atol=1e-7)
        )
        self.assertTrue(
            torch.allclose(out_full.loss, out_full.mse_loss + out_full.aux_loss, atol=1e-6)
        )

    def test_topk_exact_sparsity_and_auxk_dead_revival(self) -> None:
        model = TopKSAE(
            d_in=16,
            expansion_factor=4,
            k=6,
            auxk_k=12,
            auxk_coef=0.1,
            dead_token_threshold=100,
        )
        x = _make_synthetic_batch(32, 16, seed=5)

        out_no_dead = model(x)
        active_per_token = (out_no_dead.latents > 0).sum(dim=-1)
        self.assertTrue((active_per_token <= 6).all().item())
        self.assertEqual(out_no_dead.aux_loss.item(), 0.0)

        # Force 5 dead features (< auxk_k to test clamping) with positive pre-acts below top-6
        dead_ids = [0, 1, 2, 3, 4]
        with torch.no_grad():
            model.b_enc.fill_(2.0)
            model.b_enc[dead_ids] = 0.05
            model.tokens_since_active.zero_()
            model.tokens_since_active[dead_ids] = 500

        model.zero_grad()
        out_dead = model(x)
        self.assertGreater(out_dead.aux_loss.item(), 0.0)
        self.assertGreater(out_dead.metrics["dead_latents_frac"].item(), 0.0)

        out_dead.aux_loss.backward()
        self.assertIsNotNone(model.W_enc.grad)
        self.assertIsNotNone(model.W_dec.grad)
        self.assertGreater(model.W_enc.grad[dead_ids].abs().sum().item(), 0.0)
        self.assertGreater(model.W_dec.grad[:, dead_ids].abs().sum().item(), 0.0)

        alive_mask = torch.ones(model.d_hidden, dtype=torch.bool)
        alive_mask[dead_ids] = False
        self.assertEqual(model.W_enc.grad[alive_mask].abs().sum().item(), 0.0)

    def test_jumprelu_ste_forward_and_threshold_gradient(self) -> None:
        model = JumpReLUSAE(
            d_in=16,
            expansion_factor=4,
            initial_threshold=0.1,
            bandwidth=0.25,
            sparsity_coef=0.05,
        )
        x = _make_synthetic_batch(64, 16, seed=6)
        out = model(x)

        expected_latents = out.pre_acts * (out.pre_acts > model.threshold).to(x.dtype)
        self.assertTrue(torch.allclose(out.latents, expected_latents, atol=1e-6))

        out.loss.backward()
        self.assertIsNotNone(model.log_threshold.grad)
        self.assertTrue(torch.isfinite(model.log_threshold.grad).all().item())
        self.assertGreater(model.log_threshold.grad.abs().sum().item(), 0.0)

        model.zero_grad()
        x_3d = x.reshape(8, 8, 16)
        out_3d = model(x_3d)
        out_3d.loss.backward()
        self.assertEqual(model.log_threshold.grad.shape, (model.d_hidden,))
        self.assertTrue(torch.isfinite(model.log_threshold.grad).all().item())

    def test_short_training_loop_reduces_loss(self) -> None:
        torch.manual_seed(42)
        d_in = 16
        x = _make_synthetic_batch(128, d_in, seed=7)

        variants = {
            "l1": L1SAE(d_in=d_in, expansion_factor=4, l1_coef=1e-3),
            "topk": TopKSAE(
                d_in=d_in, expansion_factor=4, k=8, auxk_k=16, dead_token_threshold=256
            ),
            "jumprelu": JumpReLUSAE(
                d_in=d_in,
                expansion_factor=4,
                initial_threshold=0.05,
                bandwidth=0.1,
                sparsity_coef=1e-3,
            ),
        }

        for variant, model in variants.items():
            with self.subTest(variant=variant):
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
                initial_loss = None
                final_loss = None

                for step in range(25):
                    optimizer.zero_grad()
                    out = model(x)
                    if step == 0:
                        initial_loss = out.loss.item()
                    out.loss.backward()
                    model.remove_parallel_decoder_grad()
                    optimizer.step()
                    model.normalize_decoder_weights()
                    final_loss = out.loss.item()

                self.assertIsNotNone(initial_loss)
                self.assertIsNotNone(final_loss)
                self.assertLess(final_loss, initial_loss)
                col_norms = model.W_dec.norm(p=2, dim=0)
                self.assertTrue(
                    torch.allclose(col_norms, torch.ones_like(col_norms), atol=1e-5)
                )

    def test_checkpoint_save_and_load_roundtrip(self) -> None:
        models = {
            "l1": L1SAE(d_in=16, expansion_factor=4, l1_coef=0.02),
            "topk": TopKSAE(
                d_in=16, expansion_factor=4, k=6, auxk_k=12, dead_token_threshold=500
            ),
            "jumprelu": JumpReLUSAE(
                d_in=16,
                expansion_factor=4,
                initial_threshold=0.05,
                bandwidth=0.02,
                sparsity_coef=0.01,
            ),
        }
        x = _make_synthetic_batch(16, 16, seed=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            for variant, model in models.items():
                with self.subTest(variant=variant):
                    model.train()
                    _ = model(x)
                    model.eval()
                    ref_out = model(x)

                    ckpt_path = Path(tmpdir) / f"{variant}_test.pt"
                    model.save_checkpoint(ckpt_path, extra={"step": 10})

                    loaded, payload = load_sae_checkpoint(ckpt_path)
                    loaded.eval()
                    loaded_out = loaded(x)

                    self.assertIs(type(loaded), type(model))
                    self.assertEqual(payload["extra"]["step"], 10)
                    self.assertTrue(
                        torch.equal(loaded.tokens_since_active, model.tokens_since_active)
                    )
                    self.assertTrue(
                        torch.allclose(loaded_out.x_hat, ref_out.x_hat, atol=1e-6)
                    )
                    self.assertTrue(
                        torch.allclose(loaded_out.latents, ref_out.latents, atol=1e-6)
                    )

    def test_global_rms_input_scaling_and_checkpoint_roundtrip(self) -> None:
        x_large = _make_synthetic_batch(64, 16, seed=9) * 30.0  # variance ~900
        models = {
            "l1": L1SAE(d_in=16, expansion_factor=4, l1_coef=1e-2),
            "topk": TopKSAE(
                d_in=16, expansion_factor=4, k=8, auxk_k=16, dead_token_threshold=100
            ),
            "jumprelu": JumpReLUSAE(
                d_in=16,
                expansion_factor=4,
                initial_threshold=0.5,
                bandwidth=0.25,
                sparsity_coef=2e-3,
            ),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            for variant, model in models.items():
                with self.subTest(variant=variant):
                    rms = model.set_input_scale_from_activations(x_large)
                    self.assertGreater(rms, 20.0)
                    out = model(x_large)
                    # Normalized training MSE stays O(1), while x_hat is unscaled back to raw scale
                    self.assertLess(out.mse_loss.item(), 10.0)
                    self.assertGreater(out.metrics["raw_mse"].item(), 100.0)
                    self.assertTrue(
                        torch.allclose(
                            model.get_decoder_direction(0).norm(p=2),
                            torch.tensor(1.0),
                            atol=1e-5,
                        )
                    )
                    self.assertTrue(
                        torch.allclose(
                            model.get_steering_direction(0, scale_by_input_rms=True).norm(p=2),
                            torch.tensor(rms),
                            atol=1e-4,
                        )
                    )

                    ckpt = Path(tmpdir) / f"{variant}_scaled.pt"
                    model.save_checkpoint(ckpt)
                    loaded, _ = load_sae_checkpoint(ckpt)
                    loaded.eval()
                    model.eval()
                    self.assertTrue(
                        torch.allclose(loaded.input_scale, model.input_scale, atol=1e-6)
                    )
                    self.assertTrue(
                        torch.allclose(loaded(x_large).x_hat, model(x_large).x_hat, atol=1e-5)
                    )


if __name__ == "__main__":
    unittest.main()
