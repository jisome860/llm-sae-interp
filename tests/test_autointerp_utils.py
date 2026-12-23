"""Offline unit tests for AutoInterp JSON parsing, metrics, and JSONL resume."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.autointerp import (
    compute_binary_metrics,
    load_completed_jsonl,
    parse_json_robust,
    parse_predictions,
)


class TestAutoInterpUtils(unittest.TestCase):
    def test_parse_json_robust_variants(self) -> None:
        self.assertEqual(
            parse_json_robust('{"explanation": "Activates on numbers."}'),
            {"explanation": "Activates on numbers."},
        )
        fenced = 'Sure! Here is the JSON:\n```json\n{"explanation": "Punctuation."}\n```'
        self.assertEqual(parse_json_robust(fenced), {"explanation": "Punctuation."})
        noisy = 'Analysis complete: {"predictions": [1, 0, 1]} Thanks.'
        self.assertEqual(parse_json_robust(noisy), {"predictions": [1, 0, 1]})

    def test_parse_predictions_dict_and_list(self) -> None:
        dict_payload = {
            "predictions": [
                {"id": 2, "active": False},
                {"id": 1, "active": True},
                {"id": 3, "active": 1},
            ]
        }
        self.assertEqual(parse_predictions(dict_payload, 3), [1, 0, 1])
        self.assertEqual(parse_predictions({"predictions": [0, 1, 0, 1]}, 4), [0, 1, 0, 1])

    def test_compute_binary_metrics(self) -> None:
        m = compute_binary_metrics([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1])
        self.assertEqual(m["tp"], 2)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["tn"], 2)
        self.assertEqual(m["fn"], 1)
        self.assertAlmostEqual(m["accuracy"], 4 / 6, places=3)
        self.assertAlmostEqual(m["f1"], 2 / 3, places=3)

    def test_load_completed_jsonl_skips_errors_and_corrupt_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "log.jsonl"
            p.write_text(
                "\n".join(
                    [
                        json.dumps({"feature_id": 10, "status": "ok", "f1": 0.8}),
                        json.dumps({"feature_id": 11, "status": "error", "error": "timeout"}),
                        "{corrupt trailing line",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            done = load_completed_jsonl(p)
            self.assertEqual(list(done.keys()), [10])


if __name__ == "__main__":
    unittest.main()
