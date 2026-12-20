"""Pure-Python unit tests for StrataQ dual-tier v2 config, v2 dataset generator, and zero-leakage guards."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strataq.config import StrataQConfig, plan_colab_resources
from strataq.data.production_datasets import FORBIDDEN_TRAIN_ENTITIES
from strataq.data.production_datasets_v2 import (
    V2_MEMORY_CATEGORIES,
    generate_v2_multisession_dataset,
    verify_v2_zero_leakage,
)
from strataq.memory.hopfield_bank import expected_hopfield_bank_param_count


class TestStrataQV2ConfigAndData(unittest.TestCase):
    def test_v1_backward_compat_and_v2_configs(self) -> None:
        v1 = StrataQConfig.from_json_file("configs/qwen4_35b_a3b_fp8_strataq.json")
        v1.validate(strict=True)
        self.assertFalse(v1.strataq.is_dual_tier_v2)
        self.assertEqual(v1.memory_param_count(), 450_931_360)
        self.assertEqual(v1.state_bytes_fp32(), 41_943_040)
        self.assertNotIn("memory_architecture", v1.strataq.to_dict())

        v2f = StrataQConfig.from_json_file("configs/qwen4_35b_a3b_fp8_memt_v2.json")
        v2b = StrataQConfig.from_json_file("configs/qwen4_35b_a3b_bf16_memt_v2.json")
        v2f.validate(strict=True)
        v2b.validate(strict=True)
        self.assertTrue(v2f.strataq.is_dual_tier_v2)
        self.assertEqual(v2f.memory_param_count(), v2b.memory_param_count())
        self.assertGreater(v2f.memory_param_count(), 1_000_000_000)
        self.assertGreater(expected_hopfield_bank_param_count(), 10_000_000)

        p_fp8 = plan_colab_resources(v2f, "G4_96GB", mode="train")
        p_bf16 = plan_colab_resources(v2b, "G4_96GB", mode="infer")
        self.assertTrue(p_fp8.feasible)
        self.assertTrue(p_bf16.feasible)

    def test_v2_multisession_dataset_diversity_and_zero_leakage(self) -> None:
        samples = generate_v2_multisession_dataset(
            210,
            seed=2026,
            zh_ratio=0.25,
            extra_forbidden_entities=("Caroline", "Melanie", "ForbiddenProj"),
        )
        self.assertEqual(len(samples), 210)
        cats = {s.category for s in samples}
        self.assertEqual(cats, set(V2_MEMORY_CATEGORIES))
        self.assertTrue(all(len(s.history_chunks) >= 5 for s in samples))
        audit = verify_v2_zero_leakage(
            samples,
            forbidden_entities=set(FORBIDDEN_TRAIN_ENTITIES) | {"Caroline", "Melanie", "ForbiddenProj"},
        )
        self.assertTrue(audit["clean"])

    def test_build_public_v2_and_private_replay_roundtrip(self) -> None:
        scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import build_v2_and_private_datasets as bv2
        import stage2_real_qwen4_train as s2

        cfg = StrataQConfig.from_json_file("configs/qwen4_35b_a3b_fp8_memt_v2.json")
        tok = s2.build_stage2_tokenizer(cfg, None, dry_run=True)

        fake_docs = [
            "Parametric memory systems preserve associative context across long horizons. " * 25
            for _ in range(12)
        ]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            pub_gz = td_path / "production_dataset_v2.jsonl.gz"
            with (
                mock.patch.object(bv2, "stream_production_cpt_docs", return_value=("mock_cpt", fake_docs)),
                mock.patch.object(bv2, "stream_extra_multihop_train_samples", return_value=[]),
            ):
                pub_sum = bv2.build_public_v2_dataset(
                    cfg=cfg,
                    tokenizer=tok,
                    output_gz=pub_gz,
                    blacklist_path=None,
                    num_cpt_samples=3,
                    num_v2_synth=14,
                    num_real_qa=0,
                    chunk_tokens=128,
                    target_tokens=32,
                    seed=2026,
                )
            self.assertEqual(pub_sum["num_cpt_samples"], 3)
            self.assertEqual(pub_sum["num_distill_samples"], 14)

            loaded_pub = s2.load_hybrid_dataset_jsonl(
                pub_gz, expected_eos_token_id=tok.eos_token_id, dataset_mode="production", verify_leakage=True
            )
            self.assertEqual(loaded_pub.num_cpt_samples, 3)
            self.assertEqual(loaded_pub.num_memory_samples, 14)

            priv_in = td_path / "private_sessions_train_sanitized.jsonl.gz"
            with gzip.open(priv_in, "wt", encoding="utf-8") as fh:
                for i in range(4):
                    fh.write(
                        json.dumps(
                            {
                                "session_id": f"ps_{i}",
                                "timestamp": "2026-11-01",
                                "turns": [
                                    {"role": "user", "content": f"Remember my mock project Cobalt-{i} uses port 90{i}0."},
                                    {"role": "assistant", "content": f"Noted that Cobalt-{i} listens on port 90{i}0."},
                                    {"role": "user", "content": f"Which port does Cobalt-{i} use?"},
                                    {"role": "assistant", "content": f"Cobalt-{i} uses port 90{i}0 as recorded earlier."},
                                ],
                            }
                        )
                        + "\n"
                    )
            priv_gz = td_path / "private_replay_dataset_v2.jsonl.gz"
            priv_sum = bv2.build_private_replay_dataset(
                tokenizer=tok,
                private_train_gz=priv_in,
                public_v2_gz=pub_gz,
                output_gz=priv_gz,
                replay_ratio=0.45,
                chunk_tokens=128,
                max_private_samples=50,
                seed=2027,
            )
            self.assertGreaterEqual(priv_sum["private_distill_samples"], 4)
            loaded_priv = s2.load_hybrid_dataset_jsonl(
                priv_gz, expected_eos_token_id=tok.eos_token_id, dataset_mode="production", verify_leakage=True
            )
            self.assertGreaterEqual(loaded_priv.num_memory_samples, 4)


if __name__ == "__main__":
    unittest.main()
