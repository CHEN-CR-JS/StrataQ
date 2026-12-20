"""Pure-Python backward-compatibility verification suite for StrataQ (`strataq` <-> `memt_qwen4`).

Verifies:
1. Both `import strataq` and `import memt_qwen4` load cleanly with ZERO eager ML dependencies.
2. Exact class/function object identity (`is`) across `strataq.*` and `memt_qwen4.*` shims.
3. Both legacy config JSON (`"memt"`, `"model_type": "memt_qwen4_moe"`, `"architectures": ["MemTQwen4MoeForCausalLM"]`)
   and canonical StrataQ config JSON (`"strataq"`, `"model_type": "strataq_qwen4_moe"`,
   `"architectures": ["StrataQQwen4MoeForCausalLM"]`) load cleanly and pass `.validate(strict=True)`.
4. Legacy `"memt-memory-v1"` and canonical `"strataq-memory-v1"` snapshots both load cleanly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


class TestStrataQBackwardCompat(unittest.TestCase):
    def test_zero_ml_deps_on_both_strataq_and_memt_qwen4_imports(self) -> None:
        probe = (
            "import json, sys; "
            f"sys.path.insert(0, {SRC_DIR!r}); "
            "before = set(sys.modules); "
            "import strataq, memt_qwen4, strataq.config, memt_qwen4.config, "
            "strataq.snapshot, memt_qwen4.snapshot, "
            "strataq.memory.auto_profile, memt_qwen4.memory.auto_profile; "
            "forbidden = {'torch', 'transformers', 'numpy', 'safetensors', 'sglang'}; "
            "print(json.dumps(sorted(forbidden & (set(sys.modules) - before))))"
        )
        cp = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=str(REPO_ROOT),
            env={**os.environ, "PYTHONPATH": SRC_DIR},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cp.returncode, 0, cp.stdout + cp.stderr)
        self.assertEqual(json.loads(cp.stdout), [])

    def test_exact_object_identity_across_strataq_and_memt_qwen4_shim(self) -> None:
        import memt_qwen4
        import memt_qwen4.backbone.adapter
        import memt_qwen4.config
        import memt_qwen4.memory.auto_profile
        import memt_qwen4.memory.block
        import memt_qwen4.memory.memt_v3_adapter
        import memt_qwen4.memory.qsa_l2_page_bank
        import memt_qwen4.memory.qsa_parametric_cache
        import memt_qwen4.session
        import memt_qwen4.sglang_adapter.qwen4_exp
        import memt_qwen4.snapshot
        import memt_qwen4.training
        import strataq
        import strataq.backbone.adapter
        import strataq.config
        import strataq.memory.auto_profile
        import strataq.memory.block
        import strataq.memory.qsa_l2_page_bank
        import strataq.memory.qsa_parametric_cache
        import strataq.memory.strataq_adapter
        import strataq.session
        import strataq.sglang_adapter.qwen4_exp
        import strataq.snapshot
        import strataq.training

        self.assertIs(strataq.config.StrataQConfig, memt_qwen4.config.MemTQwen4Config)
        self.assertIs(strataq.config.StrataQMemoryConfig, memt_qwen4.config.MemTConfig)
        self.assertIs(strataq.StrataQConfig, memt_qwen4.MemTQwen4Config)
        self.assertIs(strataq.StrataQMemoryConfig, memt_qwen4.MemTConfig)

        self.assertIs(
            strataq.backbone.adapter.StrataQHookController,
            memt_qwen4.backbone.adapter.MemTHookController,
        )
        self.assertIs(
            strataq.backbone.adapter.StrataQQwen4MoeForCausalLM,
            memt_qwen4.backbone.adapter.MemTQwen4MoeForCausalLM,
        )
        self.assertIs(strataq.session.StrataQSession, memt_qwen4.session.MemTQwen4Session)
        self.assertIs(strataq.training.StrataQTrainer, memt_qwen4.training.MemTTrainer)
        self.assertIs(
            strataq.memory.block.save_strataq_adapter,
            memt_qwen4.memory.block.save_memt_adapter,
        )
        self.assertIs(
            strataq.memory.block.load_strataq_adapter,
            memt_qwen4.memory.block.load_memt_adapter,
        )
        self.assertIs(
            strataq.memory.strataq_adapter.StrataQAdapterStack,
            memt_qwen4.memory.memt_v3_adapter.MemTV3AdapterStack,
        )
        self.assertIs(
            strataq.memory.qsa_parametric_cache.StrataQSessionState,
            memt_qwen4.memory.qsa_parametric_cache.MemTV3SessionState,
        )
        self.assertIs(
            strataq.memory.qsa_l2_page_bank.StrataQL2Page,
            memt_qwen4.memory.qsa_l2_page_bank.MemTV4L2Page,
        )
        self.assertIs(
            strataq.memory.qsa_l2_page_bank.StrataQL2PageBank,
            memt_qwen4.memory.qsa_l2_page_bank.MemTV4L2PageBank,
        )
        self.assertIs(
            strataq.sglang_adapter.qwen4_exp.is_strataq_adapter_weight,
            memt_qwen4.sglang_adapter.qwen4_exp.is_memt_adapter_weight,
        )
        self.assertIs(
            strataq.snapshot.SnapshotError,
            memt_qwen4.snapshot.SnapshotError,
        )
        self.assertIs(
            strataq.memory.auto_profile.resolve_strataq_memory_profile,
            memt_qwen4.memory.auto_profile.resolve_strataq_memory_profile,
        )
        self.assertIs(
            strataq.memory.auto_profile.STRATAQ_MEMORY_PRESETS,
            memt_qwen4.memory.auto_profile.STRATAQ_MEMORY_PRESETS,
        )

    def test_legacy_memt_and_new_strataq_config_json_strict_validation(self) -> None:
        import memt_qwen4.config as legacy_cfg_mod
        import strataq.config as strataq_cfg_mod

        base_dict = strataq_cfg_mod.StrataQConfig().to_dict()
        self.assertIn("strataq", base_dict)
        self.assertEqual(base_dict["model_type"], "strataq_qwen4_moe")
        self.assertEqual(list(base_dict["architectures"]), ["StrataQQwen4MoeForCausalLM"])

        legacy_dict = dict(base_dict)
        memt_section = dict(legacy_dict.pop("strataq"))
        legacy_dict["memt"] = memt_section
        legacy_dict["model_type"] = "memt_qwen4_moe"
        legacy_dict["architectures"] = ["MemTQwen4MoeForCausalLM"]

        new_dict = dict(base_dict)
        new_dict["model_type"] = "strataq_qwen4_moe"
        new_dict["architectures"] = ["StrataQQwen4MoeForCausalLM"]

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            legacy_file = td_path / "legacy_memt_config.json"
            new_file = td_path / "new_strataq_config.json"
            legacy_file.write_text(json.dumps(legacy_dict, indent=2), encoding="utf-8")
            new_file.write_text(json.dumps(new_dict, indent=2), encoding="utf-8")

            c_legacy = legacy_cfg_mod.MemTQwen4Config.from_json_file(legacy_file)
            c_new = strataq_cfg_mod.StrataQConfig.from_json_file(new_file)

            self.assertEqual(c_legacy.validate(strict=True), [])
            self.assertEqual(c_new.validate(strict=True), [])
            self.assertIs(c_legacy.strataq, c_legacy.memt)
            self.assertIs(c_new.strataq, c_new.memt)
            self.assertEqual(c_legacy.memory_param_count(), 450_931_360)
            self.assertEqual(c_new.memory_param_count(), 450_931_360)
            self.assertEqual(c_legacy.state_bytes_fp32(), 41_943_040)
            self.assertEqual(c_new.state_bytes_fp32(), 41_943_040)

    def test_legacy_and_strataq_snapshot_wire_formats_both_load(self) -> None:
        from strataq.snapshot import (
            SNAPSHOT_CODEC,
            SNAPSHOT_FORMAT,
            SafeTensorRecord,
            load_memory_snapshot,
            save_memory_snapshot,
            write_safetensors_file,
        )

        self.assertEqual(SNAPSHOT_FORMAT, "strataq-memory-v1")
        ident = "a" * 64
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            new_snap = td_path / "strataq_v1.safetensors"
            save_memory_snapshot(new_snap, {3: [[[[1.0, 2.0], [3.0, 4.0]]]]}, ident)
            st_new, meta_new = load_memory_snapshot(new_snap, expected_identity=ident)
            self.assertEqual(meta_new["format"], "strataq-memory-v1")
            self.assertIn(3, st_new)

            legacy_snap = td_path / "legacy_memt_v1.safetensors"
            write_safetensors_file(
                legacy_snap,
                {"memory.3": SafeTensorRecord("F32", (1, 1, 2, 2), st_new[3][1])},
                metadata={
                    "format": "memt-memory-v1",
                    "identity": ident,
                    "codec": SNAPSHOT_CODEC,
                },
            )
            st_leg, meta_leg = load_memory_snapshot(legacy_snap, expected_identity=ident)
            self.assertEqual(meta_leg["format"], "memt-memory-v1")
            self.assertEqual(st_leg[3], st_new[3])


if __name__ == "__main__":
    unittest.main()
