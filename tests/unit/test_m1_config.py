"""Unit tests for M1 Features F1 & F2: Packaging, Verified Qwen4 Configs & Colab Planner."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import strataq
from strataq.config import (
    COLAB_GPU_SPECS,
    ColabGPUSpec,
    ConfigValidationError,
    StrataQMemoryConfig,
    StrataQConfig,
    Qwen4BackboneSpec,
    ResourcePlan,
    _rope_param_values_equal,
    normalize_layer_types,
    plan_colab_resources,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


# ---------------------------------------------------------------------------
# 1. Packaging & Public Import Hygiene
# ---------------------------------------------------------------------------


def test_pyproject_toml_metadata_and_tooling() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "strataq"
    assert project["requires-python"] == ">=3.11"
    assert project["license"] == {"text": "MIT"}
    assert project["dependencies"] == []
    assert "strataq" in project["scripts"]
    assert project["scripts"]["strataq"] == "strataq.cli:main"
    assert "strataq-qwen4" in project["scripts"]
    assert project["scripts"]["strataq-qwen4"] == "strataq.cli:main"
    assert "memt-qwen4" in project["scripts"]
    assert project["scripts"]["memt-qwen4"] == "strataq.cli:main"

    extras = project["optional-dependencies"]
    for extra in ("torch", "colab", "sglang", "dev"):
        assert extra in extras and len(extras[extra]) > 0
    assert any(dep.startswith("transformers>=5.27.1") for dep in extras["torch"])
    assert data["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]
    assert data["tool"]["ruff"]["target-version"] == "py311"
    assert data["tool"]["pytest"]["ini_options"]["pythonpath"] == ["src"]


def test_public_import_hygiene_zero_ml_deps() -> None:
    src_dir = str(REPO_ROOT / "src")
    probe = (
        "import json, sys; "
        f"sys.path.insert(0, {src_dir!r}); "
        "before = set(sys.modules); "
        "import strataq; "
        "forbidden = {'torch', 'transformers', 'numpy', 'safetensors'}; "
        "print(json.dumps(sorted(forbidden & (set(sys.modules) - before))))"
    )
    cp = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cp.returncode == 0, cp.stdout + cp.stderr
    assert json.loads(cp.stdout) == []
    assert strataq.__version__ == "0.1.0"
    for sym in (
        "COLAB_GPU_SPECS",
        "ColabGPUSpec",
        "ConfigValidationError",
        "StrataQMemoryConfig",
        "StrataQConfig",
        "MemTConfig",
        "MemTQwen4Config",
        "Qwen4BackboneSpec",
        "ResourcePlan",
        "normalize_layer_types",
        "plan_colab_resources",
    ):
        assert hasattr(strataq, sym)


def test_backbone_to_hf_text_config_dict_mapping() -> None:
    spec = Qwen4BackboneSpec()
    hf_dict = spec.to_hf_text_config_dict()
    assert hf_dict["model_type"] == "qwen4_moe_text"
    assert hf_dict["output_gate_type"] == "sigmoid"
    assert hf_dict["seed"] == 1234
    assert hf_dict["ple_layer_ids"] == [2]
    assert hf_dict["eos_token_id"] == [248046, 248044]
    assert hf_dict["rope_parameters"]["rope_theta"] == 10_000_000.0
    assert hf_dict["rope_parameters"]["partial_rotary_factor"] == 0.25
    assert hf_dict["rope_parameters"]["mrope_section"] == [11, 11, 10]
    assert len(hf_dict["layer_types"]) == 40
    assert hf_dict["layer_types"][3] == "indexed_attention"
    assert spec.number_of_conv_states == 3


# ---------------------------------------------------------------------------
# 2. Canonical JSON Configs & Round-Trip Serialization
# ---------------------------------------------------------------------------


def test_canonical_bf16_config_strict_valid() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_strataq.json")
    assert cfg.validate(strict=True) == []
    assert cfg.backbone_repo_id == "Qwen/Qwen4-35B-A3B"
    assert cfg.backbone_precision == "bf16"
    assert cfg.ple_device == "cpu"
    assert cfg.ple_precision == "bf16"
    assert cfg.sharded_ple_loader is True
    assert cfg.backbone.num_experts == 256
    assert cfg.backbone.num_experts_per_tok == 8
    assert cfg.backbone.hc_count == 4
    assert cfg.backbone.hc_lowrank == 256
    assert cfg.backbone.indexer_head_dim == 128
    assert cfg.backbone.ple_layer_ids == (2,)
    assert cfg.backbone.ngram_vocab_size_base == 10_000_000
    assert cfg.backbone.split_ngram_parts == 128
    assert cfg.backbone.max_position_embeddings == 1_048_576
    assert cfg.backbone.eos_token_id == (248_046, 248_044)
    assert cfg.backbone.backbone_gdn_output_gate_type == "sigmoid"
    assert cfg.strataq.output_gate_type == "silu"
    assert cfg.strataq.memory_layer_indices == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert cfg.memory_param_count() == 450_931_360
    assert cfg.adapter_bytes_bf16() == 901_862_720
    assert cfg.state_bytes_fp32() == 41_943_040


def test_canonical_fp8_config_strict_valid() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")
    assert cfg.validate(strict=True) == []
    assert cfg.backbone_repo_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert cfg.backbone_precision == "fp8"
    assert cfg.ple_precision == "fp8"
    assert cfg.backbone.quantization_method == "fp8"
    assert cfg.backbone.quantization_block_size == (128, 128)
    assert cfg.memory_param_count() == 450_931_360
    assert cfg.state_bytes_fp32() == 41_943_040


def test_canonical_tiny_synthetic_config_strict_valid() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_tiny_synthetic_strataq.json")
    assert cfg.validate(strict=True) == []
    assert cfg.backbone.num_hidden_layers == 4
    assert cfg.backbone.hc_count == 4
    assert cfg.backbone.ple_layer_ids == (2,)
    assert cfg.backbone.num_experts == 8
    assert cfg.backbone.num_experts_per_tok == 2
    assert cfg.backbone.qsa_layer_indices == (3,)
    assert cfg.strataq.memory_layer_indices == (3,)
    assert cfg.memory_param_count() == 393_540
    assert cfg.state_bytes_fp32() == 65_536


@pytest.mark.parametrize(
    "filename",
    [
        "qwen4_35b_a3b_strataq.json",
        "qwen4_35b_a3b_fp8_strataq.json",
        "qwen4_tiny_synthetic_strataq.json",
    ],
)
def test_config_dict_json_roundtrip(filename: str) -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / filename)
    serialized = json.dumps(cfg.to_dict())
    reloaded = StrataQConfig.from_dict(json.loads(serialized))
    assert reloaded == cfg
    assert reloaded.validate(strict=True) == []


def test_config_to_json_file_and_from_json_file_roundtrip(tmp_path: Path) -> None:
    cfg = StrataQConfig()
    out_file = tmp_path / "nested" / "config.json"
    cfg.to_json_file(out_file)
    reloaded = StrataQConfig.from_json_file(out_file)
    assert reloaded == cfg


def test_from_json_file_and_from_dict_error_guards(tmp_path: Path) -> None:
    with pytest.raises(ConfigValidationError):
        StrataQConfig.from_json_file(tmp_path / "does_not_exist.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        StrataQConfig.from_json_file(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        StrataQConfig.from_json_file(list_json)

    d = StrataQConfig().to_dict()
    d["unexpected_top_key"] = True
    with pytest.raises(ConfigValidationError, match="Unknown top-level"):
        StrataQConfig.from_dict(d)

    d2 = StrataQConfig().to_dict()
    d2["strataq"]["output_gate_types"] = "silu"
    with pytest.raises(ConfigValidationError, match=r"Unknown (?:strataq|memt)"):
        StrataQConfig.from_dict(d2)

    d3 = StrataQConfig().to_dict()
    d3["backbone"]["nonexistent_knob"] = 1
    with pytest.raises(ConfigValidationError, match="Unknown backbone"):
        StrataQConfig.from_dict(d3)


def test_backbone_from_dict_hf_aliases_and_scalar_eos() -> None:
    raw = Qwen4BackboneSpec().to_hf_text_config_dict()
    raw["model_type"] = "qwen4_moe"
    raw["eos_token_id"] = 248046
    spec = Qwen4BackboneSpec.from_dict(raw)
    assert spec.backbone_gdn_output_gate_type == "sigmoid"
    assert spec.ple_seed == 1234
    assert spec.eos_token_id == (248046,)
    assert spec.rope_theta == 10_000_000.0


# ---------------------------------------------------------------------------
# 3. Layer-Type Normalization & Memory Attachment
# ---------------------------------------------------------------------------


def test_normalize_layer_types_bidirectional() -> None:
    raw = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    as_indexed = normalize_layer_types(raw)
    assert as_indexed == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "indexed_attention",
    )
    assert StrataQConfig.normalize_layer_types(raw) == as_indexed
    assert Qwen4BackboneSpec.normalize_layer_types(raw) == as_indexed

    as_full = normalize_layer_types(as_indexed, target="full_attention")
    assert as_full == tuple(raw)


def test_normalize_layer_types_rejects_invalid_inputs() -> None:
    with pytest.raises(ConfigValidationError):
        normalize_layer_types("full_attention")  # type: ignore[arg-type]
    with pytest.raises(ConfigValidationError):
        normalize_layer_types(["linear_attention", "sliding_attention"])
    with pytest.raises(ConfigValidationError):
        normalize_layer_types(["linear_attention"], target="sliding_attention")

    cfg = StrataQConfig()
    cfg.backbone.layer_types = ("linear_attention", "indexed_attention")
    with pytest.raises(ConfigValidationError, match="num_hidden_layers"):
        cfg.validate()


@pytest.mark.parametrize(
    "bad_layers",
    [
        (),
        (0,),
        (1,),
        (3, 3),
        (7, 3),
        (-1,),
        (40,),
    ],
)
def test_invalid_memory_layer_indices_rejected(bad_layers: tuple[int, ...]) -> None:
    cfg = StrataQConfig()
    cfg.strataq.memory_layer_indices = bad_layers
    with pytest.raises(ConfigValidationError):
        cfg.validate()


def test_partial_qsa_attachment_warns_and_fails_strict() -> None:
    cfg = StrataQConfig()
    cfg.strataq.memory_layer_indices = (3, 7)
    warns = cfg.validate(strict=False)
    assert any("Partial QSA" in w for w in warns)
    with pytest.raises(ConfigValidationError, match="Strict validation failed"):
        cfg.validate(strict=True)


def test_memt_head_geometry_mismatch_rejected() -> None:
    cfg = StrataQConfig()
    cfg.strataq.num_heads = 8
    with pytest.raises(ConfigValidationError, match="num_heads"):
        cfg.validate()

    cfg2 = StrataQConfig()
    cfg2.strataq.head_dim = 128
    with pytest.raises(ConfigValidationError, match="head_dim"):
        cfg2.validate()


# ---------------------------------------------------------------------------
# 4. Attention Backend & output_gate_type Separation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("good_attn", ["sdpa", "eager"])
def test_supported_attention_backends_pass(good_attn: str) -> None:
    cfg = StrataQConfig()
    cfg.backbone.attn_implementation = good_attn
    assert cfg.validate(strict=True) == []


@pytest.mark.parametrize("bad_attn", ["flash_attention_2", "flex_attention", "", "flash_attention_3"])
def test_unsupported_attention_backends_rejected(bad_attn: str) -> None:
    cfg = StrataQConfig()
    cfg.backbone.attn_implementation = bad_attn
    with pytest.raises(ConfigValidationError, match="attn_implementation"):
        cfg.validate()


def test_output_gate_type_collision_rejected() -> None:
    cfg1 = StrataQConfig()
    cfg1.strataq.output_gate_type = "sigmoid"
    with pytest.raises(ConfigValidationError, match=r"(?:strataq|memt)\.output_gate_type"):
        cfg1.validate()

    cfg2 = StrataQConfig()
    cfg2.backbone.backbone_gdn_output_gate_type = "silu"
    with pytest.raises(ConfigValidationError, match="backbone_gdn_output_gate_type"):
        cfg2.validate()


def test_invalid_memt_gdn_and_state_policy_rejected() -> None:
    cfg1 = StrataQConfig()
    cfg1.strataq.gdn_version = "gdn1"
    with pytest.raises(ConfigValidationError):
        cfg1.validate()

    cfg2 = StrataQConfig()
    cfg2.strataq.stable_gdn2_sqrt_erase_gate = False
    with pytest.raises(ConfigValidationError):
        cfg2.validate()

    cfg3 = StrataQConfig()
    cfg3.strataq.output_gate_softcap_limit = float("nan")
    with pytest.raises(ConfigValidationError):
        cfg3.validate()

    cfg4 = StrataQConfig()
    cfg4.strataq.linear_attention_state_policy = "carry"
    with pytest.raises(ConfigValidationError):
        cfg4.validate()


# ---------------------------------------------------------------------------
# 5. Hugging Face Qwen4MoeTextConfig Class-Default Trap Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field_name", "trap_value"),
    [
        ("num_experts", 512),
        ("num_experts_per_tok", 10),
        ("hc_lowrank", 320),
        ("indexer_head_dim", 256),
        ("ple_layer_ids", ()),
        ("ngram_vocab_size_base", 20_000_000),
        ("split_ngram_parts", 512),
        ("max_position_embeddings", 32_768),
    ],
)
def test_transformers_default_traps_warn_and_fail_strict(
    field_name: str, trap_value: Any
) -> None:
    cfg = StrataQConfig()
    setattr(cfg.backbone, field_name, trap_value)
    warns = cfg.validate(strict=False)
    assert any(field_name in w and "default trap" in w for w in warns)
    with pytest.raises(ConfigValidationError, match=field_name):
        cfg.validate(strict=True)


def test_all_eight_transformers_traps_simultaneously() -> None:
    cfg = StrataQConfig()
    cfg.backbone.num_experts = 512
    cfg.backbone.num_experts_per_tok = 10
    cfg.backbone.hc_lowrank = 320
    cfg.backbone.indexer_head_dim = 256
    cfg.backbone.ple_layer_ids = ()
    cfg.backbone.ngram_vocab_size_base = 20_000_000
    cfg.backbone.split_ngram_parts = 512
    cfg.backbone.max_position_embeddings = 32_768
    warns = cfg.validate(strict=False)
    trap_warns = [w for w in warns if "default trap" in w]
    assert len(trap_warns) == 8


# ---------------------------------------------------------------------------
# 6. QSA / PLE / MoE / HC / MemT Invariants & Corner Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "attr", "bad_val"),
    [
        ("backbone", "indexer_kv_heads", 2),
        ("backbone", "indexer_budget", 2050),
        ("backbone", "partial_rotary_factor", 1.0),
        ("backbone", "mrope_section", (10, 10, 10)),
        ("backbone", "ple_layer_ids", (0,)),
        ("backbone", "ple_layer_ids", (41,)),
        ("backbone", "ple_layer_ids", (4,)),  # layer index 3 is QSA
        ("backbone", "ple_layer_ids", (2, 2)),
        ("backbone", "eos_token_id", ()),
        ("backbone", "ple_embed_dim", 17),
        ("backbone", "num_experts_per_tok", 257),
        ("backbone", "num_experts_per_tok", 0),
        ("backbone", "num_experts", 0),
        ("backbone", "hc_count", 1),
        ("backbone", "hc_count", True),
        ("backbone", "num_hidden_layers", 0),
        ("backbone", "rope_theta", float("inf")),
        ("backbone", "rms_norm_eps", float("nan")),
        ("strataq", "half_life_min", 65_536.0),
        ("strataq", "half_life_min", 0.0),
        ("strataq", "wy_tile_tokens", 0),
        ("strataq", "chunk_tokens", 2050),
        ("strataq", "num_memory_experts", 0),
        ("strataq", "num_memory_experts", True),
        ("strataq", "window_steps", 0),
    ],
)
def test_structural_and_corner_invariants_rejected(
    target: str, attr: str, bad_val: Any
) -> None:
    cfg = StrataQConfig()
    obj = cfg.backbone if target == "backbone" else cfg.strataq
    setattr(obj, attr, bad_val)
    with pytest.raises(ConfigValidationError):
        cfg.validate()


def test_unsharded_large_bf16_ple_and_cuda_ple_warnings() -> None:
    cfg = StrataQConfig()
    cfg.sharded_ple_loader = False
    warns = cfg.validate(strict=False)
    assert any("82 GB" in w for w in warns)

    cfg2 = StrataQConfig()
    cfg2.ple_device = "cuda"
    warns2 = cfg2.validate(strict=False)
    assert any("GPU-resident PLE" in w for w in warns2)


# ---------------------------------------------------------------------------
# 7. Exact Param Count & FP32 State Scaling
# ---------------------------------------------------------------------------


def test_exact_param_and_state_scaling_single_and_mos() -> None:
    cfg = StrataQConfig()
    assert cfg.memory_param_count() == 450_931_360
    assert cfg.state_bytes_fp32() == 41_943_040
    assert cfg.adapter_bytes_bf16() == 901_862_720

    cfg.strataq.num_memory_experts = 2
    assert cfg.memory_param_count() == 901_903_680
    assert cfg.state_bytes_fp32() == 83_886_080

    cfg.strataq.num_memory_experts = 4
    assert cfg.memory_param_count() == 1_803_807_360
    assert cfg.state_bytes_fp32() == 167_772_160


# ---------------------------------------------------------------------------
# 8. Colab Resource Planner Across All 6 SKUs x 2 Modes & Hazards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sku", "infer_ok", "train_ok"),
    [
        ("T4", False, False),
        ("L4", False, False),
        ("A100_40GB", False, False),
        ("A100_80GB", True, False),
        ("G4_96GB", True, True),
        ("H100_80GB", True, False),
    ],
)
def test_planner_bf16_35b_verdict_table(sku: str, infer_ok: bool, train_ok: bool) -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_strataq.json")
    p_inf = plan_colab_resources(cfg, sku, mode="infer")
    p_trn = plan_colab_resources(cfg, sku, mode="train")
    assert isinstance(p_inf, ResourcePlan)
    assert p_inf.feasible is infer_ok
    assert p_trn.feasible is train_ok
    assert p_trn.memory_params == 450_931_360
    assert p_trn.memory_state_bytes_fp32 == 41_943_040
    assert math.isclose(p_trn.memory_state_mib_fp32, 40.0, rel_tol=1e-9)
    assert json.loads(json.dumps(p_trn.to_dict()))["gpu_sku"] == sku


@pytest.mark.parametrize(
    ("sku", "infer_ok", "train_ok"),
    [
        ("T4", False, False),
        ("L4", False, False),
        ("A100_40GB", False, False),
        ("A100_80GB", True, True),
        ("G4_96GB", True, True),
        ("H100_80GB", True, True),
    ],
)
def test_planner_fp8_35b_verdict_table(sku: str, infer_ok: bool, train_ok: bool) -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")
    assert plan_colab_resources(cfg, sku, mode="infer").feasible is infer_ok
    assert plan_colab_resources(cfg, sku, mode="train").feasible is train_ok


def test_planner_int4_a100_40gb_and_ple_82gb_spike_detection() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_strataq.json")
    cfg.backbone_precision = "int4"
    cfg.ple_precision = "fp8"
    cfg.sharded_ple_loader = True

    p_l4_inf = plan_colab_resources(cfg, "L4", mode="infer")
    p_l4_trn = plan_colab_resources(cfg, "L4", mode="train")
    assert p_l4_inf.feasible is True
    assert p_l4_trn.feasible is False

    p_a100_40 = plan_colab_resources(cfg, "A100_40GB", mode="train")
    assert p_a100_40.feasible is True
    assert p_a100_40.ple_concat_spike_risk is False

    # Unsharded BF16 PLE -> ~82 GB spike causes RAM OOM on A100_40GB (83.5 GB)
    cfg_unsharded = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_strataq.json")
    cfg_unsharded.backbone_precision = "int4"
    cfg_unsharded.ple_precision = "bf16"
    cfg_unsharded.sharded_ple_loader = False

    p_a100_40_bad = plan_colab_resources(cfg_unsharded, "A100_40GB", mode="train")
    assert p_a100_40_bad.feasible is False
    assert p_a100_40_bad.ple_concat_spike_risk is True
    assert p_a100_40_bad.peak_host_ram_gb > 83.5
    assert any("82 GB" in w for w in p_a100_40_bad.warnings)

    # Even with sharded_ple_loader=True, BF16 PLE on <=85 GB host RAM flags concat risk
    cfg_sharded_bf16 = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_strataq.json")
    p_a100_40_bf16 = plan_colab_resources(cfg_sharded_bf16, "A100_40GB", mode="infer")
    assert p_a100_40_bf16.ple_concat_spike_risk is True
    assert any("82 GB" in w for w in p_a100_40_bf16.warnings)


def test_planner_tiny_synthetic_fits_all_skus_including_t4() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_tiny_synthetic_strataq.json")
    for sku in COLAB_GPU_SPECS:
        for mode in ("infer", "train"):
            plan = plan_colab_resources(cfg, sku, mode=mode)
            assert plan.feasible is True
            assert plan.estimated_vram_gb > 0.0
            assert plan.vram_headroom_gb > 0.0
            assert plan.host_ram_headroom_gb > 0.0
            assert plan.disk_headroom_gb > 0.0


def test_planner_sku_advisories_aliases_and_edge_cases() -> None:
    cfg = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")

    p_h100 = plan_colab_resources(cfg, "h100", mode="train")
    assert p_h100.gpu_sku == "H100_80GB"
    assert any("unassign" in w for w in p_h100.warnings)

    p_g4 = plan_colab_resources(cfg, "g4", mode="train")
    assert p_g4.gpu_sku == "G4_96GB"
    assert any("sm_120" in w for w in p_g4.warnings)

    p_alias = plan_colab_resources(cfg, "a100-40gb", mode="infer")
    assert p_alias.gpu_sku == "A100_40GB"
    assert p_alias.recommended_backbone_precision == "int4"

    # 1M native context plans cleanly; 1M + 1 raises ConfigValidationError
    p_1m = plan_colab_resources(cfg, "G4_96GB", mode="train", seq_len=1_048_576)
    assert p_1m.feasible is False
    assert p_1m.recommended_window_steps == 1
    assert any("chunk" in r.lower() for r in p_1m.recommendations)

    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg, "G4_96GB", mode="train", seq_len=1_048_577)
    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg, "V100", mode="train")
    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg, "G4_96GB", mode="eval")
    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg, "G4_96GB", mode="train", seq_len=0)
    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg, "G4_96GB", mode="train", seq_len=True)

    # MoS E=4 scales state 4x and increases training VRAM
    cfg_mos = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")
    cfg_mos.strataq.num_memory_experts = 4
    p_e1 = plan_colab_resources(cfg, "G4_96GB", mode="train")
    p_e4 = plan_colab_resources(cfg_mos, "G4_96GB", mode="train")
    assert p_e4.memory_state_bytes_fp32 == 4 * p_e1.memory_state_bytes_fp32
    assert p_e4.estimated_vram_gb > p_e1.estimated_vram_gb
    assert isinstance(COLAB_GPU_SPECS["G4_96GB"], ColabGPUSpec)
    assert isinstance(StrataQMemoryConfig(), StrataQMemoryConfig)


# ---------------------------------------------------------------------------
# 9. Iteration 2 Hardening Regression Tests
# ---------------------------------------------------------------------------


def test_hf_text_config_direct_roundtrip_and_rope_conflicts() -> None:
    cfg = StrataQConfig()
    hf_text = cfg.backbone.to_hf_text_config_dict()
    assert hf_text["model_type"] == "qwen4_moe_text"

    # Direct round-trip without manually patching model_type
    b2 = Qwen4BackboneSpec.from_dict(hf_text)
    assert b2.model_type == "qwen4_moe"
    assert b2.text_model_type == "qwen4_moe_text"
    assert StrataQConfig(backbone=b2).validate(strict=True) == []

    # Incompatible explicit text_model_type with model_type='qwen4_moe_text' must fail
    bad_text = dict(hf_text)
    bad_text["text_model_type"] = "other_text_model"
    with pytest.raises(ConfigValidationError, match="Conflicting backbone.model_type"):
        Qwen4BackboneSpec.from_dict(bad_text)

    # Matching top-level + rope_parameters succeeds
    matching = dict(hf_text)
    matching["rope_theta"] = 10_000_000.0
    matching["mrope_section"] = [11, 11, 10]
    matching["mrope_interleaved"] = True
    assert Qwen4BackboneSpec.from_dict(matching).rope_theta == 10_000_000.0

    # Conflicting top-level vs rope_parameters raises ConfigValidationError
    for rope_key, conflicting_val in (
        ("rope_theta", 500_000.0),
        ("partial_rotary_factor", 0.5),
        ("mrope_section", [8, 8, 16]),
        ("mrope_interleaved", False),
        ("mrope_interleaved", 1),
        ("rope_theta", True),
    ):
        conflict = dict(hf_text)
        conflict[rope_key] = conflicting_val
        with pytest.raises(ConfigValidationError, match=f"Conflicting values for backbone.{rope_key}"):
            Qwen4BackboneSpec.from_dict(conflict)


def test_from_json_file_rejects_duplicate_keys_and_nonstandard_constants(tmp_path: Path) -> None:
    dup_path = tmp_path / "dup.json"
    dup_path.write_text('{"model_type": "strataq_qwen4_moe", "model_type": "strataq_qwen4_moe"}', encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Duplicate JSON key"):
        StrataQConfig.from_json_file(dup_path)

    for bad_const in ("NaN", "Infinity", "-Infinity"):
        p = tmp_path / f"const_{bad_const}.json"
        p.write_text(
            f'{{"backbone": {{"rope_theta": {bad_const}}}}}',
            encoding="utf-8",
        )
        with pytest.raises(ConfigValidationError, match="non-standard JSON constant"):
            StrataQConfig.from_json_file(p)


@pytest.mark.parametrize(
    ("attr", "bad_val", "disable_ple"),
    [
        ("ple_seed", True, False),
        ("ple_seed", False, False),
        ("ple_seed", -1, False),
        ("ple_seed", "1234", False),
        ("ple_embed_dim", True, True),
        ("ple_conv_kernel_size", True, True),
        ("ngram_size", False, True),
        ("heads_per_ngram", True, True),
        ("ngram_vocab_size_base", False, True),
        ("make_ngram_vocab_size_divisible_by", True, True),
        ("split_ngram_parts", True, True),
        ("ple_seed", True, True),
        ("bos_token_id", 248_320, False),
        ("pad_token_id", 248_400, False),
        ("hidden_act", "", False),
        ("hidden_act", 123, False),
        ("quantization_method", "", False),
        ("quantization_method", 123, False),
        ("partial_rotary_factor", 0.251, False),
        ("partial_rotary_factor", 0.253, False),
    ],
)
def test_validator_completeness_ple_tokens_act_quant_and_rotary_dim(
    attr: str, bad_val: Any, disable_ple: bool
) -> None:
    cfg = StrataQConfig()
    if disable_ple:
        cfg.backbone.ple_layer_ids = ()
    setattr(cfg.backbone, attr, bad_val)
    with pytest.raises(ConfigValidationError):
        cfg.validate(strict=False)


def test_rotary_dim_property_rejects_fractional_truncation() -> None:
    spec = Qwen4BackboneSpec(head_dim=256, partial_rotary_factor=0.251)
    with pytest.raises(ConfigValidationError, match="exact integer"):
        _ = spec.rotary_dim


def test_planner_no_self_switch_no_upgrade_and_dynamic_chunk_tokens() -> None:
    # BF16 + ple_device='cuda' on A100_80GB / G4_96GB must NEVER recommend 'bf16' -> 'bf16'
    cfg_bf16 = StrataQConfig()
    cfg_bf16.ple_device = "cuda"
    for sku in ("A100_80GB", "G4_96GB"):
        plan = plan_colab_resources(cfg_bf16, sku, mode="infer")
        assert plan.feasible is False
        assert plan.recommended_backbone_precision == "bf16"
        assert plan.recommended_ple_device == "cpu"
        assert not any("from 'bf16' to 'bf16'" in r for r in plan.recommendations)
        assert any("ple_device='cpu'" in r for r in plan.recommendations)

    # FP8 + ple_precision='bf16' + ple_device='cuda' on A100_80GB must NEVER recommend upgrading to bf16
    cfg_fp8 = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")
    cfg_fp8.ple_precision = "bf16"
    cfg_fp8.ple_device = "cuda"
    plan_fp8 = plan_colab_resources(cfg_fp8, "A100_80GB", mode="infer")
    assert plan_fp8.feasible is False
    assert plan_fp8.recommended_backbone_precision == "fp8"
    assert not any("to 'bf16'" in r for r in plan_fp8.recommendations)
    assert any("ple_device='cpu'" in r for r in plan_fp8.recommendations)

    # Non-2048 chunk_tokens must interpolate actual chunk_tokens rather than hardcoded 2048
    cfg_chunk = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_35b_a3b_fp8_strataq.json")
    cfg_chunk.strataq.chunk_tokens = 1024
    plan_chunk = plan_colab_resources(cfg_chunk, "T4", mode="train", seq_len=2048)
    assert plan_chunk.feasible is False
    assert any("chunked 1024-token steps" in r for r in plan_chunk.recommendations)
    assert not any("chunked 2048-token steps" in r for r in plan_chunk.recommendations)


# ---------------------------------------------------------------------------
# 10. Iteration 3 Surgical Remediation Regression Tests (BUG-9, BUG-10, BUG-11)
# ---------------------------------------------------------------------------


def test_huge_int_overflow_wrapped_in_config_validation_and_rope_equality(
    tmp_path: Path,
) -> None:
    huge_int = 10**400
    assert _rope_param_values_equal("rope_theta", huge_int, huge_int) is False
    assert _rope_param_values_equal("rope_theta", huge_int, 10_000_000.0) is False
    assert _rope_param_values_equal("partial_rotary_factor", 0.25, huge_int) is False

    # Valid RFC 8259 JSON containing 401-digit integer must raise ConfigValidationError (not OverflowError)
    huge_json = tmp_path / "huge_theta.json"
    huge_json.write_text('{"backbone": {"rope_theta": 1' + "0" * 400 + "}}\n", encoding="utf-8")
    loaded = StrataQConfig.from_json_file(huge_json)
    with pytest.raises(ConfigValidationError, match="overflow"):
        loaded.validate(strict=False)

    # All 7 float fields reject 10**400 with ConfigValidationError
    for section, field_name in (
        ("backbone", "rope_theta"),
        ("backbone", "rms_norm_eps"),
        ("backbone", "partial_rotary_factor"),
        ("backbone", "router_aux_loss_coef"),
        ("strataq", "output_gate_softcap_limit"),
        ("strataq", "half_life_min"),
        ("strataq", "half_life_max"),
    ):
        cfg = StrataQConfig()
        setattr(getattr(cfg, section), field_name, huge_int)
        with pytest.raises(ConfigValidationError):
            cfg.validate(strict=False)

    spec_huge = Qwen4BackboneSpec(head_dim=256, partial_rotary_factor=huge_int)
    with pytest.raises(ConfigValidationError):
        _ = spec_huge.rotary_dim


def test_planner_medium_ple_cpu_recommendation_and_top_tier_gpu_oom() -> None:
    # 1) Medium PLE (0 < ple_gb < 10.0) with ple_device='cuda' on VRAM OOM must set
    #    recommended_ple_device='cpu' consistently with the text recommendation.
    cfg_med = StrataQConfig.from_json_file(CONFIGS_DIR / "qwen4_tiny_synthetic_strataq.json")
    cfg_med.backbone.hidden_size = 2048
    cfg_med.backbone.ple_embed_dim = 2048
    cfg_med.backbone.num_hidden_layers = 20
    cfg_med.backbone.layer_types = None
    cfg_med.backbone.num_attention_heads = 16
    cfg_med.backbone.head_dim = 256
    cfg_med.backbone.indexer_head_dim = 128
    cfg_med.backbone.mrope_section = (11, 11, 10)
    cfg_med.backbone.hc_lowrank = 256
    cfg_med.backbone.num_experts = 128
    cfg_med.backbone.num_experts_per_tok = 8
    cfg_med.backbone.moe_intermediate_size = 512
    cfg_med.backbone.shared_expert_intermediate_size = 512
    cfg_med.backbone.ngram_vocab_size_base = 1_000_000
    cfg_med.backbone.split_ngram_parts = 32
    cfg_med.backbone.vocab_size = 32768
    cfg_med.strataq.memory_layer_indices = (3, 7, 11, 15, 19)
    cfg_med.strataq.num_heads = 16
    cfg_med.strataq.head_dim = 256
    cfg_med.strataq.gate_rank = 256
    cfg_med.backbone_precision = "bf16"
    cfg_med.ple_precision = "bf16"
    cfg_med.ple_device = "cuda"

    plan_t4 = plan_colab_resources(cfg_med, "T4", mode="train", seq_len=2048)
    assert plan_t4.feasible is False
    assert 0.0 < plan_t4.ple_vram_gb < 10.0
    assert plan_t4.recommended_ple_device == "cpu"
    assert any("Keep ple_device='cpu'" in r for r in plan_t4.recommendations)

    # 2) Top-tier GPU OOM (even at INT4) must NEVER recommend upgrading to same/smaller SKU
    cfg_oom = StrataQConfig()
    cfg_oom.strataq.window_steps = 32

    plan_t4_oom = plan_colab_resources(cfg_oom, "T4", mode="train", seq_len=2048)
    assert any("upgrade to A100_80GB or G4_96GB" in r for r in plan_t4_oom.recommendations)

    for sku_80 in ("A100_80GB", "H100_80GB"):
        plan_80 = plan_colab_resources(cfg_oom, sku_80, mode="train", seq_len=2048)
        assert plan_80.feasible is False
        assert any(
            "upgrade to G4_96GB or reduce window_steps, num_memory_experts, or seq_len" in r
            for r in plan_80.recommendations
        )
        assert not any("upgrade to A100_80GB" in r for r in plan_80.recommendations)

    plan_g4 = plan_colab_resources(cfg_oom, "G4_96GB", mode="train", seq_len=2048)
    assert plan_g4.feasible is False
    assert any(
        "reduce window_steps, num_memory_experts, or seq_len, "
        "or use multi-GPU / activation offloading" in r
        for r in plan_g4.recommendations
    )
    assert not any("upgrade to" in r for r in plan_g4.recommendations)


def test_config_json_strict_hygiene_utf8_huge_digits_and_to_json_nan(tmp_path: Path) -> None:
    # Non-UTF-8 binary file wrapped into ConfigValidationError
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe{}")
    with pytest.raises(ConfigValidationError, match="Cannot read config file"):
        StrataQConfig.from_json_file(bad_utf8)

    # >4300-digit integer (Python 3.12 ValueError) wrapped into ConfigValidationError
    huge5000 = tmp_path / "huge5000.json"
    huge5000.write_text('{"backbone": {"rope_theta": 1' + "0" * 5000 + "}}\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Invalid JSON"):
        StrataQConfig.from_json_file(huge5000)

    # to_json_file rejects NaN/Inf via allow_nan=False without creating partial output file
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        cfg_bad = StrataQConfig()
        cfg_bad.backbone.rope_theta = bad_val
        out_path = tmp_path / f"bad_{bad_val}.json"
        with pytest.raises(ConfigValidationError, match="strict JSON"):
            cfg_bad.to_json_file(out_path)
        assert not out_path.exists()


# ---------------------------------------------------------------------------
# 11. Iteration 5 Hardening Regression Tests (Minor 2)
# ---------------------------------------------------------------------------


def test_planner_rejects_astronomical_int_seq_len_and_budget_overflow() -> None:
    cfg = StrataQConfig()
    cfg.backbone.max_position_embeddings = 10**400
    for huge_seq in (10**400, 10**308):
        with pytest.raises(ConfigValidationError):
            plan_colab_resources(cfg, "A100_80GB", mode="train", seq_len=huge_seq)
        with pytest.raises(ConfigValidationError):
            plan_colab_resources(cfg, "A100_80GB", mode="infer", seq_len=huge_seq)

    cfg_win = StrataQConfig()
    cfg_win.strataq.window_steps = 10**400
    with pytest.raises(ConfigValidationError):
        plan_colab_resources(cfg_win, "A100_80GB", mode="train", seq_len=2048)


# ---------------------------------------------------------------------------
# 12. Iteration 6 Hardening Regression Tests (Bug 2 — Astronomical-Int Guard)
# ---------------------------------------------------------------------------


def test_validate_and_planner_reject_astronomical_int_backbone_fields() -> None:
    base = StrataQConfig()

    astronomical_configs: list[tuple[str, StrataQConfig]] = [
        (
            "hidden_size=10**400",
            dataclasses.replace(
                base, backbone=dataclasses.replace(base.backbone, hidden_size=10**400)
            ),
        ),
        (
            "ngram_vocab_size_base=10**305",
            dataclasses.replace(
                base,
                backbone=dataclasses.replace(base.backbone, ngram_vocab_size_base=10**305),
            ),
        ),
        (
            "ngram_vocab_size_base=10**400",
            dataclasses.replace(
                base,
                backbone=dataclasses.replace(base.backbone, ngram_vocab_size_base=10**400),
            ),
        ),
        (
            "ple_embed_dim=10**400",
            dataclasses.replace(
                base, backbone=dataclasses.replace(base.backbone, ple_embed_dim=10**400)
            ),
        ),
        (
            "head_dim=10**400",
            dataclasses.replace(
                base,
                backbone=dataclasses.replace(base.backbone, head_dim=10**400),
                strataq=dataclasses.replace(base.strataq, head_dim=10**400),
            ),
        ),
        (
            "vocab_size=10**400",
            dataclasses.replace(
                base, backbone=dataclasses.replace(base.backbone, vocab_size=10**400)
            ),
        ),
        (
            "moe_intermediate_size=10**400",
            dataclasses.replace(
                base,
                backbone=dataclasses.replace(base.backbone, moe_intermediate_size=10**400),
            ),
        ),
        (
            "num_experts=10**400",
            dataclasses.replace(
                base, backbone=dataclasses.replace(base.backbone, num_experts=10**400)
            ),
        ),
        (
            "num_hidden_layers=10**400",
            dataclasses.replace(
                base,
                backbone=dataclasses.replace(base.backbone, num_hidden_layers=10**400),
            ),
        ),
        (
            "gate_rank=10**400",
            dataclasses.replace(
                base, strataq=dataclasses.replace(base.strataq, gate_rank=10**400)
            ),
        ),
    ]

    for label, cfg_bad in astronomical_configs:
        with pytest.raises(ConfigValidationError, match=r".+"):
            cfg_bad.validate(strict=False)
        with pytest.raises(ConfigValidationError, match=r".+"):
            plan_colab_resources(cfg_bad, "A100_80GB", mode="train", seq_len=2048)
        with pytest.raises(ConfigValidationError, match=r".+"):
            plan_colab_resources(cfg_bad, "A100_80GB", mode="infer", seq_len=2048)
        assert label  # keeps descriptive failure context in tracebacks

    # Direct rotary_dim & resolved_layer_types property access also raises ConfigValidationError
    bad_rotary_backbone = dataclasses.replace(base.backbone, head_dim=10**400)
    with pytest.raises(ConfigValidationError):
        _ = bad_rotary_backbone.rotary_dim

    bad_layers_backbone = dataclasses.replace(base.backbone, num_hidden_layers=10**400)
    with pytest.raises(ConfigValidationError):
        _ = bad_layers_backbone.resolved_layer_types
