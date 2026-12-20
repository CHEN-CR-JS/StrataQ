"""Pure-Python unit tests for M2 Features F6, F7, F10: Backbone Adapter, PLE Offload, 3-State Cache & Synthetic Proxy."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import strataq.backbone as backbone_pkg
from strataq.backbone.adapter import (
    BackboneAdapterError,
    HookContractError,
    StrataQHookController,
    _ForwardRuntimeContext,
    _resolve_decoder_layers,
    build_hook_plan,
    build_pretrained_load_plan,
    filter_text_only_state_dict_keys,
    is_ignored_text_only_key,
    normalize_text_only_hf_config_dict,
    parse_version_tuple,
    strip_non_text_keys,
    validate_attn_implementation,
    validate_pre_oproj_input_shape,
    validate_self_attn_input_shape,
)
from strataq.backbone.cache_policy import (
    CONV_STATE_GDN_IDX,
    CONV_STATE_PLE_CONV_IDX,
    CONV_STATE_PLE_NGRAM_IDX,
    RECURRENT_STATE_GDN_IDX,
    CachePolicyError,
    HybridCachePolicyController,
    PurePythonHybridCache,
    build_hybrid_cache_layout,
    inspect_hybrid_cache,
    reset_cache_for_chunk,
    reset_hybrid_cache,
)
from strataq.backbone.ple_offload import (
    PLE_NGRAM_PARAM_SUFFIX,
    PLEOffloadError,
    build_ple_device_map,
    compute_ple_layer_multipliers,
    compute_ple_shard_row_ranges,
    compute_ple_table_specs,
    find_consecutive_primes,
    get_no_placement_params,
    get_ple_zero_based_layer_indices,
    load_ple_index_map,
    plan_sharded_ple_load,
    prepare_ple_forward_kwargs,
    stream_read_ple_shards_raw,
)
from strataq.backbone.synthetic import (
    build_synthetic_qwen4_config,
    build_synthetic_qwen4_model,
    compute_default_mrope_section,
    to_hf_qwen4_text_config_dict,
)
from strataq.config import ConfigValidationError, StrataQConfig
from strataq.snapshot import SafeTensorRecord, write_safetensors_file

REPO_ROOT = Path(__file__).resolve().parents[2]


def _canonical_35b_bf16() -> StrataQConfig:
    return StrataQConfig.from_json_file(REPO_ROOT / "configs" / "qwen4_35b_a3b_strataq.json")


def _canonical_35b_fp8() -> StrataQConfig:
    return StrataQConfig.from_json_file(REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_strataq.json")


def _tiny_cfg() -> StrataQConfig:
    return StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )


# ---------------------------------------------------------------------------
# 1. PEP 562 Zero-Eager-ML-Import Hygiene
# ---------------------------------------------------------------------------


def test_backbone_pep562_lazy_exports_and_clean_subprocess_import() -> None:
    code = (
        "import sys, strataq, strataq.backbone, "
        "strataq.backbone.adapter, strataq.backbone.ple_offload, "
        "strataq.backbone.cache_policy, strataq.backbone.synthetic, "
        "strataq.tokenizer, strataq.session, strataq.sglang_adapter; "
        "bad = {'torch','transformers','sglang','numpy','safetensors','accelerate',"
        "'bitsandbytes','tiktoken'} & set(sys.modules); "
        "assert not bad, bad; print('HYGIENE_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "HYGIENE_OK" in proc.stdout

    assert "StrataQQwen4MoeForCausalLM" in dir(backbone_pkg)
    assert "MemTQwen4MoeForCausalLM" in dir(backbone_pkg)
    assert "HybridCachePolicyController" in dir(backbone_pkg)
    assert "build_ple_device_map" in dir(backbone_pkg)
    assert "build_synthetic_qwen4_config" in dir(backbone_pkg)
    assert backbone_pkg.build_hook_plan is build_hook_plan
    missing_attr = "nonexistent_symbol_xyz"
    with pytest.raises(AttributeError):
        _ = getattr(backbone_pkg, missing_attr)


# ---------------------------------------------------------------------------
# 2. Backbone Adapter Validation, Text-Only Stripping & Load Planning (F6)
# ---------------------------------------------------------------------------


def test_validate_attn_implementation_blocks_flash_and_flex() -> None:
    assert validate_attn_implementation("sdpa") == "sdpa"
    assert validate_attn_implementation("eager") == "eager"
    for bad in ("flash_attention_2", "flash_attention_3", "flex_attention", "", "xformers", None):
        with pytest.raises(ConfigValidationError):
            validate_attn_implementation(bad)  # type: ignore[arg-type]


def test_parse_version_tuple() -> None:
    assert parse_version_tuple("5.27.1") == (5, 27, 1)
    assert parse_version_tuple("5.28.0.dev0") == (5, 28, 0)
    assert parse_version_tuple("5.27.1rc1") == (5, 27, 1)
    with pytest.raises(BackboneAdapterError):
        parse_version_tuple("not-a-version")


def test_text_only_key_stripping_and_hf_config_normalization() -> None:
    keys = [
        "model.visual.patch_embed.weight",
        "visual.merger.proj.weight",
        "mtp.layers.0.weight",
        "model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.strataq.in_proj.weight",
    ]
    assert is_ignored_text_only_key("model.visual.blocks.0.weight") is True
    assert is_ignored_text_only_key("visual.weight") is True
    assert is_ignored_text_only_key("mtp.head.weight") is True
    assert is_ignored_text_only_key("model.layers.3.self_attn.o_proj.weight") is False

    kept, stripped = filter_text_only_state_dict_keys(keys)
    assert stripped == keys[:3]
    assert kept == keys[3:]

    sd = {k: idx for idx, k in enumerate(keys)}
    kept_dict, stripped2 = strip_non_text_keys(sd)
    assert set(kept_dict.keys()) == set(keys[3:])
    assert stripped2 == keys[:3]
    assert len(sd) == 5  # non-mutating

    raw_multimodal = {
        "model_type": "qwen4_moe",
        "vision_config": {"depth": 24},
        "attn_implementation": "sdpa",
        "text_config": {
            "hidden_size": 256,
            "layer_types": ["linear_attention", "full_attention"],
            "eos_token_id": (248_046, 248_044),
            "ple_layer_ids": (2,),
            "mtp_num_hidden_layers": 2,
            "rope_parameters": {"mrope_section": (3, 3, 2)},
        },
    }
    norm = normalize_text_only_hf_config_dict(raw_multimodal)
    assert norm["model_type"] == "qwen4_moe_text"
    assert "vision_config" not in norm
    assert norm["mtp_num_hidden_layers"] == 0
    assert norm["num_mtp_layers"] == 0
    assert norm["layer_types"] == ["linear_attention", "indexed_attention"]
    assert isinstance(norm["eos_token_id"], list) and norm["eos_token_id"] == [248_046, 248_044]
    assert isinstance(norm["ple_layer_ids"], list) and norm["ple_layer_ids"] == [2]
    assert norm["rope_parameters"]["rope_type"] == "default"
    assert isinstance(norm["rope_parameters"]["mrope_section"], list)


def test_build_hook_plan_and_pretrained_load_plan() -> None:
    cfg35 = _canonical_35b_bf16()
    plan35 = build_hook_plan(cfg35)
    assert plan35.memory_layer_indices == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    assert len(plan35.specs) == 10
    assert plan35.hidden_size == 2048
    assert plan35.hc_stream_dim == 8192
    assert plan35.readout_width == 4096
    assert plan35.expected_adapter_params == 450_931_360
    assert plan35.expected_state_bytes_fp32 == 41_943_040
    assert plan35.spec_for_layer(3).self_attn_path == "model.layers.3.self_attn"

    # Load plan across bf16, fp8, int4
    lp_bf16 = build_pretrained_load_plan("Qwen/Qwen4-35B-A3B", cfg35)
    assert lp_bf16.use_bitsandbytes_nf4 is False
    assert lp_bf16.ple_no_placement_params == (PLE_NGRAM_PARAM_SUFFIX,)
    assert lp_bf16.attn_implementation == "sdpa"

    lp_fp8 = build_pretrained_load_plan("Qwen/Qwen4-35B-A3B-FP8", _canonical_35b_fp8())
    assert lp_fp8.backbone_precision == "fp8"
    assert lp_fp8.use_bitsandbytes_nf4 is False

    cfg_int4 = StrataQConfig.from_dict({**cfg35.to_dict(), "backbone_precision": "int4"})
    lp_int4 = build_pretrained_load_plan("Qwen/Qwen4-35B-A3B", cfg_int4)
    assert lp_int4.use_bitsandbytes_nf4 is True
    assert lp_int4.bnb_config_kwargs is not None
    assert lp_int4.bnb_config_kwargs["bnb_4bit_quant_type"] == "nf4"
    assert "ple" in lp_int4.bnb_config_kwargs["llm_int8_skip_modules"]

    with pytest.raises(ConfigValidationError):
        build_pretrained_load_plan(
            "Qwen/Qwen4-35B-A3B", cfg35, attn_implementation="flash_attention_2"
        )


# ---------------------------------------------------------------------------
# 3. Live Pure-Python `StrataQHookController` Contract & 8192-d 4-Stream Guard
# ---------------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], value: float) -> None:
        self.shape = shape
        self.value = value

    def __add__(self, other: _FakeTensor) -> _FakeTensor:
        assert self.shape == other.shape
        return _FakeTensor(self.shape, self.value + other.value)


class _FakeHookHandle:
    def __init__(self, hooks: list[Any], fn: Any) -> None:
        self._hooks = hooks
        self._fn = fn
        self.removed = False

    def remove(self) -> None:
        if not self.removed:
            self.removed = True
            if self._fn in self._hooks:
                self._hooks.remove(self._fn)


class _FakeModule:
    def __init__(self, *, in_features: int | None = None, out_features: int | None = None) -> None:
        self.pre_hooks: list[Callable[..., Any]] = []
        if in_features is not None:
            self.in_features = in_features
        if out_features is not None:
            self.out_features = out_features

    def register_forward_pre_hook(
        self, fn: Callable[..., Any], *, with_kwargs: bool = False
    ) -> _FakeHookHandle:
        assert with_kwargs is True
        self.pre_hooks.append(fn)
        return _FakeHookHandle(self.pre_hooks, fn)

    def run_pre_hooks(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        cur_args, cur_kwargs = args, kwargs
        for fn in list(self.pre_hooks):
            res = fn(self, cur_args, cur_kwargs)
            if res is not None:
                assert isinstance(res, tuple) and len(res) == 2
                cur_args, cur_kwargs = res
        return cur_args, cur_kwargs


class _FakeDecoderLayer:
    def __init__(self, layer_type: str, hidden_size: int, pre_oproj_dim: int) -> None:
        self.layer_type = layer_type
        if layer_type == "indexed_attention":
            self.self_attn = _FakeModule()
            self.self_attn.o_proj = _FakeModule(  # type: ignore[attr-defined]
                in_features=pre_oproj_dim, out_features=hidden_size
            )


class _FakeMemoryBlock:
    def __init__(self, readout_width: int, delta: float = 10.0) -> None:
        self.readout_width = readout_width
        self.delta = delta
        self.calls = 0

    def forward_read(self, hidden_states: _FakeTensor, state: float) -> _FakeTensor:
        self.calls += 1
        return _FakeTensor((*hidden_states.shape[:-1], self.readout_width), self.delta + state)


def test_hook_controller_rejects_8192_d_4_stream_residual() -> None:
    with pytest.raises(HookContractError, match="4-stream Hyper-Connection residual"):
        validate_self_attn_input_shape(
            (1, 8, 8192), layer_idx=3, expected_hidden_size=2048, hc_stream_dim=8192
        )
    assert validate_self_attn_input_shape(
        (1, 8, 2048), layer_idx=3, expected_hidden_size=2048, hc_stream_dim=8192
    ) == (1, 8, 2048)

    with pytest.raises(HookContractError, match="pre-o_proj width"):
        validate_pre_oproj_input_shape(
            (1, 8, 2048), layer_idx=3, expected_width=4096, expected_batch_seq=(1, 8)
        )
    with pytest.raises(HookContractError, match="stale scratch buffer"):
        validate_pre_oproj_input_shape(
            (1, 7, 4096), layer_idx=3, expected_width=4096, expected_batch_seq=(1, 8)
        )


def test_hook_controller_live_positional_kwargs_ablation_and_exception_cleanup() -> None:
    cfg = _tiny_cfg()
    plan = build_hook_plan(cfg)
    block = _FakeMemoryBlock(readout_width=plan.readout_width, delta=5.0)
    ctrl = StrataQHookController(plan, {3: block})

    layers = [
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("indexed_attention", 256, 256),
    ]
    assert ctrl.attach_to_layers(layers) == 2

    # Double attach blocked
    with pytest.raises(BackboneAdapterError):
        ctrl.attach_to_layers(layers)

    qsa_layer = layers[3]
    h_256 = _FakeTensor((1, 4, 256), 1.0)
    h_1024_bad = _FakeTensor((1, 4, 1024), 1.0)
    attn_256 = _FakeTensor((1, 4, 256), 2.0)

    # 1. Positional read active -> attn_output + mem_out (2.0 + (5.0 + 3.0) = 10.0)
    ctx = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 3.0})
    with ctrl.push_context(ctx):
        qsa_layer.self_attn.run_pre_hooks((h_256,), {})
        new_args, new_kwargs = qsa_layer.self_attn.o_proj.run_pre_hooks((attn_256,), {})  # type: ignore[attr-defined]
        assert new_args[0].value == 10.0
        assert new_kwargs == {}

    # 2. Keyword arguments preserved cleanly
    ctx_kw = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 1.0})
    with ctrl.push_context(ctx_kw):
        qsa_layer.self_attn.run_pre_hooks((), {"hidden_states": h_256})
        new_args, new_kwargs = qsa_layer.self_attn.o_proj.run_pre_hooks(  # type: ignore[attr-defined]
            (), {"input": attn_256}
        )
        assert new_args == ()
        assert new_kwargs["input"].value == 8.0

    # 3. memory_read=False -> exact pass-through (no block call)
    prev_calls = block.calls
    ctx_off = _ForwardRuntimeContext(mode="read", memory_read_enabled=False, read_states={3: 3.0})
    with ctrl.push_context(ctx_off):
        qsa_layer.self_attn.run_pre_hooks((h_256,), {})
        new_args, _ = qsa_layer.self_attn.o_proj.run_pre_hooks((attn_256,), {})  # type: ignore[attr-defined]
        assert new_args[0].value == 2.0
    assert block.calls == prev_calls

    # 4. 4-stream widened residual (1024-d on tiny) rejected + context cleaned up!
    ctx_bad = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 1.0})
    with pytest.raises(HookContractError, match="4-stream"):
        with ctrl.push_context(ctx_bad):
            qsa_layer.self_attn.run_pre_hooks((h_1024_bad,), {})
    assert ctrl.active_depth == 0
    assert ctx_bad.captured_hidden == {}

    # 5. Exception mid-self_attn clears scratch buffer so next forward succeeds cleanly.
    ctx_crash = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 1.0})
    with pytest.raises(RuntimeError, match="boom"):
        with ctrl.push_context(ctx_crash):
            qsa_layer.self_attn.run_pre_hooks((h_256,), {})
            raise RuntimeError("boom")
    assert ctrl.active_depth == 0
    assert ctx_crash.captured_hidden == {}

    # 6. o_proj firing without preceding self_attn capture raises HookContractError.
    ctx_order = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 1.0})
    with pytest.raises(HookContractError, match="without a preceding self_attn"):
        with ctrl.push_context(ctx_order):
            qsa_layer.self_attn.o_proj.run_pre_hooks((attn_256,), {})  # type: ignore[attr-defined]

    # 7. Strict bool on set_memory_read + idempotent remove_hooks
    with pytest.raises(BackboneAdapterError):
        ctrl.set_memory_read("false")  # type: ignore[arg-type]
    assert ctrl.remove_hooks() == 2
    assert ctrl.remove_hooks() == 0


def test_hook_controller_refuses_linear_attention_layer() -> None:
    cfg = _tiny_cfg()
    plan = build_hook_plan(cfg)
    ctrl = StrataQHookController(plan, {3: _FakeMemoryBlock(256)})
    bad_layers = [_FakeDecoderLayer("linear_attention", 256, 256) for _ in range(4)]
    with pytest.raises(HookContractError, match="linear_attention"):
        ctrl.attach_to_layers(bad_layers)
    assert ctrl.hooks_installed is False


# ---------------------------------------------------------------------------
# 4. Layer-2 PLE Offload, Prime Padding & Real Multi-Shard Streaming (F7)
# ---------------------------------------------------------------------------


def test_ple_exact_primes_and_divisor_parameterization() -> None:
    primes_16 = find_consecutive_primes(10_000_000, 16)
    assert len(primes_16) == 16
    assert primes_16[0] == 10_000_019
    assert primes_16[-1] == 10_000_339
    assert sum(primes_16) == 160_003_086

    cfg35 = _canonical_35b_bf16()
    specs_128 = compute_ple_table_specs(cfg35)
    assert len(specs_128) == 1
    s128 = specs_128[0]
    assert s128.layer_idx == 1
    assert s128.raw_vocab_size == 160_003_086
    assert s128.padded_vocab_size == 160_003_200
    assert s128.total_params == 20_480_409_600
    assert s128.bf16_bytes == 40_960_819_200
    assert s128.fp8_bytes == 20_480_409_600
    assert len(s128.shard_row_ranges) == 128

    specs_512 = compute_ple_table_specs(cfg35, padding_divisor_override=512)
    s512 = specs_512[0]
    assert s512.padded_vocab_size == 160_003_584
    assert s512.total_params == 20_480_458_752

    tiny_specs = compute_ple_table_specs(_tiny_cfg())
    st = tiny_specs[0]
    assert st.raw_vocab_size == 17_216
    assert st.padded_vocab_size == 17_280
    assert st.head_dim_per_ngram == 16
    assert st.total_params == 276_480
    assert st.shard_row_ranges == (
        (0, 4320),
        (4320, 8640),
        (8640, 12960),
        (12960, 17280),
    )

    mults = compute_ple_layer_multipliers(248_320, 3, ple_layer_index=0, seed=1234)
    assert len(mults) == 3 and all((m & 1) == 1 and m > 0 for m in mults)
    assert compute_ple_shard_row_ranges(10, 3) == ((0, 4), (4, 8), (8, 10))


def test_ple_no_placement_and_device_map_no_parent_child_conflict() -> None:
    cfg35 = _canonical_35b_bf16()
    assert get_no_placement_params(cfg35) == (PLE_NGRAM_PARAM_SUFFIX,)
    assert get_ple_zero_based_layer_indices(cfg35) == (1,)

    dmap = build_ple_device_map(cfg35, primary_device="cuda:0")
    assert dmap[f"model.layers.1.{PLE_NGRAM_PARAM_SUFFIX}"] == "cpu"
    assert "model.layers.1" not in dmap  # zero parent/child Accelerate conflict!
    assert dmap["model.layers.1.linear_attn"] == "cuda:0"
    assert dmap["model.layers.1.ple.key_proj"] == "cuda:0"
    assert dmap["model.layers.0"] == "cuda:0"
    assert dmap["model.layers.39"] == "cuda:0"
    assert dmap["lm_head"] == "cuda:0"

    # Blocks accidental GPU PLE placement unless allow_gpu_ple=True
    with pytest.raises(PLEOffloadError, match="allow_gpu_ple=True"):
        build_ple_device_map(cfg35, primary_device="cuda:0", ple_device="cuda:0")
    dmap_gpu = build_ple_device_map(
        cfg35, primary_device="cuda:0", ple_device="cuda:0", allow_gpu_ple=True
    )
    assert dmap_gpu[f"model.layers.1.{PLE_NGRAM_PARAM_SUFFIX}"] == "cuda:0"


def test_ple_82gb_concat_spike_planner_vs_streaming() -> None:
    cfg_bf16 = _canonical_35b_bf16()
    plan_a100_40 = plan_sharded_ple_load(cfg_bf16, host_ram_gb=83.5)
    assert plan_a100_40.naive_concat_peak_host_ram_gb > 83.5
    assert plan_a100_40.naive_fits_host_ram is False
    assert plan_a100_40.streaming_peak_host_ram_gb < 50.0
    assert plan_a100_40.streaming_fits_host_ram is True
    assert plan_a100_40.ram_saved_gb > 39.0
    assert len(plan_a100_40.warnings) == 1

    plan_fp8 = plan_sharded_ple_load(_canonical_35b_fp8(), host_ram_gb=53.0)
    assert plan_fp8.streaming_fits_host_ram is True
    assert plan_fp8.streaming_peak_host_ram_gb < 26.0


def test_ple_real_multi_shard_safetensors_streaming_roundtrip(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    spec = compute_ple_table_specs(cfg)[0]
    weight_map: dict[str, str] = {}
    expected_concat = bytearray()

    for shard_idx, (r_start, r_end) in enumerate(spec.shard_row_ranges):
        n_rows = r_end - r_start
        n_bytes = n_rows * spec.head_dim_per_ngram * 2  # BF16 = 2 bytes/elem
        # Deterministic unique byte pattern per shard
        payload = bytes(((shard_idx * 37 + i) & 0xFF) for i in range(n_bytes))
        expected_concat.extend(payload)
        key = (
            f"model.layers.{spec.layer_idx}.ple.ple_embedding."
            f"ngram_embedding.shard_{shard_idx}.weight"
        )
        fname = f"model-0000{shard_idx + 1}-of-00004.safetensors"
        write_safetensors_file(
            tmp_path / fname,
            {key: SafeTensorRecord(dtype="BF16", shape=(n_rows, spec.head_dim_per_ngram), data=payload)},
        )
        weight_map[key] = fname

    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

    loaded_map = load_ple_index_map(index_path)
    plan = plan_sharded_ple_load(cfg, shard_index_map=loaded_map, checkpoint_dir=tmp_path)

    # Verify-only mode checks headers without allocating full destination buffer.
    shape_v, dtype_v, buf_v = stream_read_ple_shards_raw(plan, spec.layer_idx, verify_only=True)
    assert shape_v == spec.table_shape
    assert dtype_v == "BF16"
    assert buf_v is None

    # Full O(1)-extra-RAM readinto streaming matches exact concatenated bytes!
    shape_s, dtype_s, buf_s = stream_read_ple_shards_raw(plan, spec.layer_idx, verify_only=False)
    assert shape_s == spec.table_shape
    assert dtype_s == "BF16"
    assert buf_s is not None
    assert bytes(buf_s) == bytes(expected_concat)

    # Error detection: missing shard index
    incomplete_map = {k: v for k, v in loaded_map.items() if "shard_3" not in k}
    with pytest.raises(PLEOffloadError, match="missing PLE shard"):
        plan_sharded_ple_load(cfg, shard_index_map=incomplete_map, checkpoint_dir=tmp_path)

    # Error detection: dtype mismatch in shard 2
    bad_key = (
        f"model.layers.{spec.layer_idx}.ple.ple_embedding.ngram_embedding.shard_2.weight"
    )
    n_rows_2 = spec.shard_row_ranges[2][1] - spec.shard_row_ranges[2][0]
    write_safetensors_file(
        tmp_path / loaded_map[bad_key],
        {
            bad_key: SafeTensorRecord(
                dtype="F8_E4M3",
                shape=(n_rows_2, spec.head_dim_per_ngram),
                data=bytes(n_rows_2 * spec.head_dim_per_ngram),
            )
        },
    )
    with pytest.raises(PLEOffloadError, match="dtype"):
        stream_read_ple_shards_raw(plan, spec.layer_idx, verify_only=True)


def test_prepare_ple_forward_kwargs_guards_inputs_embeds_and_eos_masking() -> None:
    cfg = _tiny_cfg()

    # Passing inputs_embeds without ple_input_ids MUST raise PLEOffloadError!
    embeds = [[[0.1] * 256, [0.2] * 256]]
    with pytest.raises(PLEOffloadError, match="reverse_embedding"):
        prepare_ple_forward_kwargs(cfg, inputs_embeds=embeds)

    # Passing inputs_embeds WITH ple_input_ids succeeds.
    ple_ids = [[10, 20]]
    kw = prepare_ple_forward_kwargs(cfg, inputs_embeds=embeds, ple_input_ids=ple_ids)
    assert kw["ple_input_ids"] == [[10, 20]]

    # Masking padded positions with eos_token_id[0] without mutating caller list!
    orig_ids = [[10, 20, 30]]
    mask = [[1, 1, 0]]
    kw_masked = prepare_ple_forward_kwargs(cfg, input_ids=orig_ids, attention_mask=mask)
    assert kw_masked["ple_input_ids"] == [[10, 20, cfg.backbone.eos_token_id[0]]]
    assert orig_ids == [[10, 20, 30]]  # caller list NOT mutated!

    # KV-cached incremental decode: attention_mask length (5) > seq_len (1)
    kw_decode = prepare_ple_forward_kwargs(
        cfg, input_ids=[[42]], attention_mask=[[1, 1, 1, 1, 0]]
    )
    assert kw_decode["ple_input_ids"] == [[cfg.backbone.eos_token_id[0]]]

    # When PLE disabled (ple_layer_ids=()), inputs_embeds without ple_input_ids is allowed.
    no_ple_cfg = build_synthetic_qwen4_config(ple_layer_ids=())
    kw_no_ple = prepare_ple_forward_kwargs(no_ple_cfg, inputs_embeds=embeds)
    assert "ple_input_ids" not in kw_no_ple


# ---------------------------------------------------------------------------
# 5. 3-State Hybrid Cache Isolation & HF History Leak Fix (F7)
# ---------------------------------------------------------------------------


def test_hybrid_cache_layout_and_3state_reset_clears_all_slots_and_qsa_tails() -> None:
    cfg35 = _canonical_35b_bf16()
    layout = build_hybrid_cache_layout(cfg35, batch_size=1)
    assert layout.num_layers == 40
    assert len(layout.linear_layer_indices) == 30
    assert len(layout.qsa_layer_indices) == 10
    assert layout.ple_layer_indices == (1,)
    assert layout.linear_specs[1].has_ple is True
    assert layout.linear_specs[1].gdn_conv_shape == (1, 8192, 4)
    assert layout.linear_specs[1].ple_conv_shape == (1, 8192, 9)
    assert layout.linear_specs[1].ple_ngram_history_shape == (1, 2)
    assert layout.linear_specs[1].gdn_recurrent_shape == (1, 32, 128, 128)

    tiny = _tiny_cfg()
    cache = PurePythonHybridCache(tiny, record_past=True)
    # Populate ALL 3 conv slots + GDN recurrent + recurrent history on layer 1 (PLE)
    cache.update_conv_state([1.0, 2.0], layer_idx=1, state_idx=CONV_STATE_GDN_IDX, tokens_added=4)
    cache.update_conv_state([3.0, 4.0], layer_idx=1, state_idx=CONV_STATE_PLE_CONV_IDX)
    cache.update_conv_state([10, 20], layer_idx=1, state_idx=CONV_STATE_PLE_NGRAM_IDX)
    cache.update_recurrent_state([[0.5]], layer_idx=1, state_idx=RECURRENT_STATE_GDN_IDX)
    cache.update_recurrent_state([[0.9]], layer_idx=1, state_idx=RECURRENT_STATE_GDN_IDX)
    # Populate QSA layer 3 KV + compressed indexer + compression tail
    cache.update([[1.0]], [[2.0]], layer_idx=3, seq_len_delta=4)
    cache.update_compressed_states(
        [[0.25]], layer_idx=3, name="indexer", tail=[[0.75]]
    )

    dirty = inspect_hybrid_cache(cache, tiny)
    assert dirty.is_clean is False
    assert (1, 0) in dirty.active_linear_conv_slots
    assert (1, 1) in dirty.active_linear_conv_slots
    assert (1, 2) in dirty.active_linear_conv_slots
    assert (1, 0) in dirty.active_linear_recurrent_slots
    assert 3 in dirty.active_qsa_kv_layers
    assert 3 in dirty.active_qsa_compressed_layers
    assert 3 in dirty.active_qsa_tail_layers
    assert dirty.max_seq_length == 4

    # Reset with drop_buffers=False zeroes buffers AND clears history + QSA tails.
    clean = reset_hybrid_cache(cache, tiny, drop_buffers=False, verify_clean=True)
    assert clean.is_clean is True
    assert clean.max_seq_length == 0
    assert cache.get_conv_state(1, CONV_STATE_GDN_IDX) is None
    assert cache.get_conv_state(1, CONV_STATE_PLE_CONV_IDX) is None
    assert cache.get_conv_state(1, CONV_STATE_PLE_NGRAM_IDX) is None
    assert cache.get_compression_tail(3, "indexer") is None

    # Also verify drop_buffers=True drops slots completely.
    cache.update_conv_state([9.0], layer_idx=0, state_idx=0)
    clean_drop = reset_hybrid_cache(cache, tiny, drop_buffers=True, verify_clean=True)
    assert clean_drop.is_clean is True


def test_reset_hybrid_cache_fixes_hf_linear_history_leak_on_mock_dynamic_cache() -> None:
    tiny = _tiny_cfg()

    class _MockHFLinearLayer:
        def __init__(self) -> None:
            self.number_of_states = 3
            self.conv_states = {0: [1.0], 1: [2.0], 2: [3]}
            self.recurrent_states = {0: [4.0], 1: None, 2: None}
            self.has_previous_state = {0: True, 1: True, 2: True}
            self.cumulative_length_linear = 5
            self.recurrent_states_history = {0: [[0.5]], 1: [], 2: []}

        def reset(self) -> None:
            # Intentionally reproduces HF's bug: omits clearing recurrent_states_history!
            self.has_previous_state = {0: False, 1: False, 2: False}
            self.cumulative_length_linear = 0

    class _MockHFQSALayer:
        def __init__(self) -> None:
            self.keys = [1.0]
            self.values = [2.0]
            self.is_initialized = True
            self.cumulative_length = 5
            self.compressed_states = {"indexer": [0.1]}
            self.compression_tails = {"indexer": [0.2]}
            self.compression_history = {"indexer": [[0.3]]}

        def reset(self) -> None:
            self.keys = None
            self.values = None
            self.is_initialized = False
            self.cumulative_length = 0

    class _MockHFCache:
        def __init__(self) -> None:
            self.layers = [
                _MockHFLinearLayer(),
                _MockHFLinearLayer(),
                _MockHFLinearLayer(),
                _MockHFQSALayer(),
            ]

    mock_cache = _MockHFCache()
    inspection = reset_hybrid_cache(mock_cache, tiny, verify_clean=True)
    assert inspection.is_clean is True
    assert mock_cache.layers[1].recurrent_states_history[0] == []
    assert mock_cache.layers[3].compression_tails == {}
    assert mock_cache.layers[3].compressed_states == {}


def test_hybrid_cache_policy_controller_transitions_and_chunk_limit() -> None:
    tiny = _tiny_cfg()
    ctrl = HybridCachePolicyController(tiny)

    cache = ctrl.begin_commit_chunk(chunk_tokens=128)
    assert ctrl.epoch == 1
    assert ctrl.chunk_index == 1
    assert ctrl.reset_count == 1
    assert ctrl.active_phase == "commit"
    ctrl.assert_isolated(cache)

    # Dirty cache detected by assert_isolated, then cleaned by begin_query_turn!
    cache.update_conv_state([5.0], layer_idx=1, state_idx=CONV_STATE_PLE_CONV_IDX)
    with pytest.raises(CachePolicyError, match="isolation violated"):
        ctrl.assert_isolated(cache)

    cache = ctrl.begin_query_turn(cache)
    assert ctrl.query_count == 1
    assert ctrl.reset_count == 2
    assert ctrl.active_phase == "query"
    ctrl.assert_isolated(cache)

    # Convenience seam reset_cache() increments reset_count cleanly
    ctrl.reset_cache(cache)
    assert ctrl.reset_count == 3
    ctrl.reset_cache(None)
    assert ctrl.reset_count == 4

    # Exceeding chunk_tokens raises CachePolicyError
    with pytest.raises(CachePolicyError, match="exceeds"):
        ctrl.begin_commit_chunk(cache, chunk_tokens=tiny.strataq.chunk_tokens + 1)


# ---------------------------------------------------------------------------
# 6. Synthetic ~5M Qwen4 Proxy Factory (F10)
# ---------------------------------------------------------------------------


def test_synthetic_config_matches_json_verbatim_and_hf_dict_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = build_synthetic_qwen4_config()
    on_disk = _tiny_cfg()
    assert built.to_dict() == on_disk.to_dict()
    assert built.validate(strict=True) == []
    assert built.memory_param_count() == 393_540
    assert built.state_bytes_fp32() == 65_536

    assert compute_default_mrope_section(16) == (3, 3, 2)
    assert compute_default_mrope_section(64) == (11, 11, 10)
    with pytest.raises(ConfigValidationError):
        compute_default_mrope_section(4)

    hf_dict = to_hf_qwen4_text_config_dict(built)
    assert isinstance(hf_dict["eos_token_id"], list) and hf_dict["eos_token_id"] == [1, 2]
    assert isinstance(hf_dict["ple_layer_ids"], list) and hf_dict["ple_layer_ids"] == [2]
    assert isinstance(hf_dict["layer_types"], list)
    assert isinstance(hf_dict["rope_parameters"]["mrope_section"], list)
    assert hf_dict["rope_parameters"]["rope_type"] == "default"
    assert hf_dict["attn_implementation"] == "sdpa"
    assert hf_dict["output_gate_type"] == "sigmoid"

    # Model builder raises clear ImportError when torch/transformers absent (deterministic even on Colab)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        build_synthetic_qwen4_model(built)


def test_ple_path_traversal_empty_ple_and_multi_ple_specs(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    bad_map = {
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "../escape.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "s1.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight": "s2.safetensors",
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight": "s3.safetensors",
    }
    with pytest.raises(PLEOffloadError, match="escapes checkpoint_dir"):
        plan_sharded_ple_load(cfg, shard_index_map=bad_map, checkpoint_dir=tmp_path)

    no_ple = build_synthetic_qwen4_config(ple_layer_ids=())
    assert get_no_placement_params(no_ple) == ()
    assert compute_ple_table_specs(no_ple) == ()
    empty_plan = plan_sharded_ple_load(no_ple)
    assert empty_plan.total_table_bytes == 0
    assert empty_plan.shards == ()

    multi_ple = build_synthetic_qwen4_config(ple_layer_ids=(2, 3))
    specs = compute_ple_table_specs(multi_ple)
    assert len(specs) == 2
    assert specs[0].layer_idx == 1 and specs[1].layer_idx == 2
    assert specs[1].head_vocab_sizes[0] > specs[0].head_vocab_sizes[-1]


def test_pure_python_hybrid_cache_layer_type_guards_and_nested_hook_contexts() -> None:
    tiny = _tiny_cfg()
    cache = PurePythonHybridCache(tiny)
    with pytest.raises(ValueError, match="QSA indexed_attention"):
        cache.update_conv_state([1.0], layer_idx=3)
    with pytest.raises(ValueError, match="linear_attention"):
        cache.get_compression_tail(layer_idx=1)

    plan = build_hook_plan(tiny)
    block = _FakeMemoryBlock(readout_width=plan.readout_width, delta=2.0)
    ctrl = StrataQHookController(plan, {3: block})
    layers = [
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("indexed_attention", 256, 256),
    ]
    ctrl.attach_to_layers(layers)
    h = _FakeTensor((1, 2, 256), 1.0)
    attn = _FakeTensor((1, 2, 256), 3.0)

    outer = _ForwardRuntimeContext(
        mode="commit", memory_read_enabled=False, read_states=None, capture_for_commit=True
    )
    inner = _ForwardRuntimeContext(mode="read", memory_read_enabled=True, read_states={3: 4.0})
    with ctrl.push_context(outer):
        assert ctrl.active_depth == 1
        layers[3].self_attn.run_pre_hooks((h,), {})
        assert 3 in outer.commit_hidden
        with ctrl.push_context(inner):
            assert ctrl.active_depth == 2
            layers[3].self_attn.run_pre_hooks((h,), {})
            new_args, _ = layers[3].self_attn.o_proj.run_pre_hooks((attn,), {})  # type: ignore[attr-defined]
            assert new_args[0].value == 9.0  # 3.0 + (2.0 + 4.0)
        assert ctrl.active_depth == 1
        out_args, _ = layers[3].self_attn.o_proj.run_pre_hooks((attn,), {})  # type: ignore[attr-defined]
        assert out_args[0].value == 3.0  # outer memory_read_enabled=False
    assert ctrl.active_depth == 0


def test_resolve_decoder_layers_and_attach_support_non_sequence_modulelist_and_multimodal() -> None:
    """Verify nn.ModuleList-like containers (not collections.abc.Sequence) on causal & multimodal Qwen4."""
    from collections.abc import Sequence as _Seq

    class _ModuleListLike:
        """Mirrors torch.nn.ModuleList: indexable & sized without subclassing collections.abc.Sequence."""

        def __init__(self, items: list[Any]) -> None:
            self._items = list(items)

        def __len__(self) -> int:
            return len(self._items)

        def __getitem__(self, idx: int) -> Any:
            return self._items[idx]

        def __iter__(self) -> Any:
            return iter(self._items)

    raw_layers = [
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("linear_attention", 256, 256),
        _FakeDecoderLayer("indexed_attention", 256, 256),
    ]
    mod_list = _ModuleListLike(raw_layers)
    assert not isinstance(mod_list, _Seq)

    class _TextModel:
        def __init__(self, layers: Any) -> None:
            self.layers = layers

    class _CausalLM:
        def __init__(self, layers: Any) -> None:
            self.model = _TextModel(layers)

    class _MultimodalModel:
        def __init__(self, layers: Any) -> None:
            self.language_model = _TextModel(layers)

    class _ConditionalGen:
        def __init__(self, layers: Any) -> None:
            self.model = _MultimodalModel(layers)

    for backbone in (
        _CausalLM(mod_list),
        _ConditionalGen(mod_list),
        _MultimodalModel(mod_list),
        _TextModel(mod_list),
    ):
        resolved = _resolve_decoder_layers(backbone, 4)
        assert resolved is mod_list

    tiny = _tiny_cfg()
    plan = build_hook_plan(tiny)
    ctrl = StrataQHookController(plan, {3: _FakeMemoryBlock(plan.readout_width)})
    assert ctrl.attach_to_layers(mod_list) == 2
    assert ctrl.remove_hooks() == 2

    # Also verify reset_cache_for_chunk works with 1 arg and returns the cache directly
    cache = PurePythonHybridCache(tiny, record_past=True)
    cache.update_conv_state([1.0], layer_idx=1, state_idx=CONV_STATE_PLE_CONV_IDX)
    cache.update([[1.0]], [[2.0]], layer_idx=3, seq_len_delta=2)
    returned = reset_cache_for_chunk(cache)
    assert returned is cache
    assert inspect_hybrid_cache(cache, tiny).is_clean is True
