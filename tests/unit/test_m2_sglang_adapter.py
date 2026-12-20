"""Pure-Python unit tests for M2 Feature F11: SGLang >= 1.0.0 Qwen4Exp Adapter Contract."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import strataq.sglang_adapter as sglang_pkg
from strataq.config import StrataQConfig
from strataq.sglang_adapter.qwen4_exp import (
    MIN_SGLANG_VERSION,
    SGLANG_ARCHITECTURE,
    AltStreamSyncGuard,
    ParsedSemVer,
    SGLangConfigError,
    SGLangHookError,
    SGLangQwen4Config,
    SGLangVersionError,
    build_qwen4_exp_hook_plan,
    compute_sglang_snapshot_identity,
    is_strataq_adapter_weight,
    is_skipped_sglang_weight,
    map_sglang_weight_key,
    parse_sglang_version,
    partition_checkpoint_weight_keys,
    register_qwen4_exp_hooks,
    require_sglang,
    slice_memory_readout_for_tp,
    validate_sglang_qwen4_config,
    validate_sglang_version,
    verify_sglang_snapshot_identity,
)
from strataq.snapshot import SNAPSHOT_CODEC, compute_snapshot_identity

REPO_ROOT = Path(__file__).resolve().parents[2]


def _cfg35_bf16() -> StrataQConfig:
    return StrataQConfig.from_json_file(REPO_ROOT / "configs" / "qwen4_35b_a3b_strataq.json")


def _cfg35_fp8() -> StrataQConfig:
    return StrataQConfig.from_json_file(REPO_ROOT / "configs" / "qwen4_35b_a3b_fp8_strataq.json")


def _cfg_tiny() -> StrataQConfig:
    return StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )


# ---------------------------------------------------------------------------
# 1. PEP 562 Lazy Hub & Strict SemVer / PEP-440 Validation
# ---------------------------------------------------------------------------


def test_sglang_adapter_pep562_exports() -> None:
    assert SGLANG_ARCHITECTURE == "Qwen4ExpForConditionalGeneration"
    assert MIN_SGLANG_VERSION == (1, 0, 0)
    assert "register_qwen4_exp_hooks" in dir(sglang_pkg)
    assert sglang_pkg.validate_sglang_version is validate_sglang_version
    missing_attr = "does_not_exist_abc"
    with pytest.raises(AttributeError):
        _ = getattr(sglang_pkg, missing_attr)


def test_parse_and_order_sglang_versions() -> None:
    ordered = [
        "0.5.16",
        "1.0.0.dev0",
        "1.0.0a1",
        "1.0.0b2",
        "1.0.0rc1",
        "1.0.0-rc.2",
        "1.0.0",
        "1.0.0.post1",
        "1.2.3",
    ]
    parsed = [parse_sglang_version(v) for v in ordered]
    for a, b in zip(parsed, parsed[1:], strict=False):
        assert a < b, f"Expected {a.raw} < {b.raw}"

    v_local = parse_sglang_version("1.0.0.dev0+g1a2b3c")
    assert v_local.core_tuple == (1, 0, 0)
    assert v_local.is_prerelease is True
    assert v_local.local == "g1a2b3c"

    v_post = parse_sglang_version("1.0.0.post1")
    assert v_post.is_postrelease is True
    assert v_post.is_prerelease is False


@pytest.mark.parametrize(
    "bad_version",
    [
        "",
        "   ",
        "v1.0.0",
        "1.0",
        "1",
        "1.0.0.0",
        "01.0.0",
        "1.02.0",
        "1.0.0-",
        "1.0.0+",
        "1.0.0.",
        "1.0.0foo",
        None,
        100,
        True,
    ],
)
def test_parse_sglang_version_rejects_malformed(bad_version: Any) -> None:
    with pytest.raises(SGLangVersionError):
        parse_sglang_version(bad_version)


def test_validate_sglang_version_rejects_legacy_0516_and_handles_prerelease() -> None:
    for old in ("0.5.16", "0.9.9", "0.9.9rc1", "0.99.0"):
        with pytest.raises(SGLangVersionError, match="1.0.0"):
            validate_sglang_version(old)

    assert validate_sglang_version("1.0.0").core_tuple == (1, 0, 0)
    assert validate_sglang_version("1.0.5+cu130").core_tuple == (1, 0, 5)
    assert validate_sglang_version("1.0.0.dev0", allow_prerelease=True) == ParsedSemVer(
        1, 0, 0, "dev0", "dev", 0, "", "1.0.0.dev0"
    )
    with pytest.raises(SGLangVersionError):
        validate_sglang_version("1.0.0.dev0", allow_prerelease=False)
    with pytest.raises(SGLangVersionError):
        validate_sglang_version("1.0.0rc1", allow_prerelease=False)
    assert validate_sglang_version("1.0.0", allow_prerelease=False).core_tuple == (1, 0, 0)


def test_require_sglang_missing_raises_import_error() -> None:
    with pytest.raises(ImportError, match="SGLang >= 1.0.0"):
        require_sglang()


# ---------------------------------------------------------------------------
# 2. BF16 + FP8 Config Validation & SGLang 1.0 FP8 Pinned-Host PLE Trap Guard
# ---------------------------------------------------------------------------


def test_validate_sglang_qwen4_config_bf16_and_fp8() -> None:
    cfg_bf16 = _cfg35_bf16()
    srv_bf16 = SGLangQwen4Config(
        dtype="bfloat16",
        quantization=None,
        tp_size=2,
        tp_rank=1,
        sglang_version="1.0.0",
    )
    assert validate_sglang_qwen4_config(srv_bf16, cfg_bf16, strict=True) == []

    # FP8 valid config: MUST set ple_embedding_dtype="float8_e4m3fn" when ple_offload_embedding=True
    cfg_fp8 = _cfg35_fp8()
    srv_fp8_ok = SGLangQwen4Config(
        dtype="auto",
        quantization="fp8",
        ple_offload_embedding=True,
        ple_embedding_dtype="float8_e4m3fn",
        tp_size=2,
        tp_rank=0,
        sglang_version="1.0.2",
    )
    assert validate_sglang_qwen4_config(srv_fp8_ok, cfg_fp8, strict=True) == []

    # SGLang 1.0 FP8 pinned-host PLE trap caught!
    srv_fp8_trap = SGLangQwen4Config(
        dtype="auto",
        quantization="fp8",
        ple_offload_embedding=True,
        ple_embedding_dtype=None,
    )
    with pytest.raises(SGLangConfigError, match="float8_e4m3fn"):
        validate_sglang_qwen4_config(srv_fp8_trap, cfg_fp8)


def test_validate_sglang_qwen4_config_rejects_disallowed_flags_and_bad_tp() -> None:
    cfg = _cfg35_bf16()

    with pytest.raises(SGLangConfigError, match="disable_radix_cache"):
        validate_sglang_qwen4_config(SGLangQwen4Config(disable_radix_cache=False), cfg)
    with pytest.raises(SGLangConfigError, match="enable_lora"):
        validate_sglang_qwen4_config(SGLangQwen4Config(enable_lora=True), cfg)
    with pytest.raises(SGLangConfigError, match="enable_dp_attention"):
        validate_sglang_qwen4_config(SGLangQwen4Config(enable_dp_attention=True), cfg)
    with pytest.raises(SGLangConfigError, match="pp_size"):
        validate_sglang_qwen4_config(SGLangQwen4Config(pp_size=2), cfg)
    with pytest.raises(SGLangConfigError, match="divisible by tp_size"):
        validate_sglang_qwen4_config(SGLangQwen4Config(tp_size=3), cfg)
    with pytest.raises(SGLangConfigError, match="trust_remote_code"):
        validate_sglang_qwen4_config(SGLangQwen4Config(trust_remote_code=True), cfg)
    with pytest.raises(SGLangConfigError, match="extra_server_args"):
        validate_sglang_qwen4_config(
            SGLangQwen4Config(extra_server_args={"speculative_algorithm": "EAGLE"}), cfg
        )
    with pytest.raises(SGLangVersionError):
        validate_sglang_qwen4_config(SGLangQwen4Config(sglang_version="0.5.16"), cfg)


# ---------------------------------------------------------------------------
# 3. TP Slicing, `qkv_proj`/`o_proj` Hook Registration & `alt_stream` Sync Guard
# ---------------------------------------------------------------------------


def test_slice_memory_readout_for_tp_exact_bounds() -> None:
    # 4 heads * head_dim 2 = 8 columns; tp_size=2 -> 4 cols per rank
    row = [float(i) for i in range(8)]
    r0 = slice_memory_readout_for_tp([row], total_num_heads=4, head_dim=2, tp_rank=0, tp_size=2)
    r1 = slice_memory_readout_for_tp([row], total_num_heads=4, head_dim=2, tp_rank=1, tp_size=2)
    assert r0 == [[0.0, 1.0, 2.0, 3.0]]
    assert r1 == [[4.0, 5.0, 6.0, 7.0]]

    # 3D batch
    r1_3d = slice_memory_readout_for_tp([[row]], total_num_heads=4, head_dim=2, tp_rank=1, tp_size=2)
    assert r1_3d == [[[4.0, 5.0, 6.0, 7.0]]]

    with pytest.raises(SGLangHookError):
        slice_memory_readout_for_tp([row], total_num_heads=4, head_dim=2, tp_rank=2, tp_size=2)
    with pytest.raises(SGLangHookError):
        slice_memory_readout_for_tp([[1.0, 2.0]], total_num_heads=4, head_dim=2, tp_rank=0, tp_size=2)


class _MockStream:
    def __init__(self, name: str) -> None:
        self.name = name
        self.waited_on: list[Any] = []

    def wait_stream(self, other: Any) -> None:
        self.waited_on.append(other)


class _MockHookHandle:
    def __init__(self, hooks: list[Any], fn: Any) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _MockProj:
    def __init__(self) -> None:
        self.hooks: list[Callable[..., Any]] = []

    def register_forward_pre_hook(self, fn: Callable[..., Any]) -> _MockHookHandle:
        self.hooks.append(fn)
        return _MockHookHandle(self.hooks, fn)

    def __call__(self, *args: Any) -> Any:
        cur = args
        for fn in list(self.hooks):
            res = fn(self, cur)
            if res is not None:
                cur = res
        return cur[0]


class _MockQwen4ExpLayer:
    def __init__(
        self,
        *,
        is_qsa: bool,
        tp_rank: int = 0,
        tp_size: int = 1,
        local_heads: int = 4,
        head_dim: int = 64,
        alt_stream: Any = None,
    ) -> None:
        self.is_qsa = is_qsa
        self.attn_tp_rank = tp_rank
        self.attn_tp_size = tp_size
        self.num_heads = local_heads
        self.head_dim = head_dim
        self.alt_stream = alt_stream
        self.qkv_proj = _MockProj()
        self.o_proj = _MockProj()


class _MockQwen4ExpModel:
    def __init__(self, layers: list[_MockQwen4ExpLayer]) -> None:
        class _Inner:
            def __init__(self, ls: list[_MockQwen4ExpLayer]) -> None:
                self.layers = ls

        self.model = _Inner(layers)


class _MockMemBlock:
    def __init__(self, total_width: int) -> None:
        self.total_width = total_width
        self.commit_calls = 0

    def forward_read(self, hidden: list[list[float]], state: float) -> list[list[float]]:
        # Produces unique per-column value so TP slicing is verified!
        return [[state + float(c) for c in range(self.total_width)] for _ in hidden]

    def forward_commit(self, hidden: list[list[float]], state: Any) -> float:
        self.commit_calls += 1
        return (0.0 if state is None else float(state)) + float(len(hidden))


def test_register_qwen4_exp_hooks_tp_alt_stream_and_cuda_graph_guards() -> None:
    cfg = _cfg_tiny()  # hidden=256, memory_layer_indices=(3,), num_heads=4, head_dim=64 -> width=256
    alt_stream = _MockStream("indexer_alt_stream")
    cur_stream = _MockStream("main_cuda_stream")
    capturing_flag = {"active": False}

    # TP=2, rank=1 -> local_heads=2, local_width=128 (cols 128..255)
    layers = [
        _MockQwen4ExpLayer(is_qsa=False),
        _MockQwen4ExpLayer(is_qsa=False),
        _MockQwen4ExpLayer(is_qsa=False),
        _MockQwen4ExpLayer(
            is_qsa=True,
            tp_rank=1,
            tp_size=2,
            local_heads=2,
            head_dim=64,
            alt_stream=alt_stream,
        ),
    ]
    model = _MockQwen4ExpModel(layers)
    blk = _MockMemBlock(total_width=256)

    handle = register_qwen4_exp_hooks(
        model,
        {3: blk},
        cfg,
        tp_rank=1,
        tp_size=2,
        overlap_indexer=True,
        allow_cuda_graph_read=False,
        current_stream_fn=lambda: cur_stream,
        is_capturing_fn=lambda: capturing_flag["active"],
    )
    assert handle.plan.snapshot_codec == SNAPSHOT_CODEC
    assert handle.plan.spec_for_layer(3).head_start == 2
    assert handle.plan.spec_for_layer(3).head_end == 4

    # Set active memory state = 10.0 and execute qkv_proj -> o_proj
    handle.set_states({3: 10.0})
    hidden = [[0.5] * 256]
    attn_local = [[1.0] * 128]
    layers[3].qkv_proj(hidden)
    combined = layers[3].o_proj(attn_local)

    # Verified: non-blocking wait_stream(alt_stream) fired before readout injection!
    assert cur_stream.waited_on == [alt_stream]
    assert handle.sync_guard.sync_count == 1
    assert handle.sync_guard.sync_log == [(3, "wait_stream")]
    # Verified: TP rank 1 got cols 128..255 -> 1.0 + (10.0 + 128) = 139.0, ..., 1.0 + (10.0 + 255) = 266.0
    assert combined[0][0] == 139.0
    assert combined[0][-1] == 266.0
    assert attn_local[0][0] == 1.0  # out-of-place addition!

    # memory_read=False ablation leaves attn_local unmodified
    handle.set_memory_read(False)
    layers[3].qkv_proj(hidden)
    ablation_out = layers[3].o_proj(attn_local)
    assert ablation_out == attn_local

    # commit_mode=True captures updated state
    handle.set_commit_mode(True)
    layers[3].qkv_proj(hidden)
    layers[3].o_proj(attn_local)
    assert handle.get_updated_states() == {3: 11.0}
    assert blk.commit_calls == 1

    # CUDA graph capture blocks BOTH commit and unconfigured read!
    capturing_flag["active"] = True
    layers[3].qkv_proj(hidden)
    with pytest.raises(SGLangHookError, match="commit is forbidden inside CUDA graph capture"):
        layers[3].o_proj(attn_local)

    handle.set_commit_mode(False)
    handle.set_memory_read(True)
    layers[3].qkv_proj(hidden)
    with pytest.raises(SGLangHookError, match="allow_cuda_graph_read=True"):
        layers[3].o_proj(attn_local)

    # Clean removal
    assert handle.remove() == 2
    assert handle.removed is True
    assert layers[3].qkv_proj.hooks == []
    assert layers[3].o_proj.hooks == []


def test_alt_stream_sync_guard_refuses_missing_stream_and_allows_cg_read_when_enabled() -> None:
    guard = AltStreamSyncGuard(overlap_indexer=True, allow_cuda_graph_read=True)
    alt = _MockStream("alt")
    cur = _MockStream("cur")
    layer = _MockQwen4ExpLayer(is_qsa=True, alt_stream=alt)

    # Missing current stream when alt_stream active raises SGLangHookError (never silent skip!)
    with pytest.raises(SGLangHookError, match="wait_stream"):
        guard.synchronize_before_readout(layer, 3, current_stream_fn=lambda: None)

    # Read allowed during capture when allow_cuda_graph_read=True, while commit still forbidden!
    assert (
        guard.synchronize_before_readout(
            layer,
            3,
            current_stream_fn=lambda: cur,
            is_capturing_fn=lambda: True,
            is_commit=False,
        )
        is True
    )
    assert cur.waited_on == [alt]
    with pytest.raises(SGLangHookError, match="commit is forbidden"):
        guard.synchronize_before_readout(
            layer,
            3,
            current_stream_fn=lambda: cur,
            is_capturing_fn=lambda: True,
            is_commit=True,
        )


def test_register_qwen4_exp_hooks_rejects_non_qsa_layer() -> None:
    cfg = _cfg_tiny()
    bad_layers = [_MockQwen4ExpLayer(is_qsa=False) for _ in range(4)]
    with pytest.raises(SGLangHookError, match="is_qsa=False"):
        register_qwen4_exp_hooks(_MockQwen4ExpModel(bad_layers), {3: _MockMemBlock(256)}, cfg)


# ---------------------------------------------------------------------------
# 4. Snapshot Identity Binding & Checkpoint Weight Key Mapping
# ---------------------------------------------------------------------------


def test_sglang_snapshot_identity_and_weight_key_mapping() -> None:
    cfg = _cfg35_bf16()
    plan = build_qwen4_exp_hook_plan(cfg, tokenizer_template_sha256="b" * 64)
    expected = compute_snapshot_identity(cfg, tokenizer_template_sha256="b" * 64)
    assert plan.snapshot_identity == expected
    assert compute_sglang_snapshot_identity(cfg, "b" * 64) == expected
    assert verify_sglang_snapshot_identity(cfg, expected, tokenizer_template_sha256="b" * 64) is True
    assert verify_sglang_snapshot_identity(cfg, "0" * 64, tokenizer_template_sha256="b" * 64) is False

    assert is_skipped_sglang_weight("model.visual.patch_embed.weight") is True
    assert is_skipped_sglang_weight("mtp.layers.0.weight") is True
    assert is_skipped_sglang_weight("model.layers.3.rotary_emb.inv_freq") is True
    assert is_skipped_sglang_weight("model.layers.3.self_attn.q_proj.weight") is False

    assert is_strataq_adapter_weight("model.language_model.layers.3.self_attn.strataq.in_proj.weight") is True
    assert is_strataq_adapter_weight("model.language_model.layers.3.self_attn.memt.in_proj.weight") is True
    assert is_strataq_adapter_weight("layers.3.self_attn.strataq.decay_bias") is True
    assert is_strataq_adapter_weight("layers.3.self_attn.memt.decay_bias") is True
    assert is_strataq_adapter_weight("model.layers.3.self_attn.o_proj.weight") is False

    parts = partition_checkpoint_weight_keys(
        [
            "model.visual.encoder.weight",
            "mtp.head.weight",
            "model.layers.3.rotary_emb.inv_freq",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "layers.3.self_attn.strataq.in_proj.weight",
        ],
        config=cfg,
    )
    assert len(parts["skipped"]) == 3
    assert parts["backbone"] == {
        "model.language_model.layers.3.self_attn.o_proj.weight": "model.layers.3.o_proj.weight"
    }
    adapter_parts = parts["strataq"] if "strataq" in parts else parts["memt"]
    assert adapter_parts == {
        "layers.3.self_attn.strataq.in_proj.weight": (
            "model.language_model.layers.3.self_attn.strataq.in_proj.weight"
        )
    }

    # Adapter weight targeting non-memory layer rejected when config supplied
    with pytest.raises(SGLangConfigError, match="non-memory layer"):
        map_sglang_weight_key("layers.0.self_attn.strataq.decay_bias", config=cfg)
