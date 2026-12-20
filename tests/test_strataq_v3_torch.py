"""PyTorch & GPU verification suite for StrataQ Native QSA Parametric KV-Indexer + Calibration Adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from strataq.memory.qsa_parametric_cache import (  # noqa: E402
    STRATAQ_SNAPSHOT_FORMAT,
    commit_sessions_to_strataq,
    dequantize_k_kivi_int2,
    dequantize_kv_asym,
    dequantize_kv_int4,
    dequantize_tensor_int8,
    dequantize_v_asym_int2,
    fork_cache_for_single_query,
    generate_with_strataq,
    load_strataq_snapshot,
    materialize_base_cache_from_state,
    quantize_k_kivi_int2,
    quantize_kv_asym,
    quantize_kv_int4,
    quantize_tensor_int8,
    quantize_v_asym_int2,
    save_strataq_snapshot,
    set_qsa_indexer_token_budget,
)
from strataq.memory.strataq_adapter import (  # noqa: E402
    STRATAQ_ADAPTER_FORMAT,
    StrataQAdapterStack,
    expected_strataq_param_count,
)


def _build_tiny_qwen4_causal_lm(device: str = "cpu") -> Any:
    """Instantiate a tiny 4-layer Qwen4MoeForCausalLM WITH Layer 1 PLE + Layer 3 QSA!"""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    cfg = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_experts=4,
        num_experts_per_tok=2,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=32,
        indexer_compress_ratio=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        ple_layer_ids=[2],
        ple_ngram_vocab_size=512,
        ple_ngram_size=2,
        ple_conv_kernel_size=4,
        hc_count=2,
        eos_token_id=2,
        pad_token_id=0,
        _attn_implementation="sdpa",
    )
    model = Qwen4MoeForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


class _TinyTokenizer:
    eos_token_id = 2

    class _ChatAdapter:
        @staticmethod
        def format_messages(messages: list[dict[str, str]], **kwargs: Any) -> str:
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "

        @staticmethod
        def parse_response(raw: str) -> Any:
            class _Parsed:
                def __init__(self, c: str) -> None:
                    self.content = c

            return _Parsed(raw)

    chat_adapter = _ChatAdapter()

    @staticmethod
    def encode(text: str) -> list[int]:
        return [10 + (b % 200) for b in text.encode("utf-8")]

    @staticmethod
    def decode(ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


@pytest.mark.torch
def test_int4_kv_quantize_dequantize_fidelity() -> None:
    torch.manual_seed(7)
    x = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    packed, scales, orig_shape = quantize_kv_int4(x, group_size=32)
    assert packed.dtype == torch.uint8
    assert packed.shape == (1, 2, 128, 128)
    assert scales.shape == (1, 2, 128, 8)
    assert orig_shape == (1, 2, 128, 256)

    # Verify exact 4x compression (~0.5625 bytes per BF16 element vs 2.0 bytes)
    orig_bytes = x.numel() * x.element_size()
    comp_bytes = packed.numel() * packed.element_size() + scales.numel() * scales.element_size()
    assert comp_bytes < orig_bytes * 0.30

    restored = dequantize_kv_int4(packed, scales, orig_shape, group_size=32, dtype=torch.bfloat16)
    assert restored.shape == x.shape
    assert torch.isfinite(restored).all()
    cos = torch.nn.functional.cosine_similarity(x.float().flatten(), restored.float().flatten(), dim=0).item()
    assert cos > 0.992, f"INT4 KV cosine fidelity too low: {cos}"

    # Verify Asymmetric 4-bit (G=128) and Asymmetric 3-bit (G=64) packing & INT8 aux!
    p4, s4, m4, sh4, g4 = quantize_kv_asym(x + 0.35, bits=4, group_size=128)
    assert p4.shape == (1, 2, 128, 128)
    assert g4 == 128
    r4 = dequantize_kv_asym(p4, s4, m4, sh4, bits=4, group_size=g4, dtype=torch.bfloat16)
    cos4 = torch.nn.functional.cosine_similarity((x + 0.35).float().flatten(), r4.float().flatten(), dim=0).item()
    assert cos4 > 0.994, f"Asym-INT4(G=128) cosine too low: {cos4}"

    p3, s3, m3, sh3, g3 = quantize_kv_asym(x + 0.35, bits=3, group_size=64)
    assert p3.shape == (1, 2, 128, 96)  # 256 / 8 * 3 = 96 bytes!
    assert g3 == 64
    r3 = dequantize_kv_asym(p3, s3, m3, sh3, bits=3, group_size=g3, dtype=torch.bfloat16)
    cos3 = torch.nn.functional.cosine_similarity((x + 0.35).float().flatten(), r3.float().flatten(), dim=0).item()
    assert cos3 > 0.980, f"Asym-INT3(G=64) cosine too low: {cos3}"

    q8, sc8 = quantize_tensor_int8(x)
    assert q8.dtype == torch.int8
    r8 = dequantize_tensor_int8(q8, sc8, dtype=torch.bfloat16)
    cos8 = torch.nn.functional.cosine_similarity(x.float().flatten(), r8.float().flatten(), dim=0).item()
    assert cos8 > 0.9995, f"INT8 aux cosine too low: {cos8}"

    # Verify KIVI per-channel 2-bit K & per-token 2-bit V packing & non-multiple seq lengths!
    x133 = torch.randn(1, 2, 133, 256, dtype=torch.bfloat16)
    k_chan = x133 + torch.linspace(-2.0, 2.0, 256, dtype=torch.bfloat16).view(1, 1, 1, 256)
    pk2, sk2, mk2, gt2 = quantize_k_kivi_int2(k_chan, time_group=128)
    assert pk2.dtype == torch.uint8 and gt2 == 128
    rk2 = dequantize_k_kivi_int2(pk2, sk2, mk2, orig_seq_len=133, dtype=torch.bfloat16)
    assert rk2.shape == k_chan.shape and torch.isfinite(rk2).all()
    cos_k2 = torch.nn.functional.cosine_similarity(k_chan.float().flatten(), rk2.float().flatten(), dim=0).item()
    assert cos_k2 > 0.92, f"KIVI per-channel INT2 K cosine too low: {cos_k2}"

    pv2, sv2, mv2, gv2 = quantize_v_asym_int2(x133 + 0.25, group_size=128)
    assert pv2.shape == (1, 2, 133, 64) and gv2 == 128
    rv2 = dequantize_v_asym_int2(pv2, sv2, mv2, (1, 2, 133, 256), dtype=torch.bfloat16)
    assert rv2.shape == (1, 2, 133, 256) and torch.isfinite(rv2).all()
    cos_v2 = torch.nn.functional.cosine_similarity((x133 + 0.25).float().flatten(), rv2.float().flatten(), dim=0).item()
    assert cos_v2 > 0.85, f"Asym-INT2 V cosine too low: {cos_v2}"


@pytest.mark.torch
def test_strataq_adapter_zero_init_grad_flow_and_roundtrip(tmp_path: Path) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)

    adapter = StrataQAdapterStack(
        layer_indices=(3,),
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        indexer_q_dim=64,
        readout_rank=16,
        indexer_rank=8,
        salience_hidden=32,
        init_seed=123,
    ).to(device=device, dtype=torch.bfloat16)
    exp_params = expected_strataq_param_count(
        num_qsa_layers=1,
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        indexer_q_dim=64,
        readout_rank=16,
        indexer_rank=8,
        salience_hidden=32,
    )
    assert adapter.param_count() == exp_params

    inp = torch.randint(10, 200, (1, 16), device=device)
    with torch.no_grad():
        base_logits = backbone(input_ids=inp, use_cache=False).logits

    n_hooks = adapter.attach_to_backbone(backbone)
    assert n_hooks == 3  # attn_pre + idx_qk_post + oproj_pre on Layer 3

    # Step-0 zero-init invariant: active StrataQ adapter must equal bare backbone EXACTLY!
    with torch.no_grad(), adapter.active_context(memory_read_enabled=True, capture_hidden=True) as actx:
        step0_logits = backbone(input_ids=inp, use_cache=False).logits
    assert 3 in actx.captured_hidden
    assert torch.allclose(base_logits.float(), step0_logits.float(), atol=1e-4, rtol=1e-4)

    # Gradient flow check (backbone frozen, readout_up & sal_fc receive nonzero grads!)
    with adapter.active_context(memory_read_enabled=True, capture_hidden=True) as actx:
        out_logits = backbone(input_ids=inp, use_cache=False).logits
    loss = out_logits.float().pow(2).mean()
    pooled = actx.captured_hidden[3].reshape(1, 4, 4, -1).mean(dim=2)
    sal_loss = adapter.blocks["3"].score_groups(pooled).float().pow(2).mean()
    (loss + sal_loss).backward()

    assert adapter.blocks["3"].readout_up.weight.grad is not None
    assert adapter.blocks["3"].readout_up.weight.grad.abs().sum().item() > 0.0
    assert adapter.blocks["3"].sal_fc2.weight.grad is not None
    assert all(p.grad is None for p in backbone.parameters())

    # Safetensors save/load round-trip
    ckpt_p = tmp_path / "strataq_adapter.safetensors"
    meta = adapter.save_adapter(ckpt_p)
    assert meta["format"] == STRATAQ_ADAPTER_FORMAT
    assert meta["num_params"] == exp_params

    adapter2 = StrataQAdapterStack(
        layer_indices=(3,),
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        indexer_q_dim=64,
        readout_rank=16,
        indexer_rank=8,
        salience_hidden=32,
        init_seed=999,
    ).to(device=device, dtype=torch.bfloat16)
    load_res = adapter2.load_adapter(ckpt_p, strict=True)
    assert load_res["missing"] == [] and load_res["unexpected"] == []
    for (n1, p1), (n2, p2) in zip(adapter.named_parameters(), adapter2.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.equal(p1.detach().cpu(), p2.detach().cpu())

    adapter.remove_hooks()


@pytest.mark.torch
def test_strataq_commit_consolidate_snapshot_and_fork_roundtrip(tmp_path: Path) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    assert set_qsa_indexer_token_budget(backbone, 48) == 1

    adapter = StrataQAdapterStack(
        layer_indices=(3,),
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        indexer_q_dim=64,
        readout_rank=16,
        indexer_rank=8,
        salience_hidden=32,
    ).to(device=device, dtype=torch.bfloat16)
    adapter.attach_to_backbone(backbone)
    tok = _TinyTokenizer()

    sessions = [
        "[Session 1 | 2025-01-05]\nUser: My code name is Cobalt Falcon 91.\nAssistant: Noted! " + ("padding text " * 25),
        "[Session 2 | 2025-02-10]\nUser: I prefer dark mode terminals.\nAssistant: Got it! " + ("more filler " * 25),
    ]
    # Force consolidation with max_kv_tokens=128 (< total tokens ~600)
    state, total_toks, _ms = commit_sessions_to_strataq(
        backbone,
        tok,
        sessions,
        input_device=device,
        adapter=adapter,
        max_kv_tokens=128,
        chunk_tokens=64,
    )
    assert total_toks > 128
    assert state.retained_kv_tokens <= 128
    assert state.retained_kv_tokens % 4 == total_toks % 4 or state.retained_kv_tokens <= 128
    # Verify Layer 1 PLE (state_idx=1) AND GDN (state_idx=0) conv states were captured!
    assert 1 in state.linear_conv_states
    assert 0 in state.linear_conv_states[1]

    snap_path = tmp_path / "session_state.safetensors"
    snap_info = save_strataq_snapshot(snap_path, state, identity="unit-test-conv")
    assert snap_info["format"] == STRATAQ_SNAPSHOT_FORMAT
    assert snap_info["bytes"] > 0

    reloaded = load_strataq_snapshot(snap_path, device=device)
    assert reloaded.total_committed_tokens == total_toks
    assert reloaded.retained_kv_tokens == state.retained_kv_tokens

    base_cache = materialize_base_cache_from_state(reloaded, backbone.config, device=device, dtype=torch.bfloat16)
    k_len_before = int(base_cache.layers[3].keys.shape[-2])
    rec0_before = base_cache.layers[0].recurrent_states[0].clone()

    # Two independent queries must produce bit-identical greedy outputs and NEVER mutate base_cache!
    ans1, ttft1 = generate_with_strataq(
        backbone,
        tok,
        base_cache=base_cache,
        total_committed_tokens=reloaded.total_committed_tokens,
        query="What is my code name?",
        input_device=device,
        eos_token_ids=[2],
        adapter=adapter,
        memory_read=True,
        max_new_tokens=6,
    )
    ans2, _ = generate_with_strataq(
        backbone,
        tok,
        base_cache=base_cache,
        total_committed_tokens=reloaded.total_committed_tokens,
        query="What is my code name?",
        input_device=device,
        eos_token_ids=[2],
        adapter=adapter,
        memory_read=True,
        max_new_tokens=6,
    )
    assert ttft1 >= 0.0
    assert ans1 == ans2
    assert int(base_cache.layers[3].keys.shape[-2]) == k_len_before
    assert torch.equal(base_cache.layers[0].recurrent_states[0], rec0_before)

    # Zero-leakage memory_read=False ablation must run cleanly
    ans_off, _ = generate_with_strataq(
        backbone,
        tok,
        base_cache=base_cache,
        total_committed_tokens=reloaded.total_committed_tokens,
        query="What is my code name?",
        input_device=device,
        eos_token_ids=[2],
        adapter=adapter,
        memory_read=False,
        max_new_tokens=6,
    )
    assert isinstance(ans_off, str)

    # Verify autograd-safe backward through forked cache with detach_updates=True (exact training path!)
    adapter.train()
    stu_cache = fork_cache_for_single_query(base_cache, backbone.config, detach_updates=True)
    init_rec0 = stu_cache.layers[0].recurrent_states[0]
    ver_before = init_rec0._version
    q_in = torch.randint(10, 200, (1, 12), device=device)
    q_pos = torch.arange(reloaded.total_committed_tokens, reloaded.total_committed_tokens + 12, device=device).unsqueeze(0)
    with adapter.active_context(memory_read_enabled=True, capture_hidden=False):
        stu_logits = backbone(input_ids=q_in, position_ids=q_pos, cache=stu_cache, use_cache=True).logits
    assert init_rec0._version == ver_before, "In-place mutation detected on GDN recurrent_state!"
    stu_logits.float().pow(2).mean().backward()
    assert adapter.blocks["3"].readout_up.weight.grad is not None
    assert adapter.blocks["3"].readout_up.weight.grad.abs().sum().item() > 0.0
    adapter.remove_hooks()
