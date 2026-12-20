"""PyTorch & transformers runtime tests for M2: Backbone Adapter, Hooks, PLE Streaming & Session.

Skips cleanly on CPU-only DevBox without PyTorch via pytest.importorskip("torch");
executes in full on Google Colab (01_verify_and_smoke_test.ipynb).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint as torch_checkpoint  # noqa: E402

from strataq.backbone.adapter import (  # noqa: E402
    BackboneAdapterError,
    StrataQQwen4MoeForCausalLM,
    has_transformers,
)
from strataq.backbone.ple_offload import (  # noqa: E402
    compute_ple_table_specs,
    load_ple_index_map,
    plan_sharded_ple_load,
    stream_load_ple_shards_into_tensor,
)
from strataq.backbone.synthetic import (  # noqa: E402
    build_synthetic_qwen4_config,
    build_synthetic_qwen4_model,
)
from strataq.config import StrataQConfig  # noqa: E402
from strataq.session import StrataQSession  # noqa: E402
from strataq.snapshot import (  # noqa: E402
    SafeTensorRecord,
    tensor_to_safetensor_record,
    write_safetensors_file,
)

pytestmark = pytest.mark.torch


# ---------------------------------------------------------------------------
# Minimal Architectural PyTorch Qwen4 Proxy (4-stream HC + 3:1 GDN/QSA + Sigmoid Pre-o_proj)
# ---------------------------------------------------------------------------


@dataclass
class _CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class _MiniHyperConnection(nn.Module):
    def __init__(self, hc_count: int, hidden_size: int) -> None:
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.mix_down = nn.Linear(hc_count * hidden_size, hidden_size, bias=False)
        self.inject = nn.Linear(hidden_size, hc_count, bias=False)

    def forward(self, widened: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        single = self.mix_down(widened)
        weights = torch.softmax(self.inject(single), dim=-1)
        return single, widened, weights


class _MiniQSAAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, kv_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, 2 * num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, 2 * self.head_dim)
        q, gate = torch.chunk(qg, 2, dim=-1)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.kv_heads, self.head_dim)
        rep = self.num_heads // self.kv_heads
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        gated = attn_out * torch.sigmoid(gate.reshape(bsz, seq_len, -1))
        return self.o_proj(gated)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, cfg: StrataQConfig, layer_type: str) -> None:
        super().__init__()
        bb = cfg.backbone
        self.layer_type = layer_type
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = torch_checkpoint
        self.attn_hyper_connection = _MiniHyperConnection(bb.hc_count, bb.hidden_size)
        if layer_type == "indexed_attention":
            self.self_attn = _MiniQSAAttention(
                bb.hidden_size, bb.num_attention_heads, bb.num_key_value_heads, bb.head_dim
            )
            self.linear_attn = None
        else:
            self.self_attn = None
            self.linear_attn = nn.Linear(bb.hidden_size, bb.hidden_size, bias=False)

    def _core_forward(self, widened: torch.Tensor) -> torch.Tensor:
        single, hyper_in, inj_w = self.attn_hyper_connection(widened)
        if self.layer_type == "indexed_attention":
            assert self.self_attn is not None
            out = self.self_attn(single)
        else:
            assert self.linear_attn is not None
            out = self.linear_attn(single)
        inj = out.unsqueeze(-2) * inj_w.unsqueeze(-1)
        return hyper_in + inj.flatten(-2)

    def forward(self, widened: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            return self._gradient_checkpointing_func(self._core_forward, widened)
        return self._core_forward(widened)


class _MiniQwen4TextModel(nn.Module):
    def __init__(self, cfg: StrataQConfig) -> None:
        super().__init__()
        bb = cfg.backbone
        self.hc_count = bb.hc_count
        self.embed_tokens = nn.Embedding(bb.vocab_size, bb.hidden_size)
        self.layers = nn.ModuleList(
            [_MiniDecoderLayer(cfg, lt) for lt in bb.resolved_layer_types]
        )
        self.collapse = nn.Linear(bb.hc_count * bb.hidden_size, bb.hidden_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **_kwargs: Any,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        widened = x.repeat(1, 1, self.hc_count)
        for layer in self.layers:
            widened = layer(widened)
        return self.collapse(widened)


class _MiniQwen4CausalLM(nn.Module):
    def __init__(self, cfg: StrataQConfig) -> None:
        super().__init__()

        class _CfgHolder:
            _attn_implementation = cfg.backbone.attn_implementation

        self.config = _CfgHolder()
        self.model = _MiniQwen4TextModel(cfg)
        self.lm_head = nn.Linear(cfg.backbone.hidden_size, cfg.backbone.vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
    ) -> None:
        kw = gradient_checkpointing_kwargs or {"use_reentrant": False}
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = lambda fn, *a, _kw=kw: torch_checkpoint(
                fn, *a, **_kw
            )

    def gradient_checkpointing_disable(self) -> None:
        for layer in self.model.layers:
            layer.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> _CausalLMOutput:
        hidden = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds, **kwargs)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        return _CausalLMOutput(logits=logits, loss=loss)


# ---------------------------------------------------------------------------
# 1. Frozen Backbone, Exact Param Count, Ablation Parity & Autograd Flow
# ---------------------------------------------------------------------------


def test_memt_wrapper_frozen_backbone_ablation_and_differentiable_grad_flow() -> None:
    torch.manual_seed(7)
    cfg = build_synthetic_qwen4_config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        indexer_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        gate_rank=16,
        wy_tile_tokens=32,
        chunk_tokens=32,
    )

    bare = _MiniQwen4CausalLM(cfg)
    model = StrataQQwen4MoeForCausalLM.from_backbone_model(
        bare, cfg, init_from_backbone=True, memory_dtype=torch.float32
    )
    model.assert_backbone_frozen()
    assert model.trainable_param_count() == cfg.memory_param_count()
    assert model.init_report[3] == "qwen4_attention"

    hist_ids = torch.randint(3, 200, (1, 12))
    query_ids = torch.randint(3, 200, (1, 8))

    # Bare vs memory_read=False bit-exact logit parity
    with torch.no_grad():
        bare_logits = bare(input_ids=query_ids).logits
        off_logits = model(input_ids=query_ids, memory_read=False).logits
    assert torch.equal(bare_logits, off_logits)

    # End-to-end differentiable commit -> read -> loss -> backward!
    states = model.commit_memory_states(hist_ids, None)
    assert set(states.keys()) == {3}
    assert states[3].dtype == torch.float32
    assert float(states[3].abs().sum().item()) > 0.0

    out = model(input_ids=query_ids, memory_states=states, labels=query_ids, memory_read=True)
    assert out.loss is not None
    assert not torch.allclose(out.logits, bare_logits)
    out.loss.backward()

    # Every frozen backbone param has grad=None; memory block has finite non-zero grads!
    for p in model.backbone.parameters():
        assert p.grad is None
    mem_grads = [p.grad for p in model.memory_blocks.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in mem_grads)
    assert sum(float(g.abs().sum().item()) for g in mem_grads if g is not None) > 0.0


def test_memt_wrapper_gradient_checkpointing_replay_with_interleaved_teacher() -> None:
    torch.manual_seed(11)
    cfg = build_synthetic_qwen4_config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        indexer_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        gate_rank=16,
        wy_tile_tokens=32,
        chunk_tokens=32,
    )
    bare = _MiniQwen4CausalLM(cfg)
    model = StrataQQwen4MoeForCausalLM.from_backbone_model(bare, cfg, init_from_backbone=True)
    model.train()
    model.gradient_checkpointing_enable({"use_reentrant": False})

    hist_ids = torch.randint(3, 200, (1, 10))
    query_ids = torch.randint(3, 200, (1, 6))

    states = model.commit_memory_states(hist_ids, None)
    student_out = model(
        input_ids=query_ids, memory_states=states, labels=query_ids, memory_read=True
    )
    # Interleaved memory_read=False teacher pass BEFORE student backward!
    with torch.no_grad():
        _ = model(input_ids=query_ids, memory_states=None, memory_read=False)

    student_out.loss.backward()
    for p in model.backbone.parameters():
        assert p.grad is None
    mem_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for p in model.memory_blocks.parameters()
        if p.grad is not None
    )
    assert mem_grad_norm > 0.0


def test_inputs_embeds_without_ple_input_ids_rejected_in_torch_forward() -> None:
    cfg = build_synthetic_qwen4_config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        indexer_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        gate_rank=16,
        wy_tile_tokens=32,
        chunk_tokens=32,
    )
    model = StrataQQwen4MoeForCausalLM.from_backbone_model(_MiniQwen4CausalLM(cfg), cfg)
    embeds = torch.randn(1, 4, 64)
    with pytest.raises(BackboneAdapterError, match="ple_input_ids"):
        model.commit_memory_states(inputs_embeds=embeds)


def test_stream_load_ple_shards_into_real_torch_tensor(tmp_path: Path) -> None:
    cfg = build_synthetic_qwen4_config()
    spec = compute_ple_table_specs(cfg)[0]
    weight_map: dict[str, str] = {}
    expected_rows: list[torch.Tensor] = []

    for shard_idx, (r_start, r_end) in enumerate(spec.shard_row_ranges):
        n_rows = r_end - r_start
        ten = torch.full(
            (n_rows, spec.head_dim_per_ngram), float(shard_idx + 1), dtype=torch.bfloat16
        )
        expected_rows.append(ten)
        rec = tensor_to_safetensor_record(ten)
        assert isinstance(rec, SafeTensorRecord)
        key = (
            f"model.layers.{spec.layer_idx}.ple.ple_embedding."
            f"ngram_embedding.shard_{shard_idx}.weight"
        )
        fname = f"ple_shard_{shard_idx}.safetensors"
        write_safetensors_file(tmp_path / fname, {key: rec})
        weight_map[key] = fname

    idx_path = tmp_path / "model.safetensors.index.json"
    idx_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    plan = plan_sharded_ple_load(
        cfg, shard_index_map=load_ple_index_map(idx_path), checkpoint_dir=tmp_path
    )
    loaded = stream_load_ple_shards_into_tensor(
        plan, spec.layer_idx, device="cpu", use_pure_python=True
    )
    expected = torch.cat(expected_rows, dim=0)
    assert loaded.device.type == "cpu"
    assert loaded.dtype == torch.bfloat16
    assert torch.equal(loaded, expected)


def test_torch_session_from_model_and_adapter_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(19)
    cfg = build_synthetic_qwen4_config(
        vocab_size=320,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        hc_count=4,
        hc_lowrank=16,
        indexer_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=128,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        gate_rank=16,
        wy_tile_tokens=32,
        chunk_tokens=32,
    )
    model = StrataQQwen4MoeForCausalLM.from_backbone_model(_MiniQwen4CausalLM(cfg), cfg)
    adapter_path = tmp_path / "strataq_adapter.safetensors"
    model.save_strataq_adapter(adapter_path, use_pure_python=True)
    model.load_strataq_adapter(adapter_path, use_pure_python=True)

    snap_path = tmp_path / "torch_session.safetensors"
    sess = StrataQSession.from_model(model, device="cpu")
    sess.ingest("My kitten is named memmy.")
    resp = sess.chat("Who is my kitten?", commit=False, max_new_tokens=4)
    assert isinstance(resp.content, str)
    sess.save_state(snap_path)
    sess.reset()
    sess.load_state(snap_path, strict_identity=True)
    assert sess.get_state_stats()["has_written"] is True


@pytest.mark.transformers
def test_real_hf_transformers_synthetic_qwen4_model_smoke() -> None:
    if not has_transformers():
        pytest.skip("transformers >= 5.27.1 not installed")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeForCausalLM"):
        pytest.skip("transformers lacks Qwen4MoeForCausalLM (< 5.27.1)")

    cfg = build_synthetic_qwen4_config()
    model = build_synthetic_qwen4_model(cfg, wrap_memt=True, device="cpu")
    model.assert_backbone_frozen()
    assert model.trainable_param_count() == 393_540

    ids = torch.randint(3, 1000, (1, 8))
    states = model.commit_memory_states(ids, None)
    out = model(input_ids=ids, memory_states=states, labels=ids, memory_read=True)
    out.loss.backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.memory_blocks.parameters()
    )
