"""Unit tests for Milestone M3: data chunking/packing, synthetic datasets, losses, WSD, cache & trainer."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest

from strataq.config import StrataQConfig
from strataq.data import (
    DEFAULT_EOS_TOKEN_ID,
    MEMORY_CATEGORIES,
    chunk_token_sequence,
    format_unified_trajectory,
    generate_synthetic_memory_dataset,
    load_dataset_jsonl,
    pack_trajectories,
    save_dataset_jsonl,
)
from strataq.training import (
    StrataQTrainer,
    TeacherTopKCache,
    TrainConfig,
    WSDSchedule,
    cross_entropy_loss_ref,
    top_k_forward_kl_loss_ref,
)


def test_chunk_token_sequence_boundaries_and_validation() -> None:
    assert chunk_token_sequence([]) == []
    assert chunk_token_sequence([7]) == [[7]]
    seq = list(range(1, 4097))
    chunks = chunk_token_sequence(seq, chunk_tokens=2048, eos_token_id=DEFAULT_EOS_TOKEN_ID)
    assert [len(c) for c in chunks] == [2048, 2048]
    assert [t for c in chunks for t in c] == seq

    with pytest.raises(ValueError):
        chunk_token_sequence([], chunk_tokens=0)
    with pytest.raises(ValueError):
        chunk_token_sequence([1, 2], chunk_tokens=-4)


def test_pack_trajectories_eos_isolation_and_oversized_lossless() -> None:
    eos = DEFAULT_EOS_TOKEN_ID
    packed = pack_trajectories([[10, 11], [20, 21, eos], [30, 31]], max_pack_tokens=16, eos_token_id=eos)
    assert len(packed) == 1
    p = packed[0]
    assert p.num_trajectories == 3
    assert len(p.token_ids) == len(p.seq_idx) == len(p.attention_mask)
    # Every trajectory boundary must have an EOS separator and distinct seq_idx.
    i11, i20, i21, i30 = (p.token_ids.index(x) for x in (11, 20, 21, 30))
    assert p.seq_idx[i11] != p.seq_idx[i20] and eos in p.token_ids[i11 + 1 : i20]
    assert p.seq_idx[i21] != p.seq_idx[i30] and eos in p.token_ids[i21 + 1 : i30]

    # Oversized trajectory splits losslessly across packs.
    big = list(range(100, 145))
    split = pack_trajectories([big], max_pack_tokens=16, eos_token_id=eos)
    assert len(split) == 3
    assert [t for pk in split for t in pk.token_ids] == big

    with pytest.raises(ValueError):
        pack_trajectories([], max_pack_tokens=0)


def test_synthetic_dataset_and_jsonl_roundtrip(tmp_path: Path) -> None:
    samples = generate_synthetic_memory_dataset(25, seed=42)
    assert len(samples) == 25
    assert {s.category for s in samples} == set(MEMORY_CATEGORIES)
    assert generate_synthetic_memory_dataset(25, seed=42) == samples
    assert generate_synthetic_memory_dataset(25, seed=99) != samples
    assert generate_synthetic_memory_dataset(0, seed=42) == []

    out = save_dataset_jsonl(samples, tmp_path / "train.jsonl")
    reloaded = load_dataset_jsonl(out)
    assert reloaded == samples

    unified = format_unified_trajectory(samples[0].history_chunks, samples[0].query, samples[0].teacher_response)
    assert unified["chunk_tokens"] == 2048 and unified["eos_token_id"] == DEFAULT_EOS_TOKEN_ID

    with pytest.raises(ValueError):
        generate_synthetic_memory_dataset(-1)
    with pytest.raises(ValueError):
        generate_synthetic_memory_dataset(5, categories=())
    with pytest.raises(ValueError):
        generate_synthetic_memory_dataset(5, categories=("bogus",))


def test_losses_reference_math() -> None:
    t_logits = [[0.0, 2.0, -5.0, 2.0 + math.log(3.0), -10.0]]
    s_logits = [[100.0, 1.0, 50.0, 1.0, 99.0]]
    expected = 0.75 * math.log(0.75 / 0.5) + 0.25 * math.log(0.25 / 0.5)
    assert math.isclose(top_k_forward_kl_loss_ref(t_logits, t_logits, k=2), 0.0, abs_tol=1e-9)
    assert math.isclose(top_k_forward_kl_loss_ref(t_logits, s_logits, k=2), expected, rel_tol=1e-9)
    assert top_k_forward_kl_loss_ref(t_logits, s_logits, k=2, mask=[0]) == 0.0

    ce = cross_entropy_loss_ref([[0.0, 0.0]], [1])
    assert math.isclose(ce, math.log(2.0), rel_tol=1e-9)

    with pytest.raises(ValueError):
        top_k_forward_kl_loss_ref(t_logits, s_logits, k=0)
    with pytest.raises(ValueError):
        top_k_forward_kl_loss_ref(t_logits, s_logits, k=2, temperature=0.0)


def test_wsd_schedule_phases_and_clamping() -> None:
    sched = WSDSchedule(peak_lr=1e-4, min_lr=5e-6, warmup_steps=10, total_steps=100, decay_steps=20)
    assert sched.lr_at(0) == 0.0
    assert math.isclose(sched.lr_at(5), 5e-5, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(10), 1e-4, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(80), 1e-4, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(90), 5.25e-5, rel_tol=1e-6)
    assert math.isclose(sched.lr_at(100), 5e-6, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(500), 5e-6, rel_tol=1e-9)

    with pytest.raises(ValueError):
        sched.lr_at(-1)
    with pytest.raises(ValueError):
        WSDSchedule(peak_lr=1e-4, min_lr=5e-6, warmup_steps=60, total_steps=100, decay_steps=50)


def test_teacher_topk_cache_roundtrip_and_corruption(tmp_path: Path) -> None:
    cache = TeacherTopKCache(tmp_path / "cache")
    rng = random.Random(7)
    idx = [rng.sample(range(248320), 64) for _ in range(3)]
    log = [sorted((rng.uniform(-6.0, 6.0) for _ in range(64)), reverse=True) for _ in range(3)]
    p = cache.save_batch("b001", idx, log, metadata={"step": 1})
    assert p.is_file() and cache.has_batch("b001") and cache.list_batches() == ["b001"]

    loaded = cache.load_batch("b001")
    assert loaded.indices == idx
    assert all(math.isclose(a, b, abs_tol=1e-5) for ra, rb in zip(loaded.logits, log, strict=True) for a, b in zip(ra, rb, strict=True))

    with pytest.raises(FileNotFoundError):
        cache.load_batch("missing")
    p.write_bytes(b"BAD")
    with pytest.raises(ValueError):
        cache.load_batch("b001")


def test_trainer_dry_run_cpt_and_distill(tmp_path: Path) -> None:
    cfg = StrataQConfig()
    cpt_rep = StrataQTrainer(cfg, stage="cpt", output_dir=tmp_path / "cpt").dry_run()
    assert cpt_rep.valid is True
    assert cpt_rep.stage == "cpt"
    assert cpt_rep.trainable_params == 450_931_360
    assert cpt_rep.state_bytes_fp32 == 41_943_040
    assert cpt_rep.frozen_backbone is True

    distill_cfg = TrainConfig(stage="distill", output_dir=tmp_path / "distill")
    dist_rep = StrataQTrainer(cfg, train_config=distill_cfg).dry_run()
    assert dist_rep.stage == "distill" and dist_rep.top_k == 64 and dist_rep.temperature == 1.0

    with pytest.raises(ValueError):
        StrataQTrainer(cfg, stage="rlhf", output_dir=tmp_path / "bad")
    with pytest.raises(FileNotFoundError):
        StrataQTrainer(cfg, stage="cpt", output_dir=tmp_path / "res", resume_from=tmp_path / "missing.safetensors")
