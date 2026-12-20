"""PyTorch & CUDA verification suite for StrataQ Hierarchical L1/L2 Pure-Tensor QSA Page Bank."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from strataq.memory.qsa_l2_page_bank import (  # noqa: E402
    EvolvingConsolidationConfig,
    append_sessions_to_strataq_bank,
    assemble_l1_cache_for_query,
    commit_sessions_to_strataq_bank,
    compact_evolving_clusters_idle,
    rotate_kv_with_rope,
    route_l2_pages_for_query,
)
from strataq.memory.qsa_parametric_cache import (  # noqa: E402
    generate_with_strataq,
    set_qsa_indexer_token_budget,
)
from strataq.memory.strataq_adapter import StrataQAdapterStack  # noqa: E402
from test_strataq_v3_torch import _TinyTokenizer, _build_tiny_qwen4_causal_lm  # noqa: E402


@pytest.mark.torch
def test_rope_unrotate_rerotate_exact_identity() -> None:
    """Verify exact orthogonal RoPE inverse R(-old_pos) and re-rotation R(+new_pos) on Qwen4 partial RoPE."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    rotary_emb = backbone.model.rotary_emb

    torch.manual_seed(11)
    k_orig = torch.randn(1, 2, 24, 32, device=device, dtype=torch.float32)
    pos_old = torch.arange(100, 124, device=device, dtype=torch.long).unsqueeze(0)
    pos_new = torch.arange(40, 64, device=device, dtype=torch.long).unsqueeze(0)

    # Rotate forward to pos_old -> unrotate back to pos=0 -> check exact identity!
    k_at_old = rotate_kv_with_rope(k_orig, rotary_emb, pos_old, inverse=False, unsqueeze_dim=1)
    k_back = rotate_kv_with_rope(k_at_old, rotary_emb, pos_old, inverse=True, unsqueeze_dim=1)
    assert torch.allclose(k_orig, k_back, atol=1e-5, rtol=1e-5)

    # Re-rotate to pos_new and verify exact equivalence with rotating k_orig directly to pos_new!
    k_moved = rotate_kv_with_rope(k_back, rotary_emb, pos_new, inverse=False, unsqueeze_dim=1)
    k_direct = rotate_kv_with_rope(k_orig, rotary_emb, pos_new, inverse=False, unsqueeze_dim=1)
    assert torch.allclose(k_moved, k_direct, atol=1e-5, rtol=1e-5)


@pytest.mark.torch
@pytest.mark.parametrize(
    ("kv_bits", "rope_mode"),
    [(4, "native"), (4, "rerotate"), (2, "rerotate"), (43, "rerotate"), (42, "rerotate")],
)
def test_strataq_l2_page_bank_commit_route_assemble_and_generate(kv_bits: int, rope_mode: str) -> None:
    """End-to-end pure-tensor L2 page bank commit, native emb256 routing, dual-RoPE L1 assembly & gen."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    assert set_qsa_indexer_token_budget(backbone, 4096) == 1
    tok = _TinyTokenizer()

    sessions = [
        f"[Session {i + 1} | 2025-01-{i + 1:02d}]\nUser: Project code {i} uses budget {1000 * (i + 1)} USD and tool Alpha{i}.\n"
        f"Assistant: Recorded project code {i} details clearly."
        for i in range(6)
    ]
    bank, raw_toks, commit_ms = commit_sessions_to_strataq_bank(
        backbone,
        tok,
        sessions,
        input_device=device,
        max_page_tokens=160,
        system_preamble="Answer concisely from memory.",
        force_kv_bits=kv_bits,
        force_rope_mode=rope_mode,
        rolling_window_tokens=384,
    )
    assert len(bank.pages) >= 3
    assert bank.rope_mode == rope_mode
    assert raw_toks > 0 and commit_ms >= 0.0
    assert bank.sys_token_len % 4 == 0
    assert all(p.token_len % 4 == 0 for p in bank.pages)
    assert bank.total_kv_mib() > 0.0
    assert bank.total_routing_mib() > 0.0
    # Zero raw text strings or token IDs stored inside pure-tensor pages
    assert bank.flat_emb_q is not None and bank.emb_page_ids is not None
    for pg in bank.pages:
        assert not hasattr(pg, "text")
        assert not hasattr(pg, "token_ids")
        assert pg.kv_bits == kv_bits
        assert 3 in pg.l1_idx_k_q

    # Route top pages strictly inside a tight L1 budget smaller than total bank tokens
    sel_pids, rstats = route_l2_pages_for_query(
        backbone,
        tok,
        bank,
        "What budget does project code 3 use?",
        input_device=device,
        l1_token_budget=bank.sys_token_len + 360,
    )
    assert len(sel_pids) >= 1
    assert sel_pids == sorted(sel_pids)
    assert rstats["route_ms"] >= 0.0

    # Also verify pure-tensor ordinal date-window routing on explicit range queries
    dw_pids, dw_stats = route_l2_pages_for_query(
        backbone,
        tok,
        bank,
        "List project codes recorded between 2025-01-02 and 2025-01-04 in chronological order.",
        input_device=device,
        l1_token_budget=bank.sys_token_len + 240,
        category_hint="event_ordering",
    )
    assert len(dw_pids) >= 1 and dw_pids == sorted(dw_pids)
    assert dw_stats.get("date_window_pages", 0.0) >= 1.0

    # Assemble clean L1 DynamicCache (Full Verbatim + User-Core Spine) & verify real 4:1 QSA Indexer!
    full_pids = rstats.get("full_page_ids")
    l1_cache, q_pos_cursor = assemble_l1_cache_for_query(
        backbone,
        bank,
        sel_pids,
        device=device,
        dtype=torch.bfloat16,
        high_tier_page_ids=rstats.get("high_tier_pids"),
        full_page_ids=full_pids,
    )
    full_set = set(sel_pids) if full_pids is None else set(full_pids)
    expected_kv_len = bank.sys_token_len + sum(
        (bank.pages[p].token_len if p in full_set else bank.pages[p].core_token_len) for p in sel_pids
    )
    assert expected_kv_len % 4 == 0
    assert int(l1_cache.layers[3].keys.shape[2]) == expected_kv_len
    if rope_mode == "native":
        assert q_pos_cursor == bank.total_committed_tokens
    else:
        assert q_pos_cursor == expected_kv_len
    comp_idx = l1_cache.layers[3].compressed_states.get("indexer")
    assert comp_idx is not None
    assert int(comp_idx.shape[1]) == expected_kv_len // 4
    assert float(comp_idx[:, bank.sys_token_len // 4 :, :].abs().sum().item()) > 0.0

    ans, ttft_ms = generate_with_strataq(
        backbone,
        tok,
        base_cache=l1_cache,
        total_committed_tokens=q_pos_cursor,
        query="What budget does project code 3 use?",
        input_device=device,
        eos_token_ids=[2],
        memory_read=True,
        use_thinking=False,
        max_new_tokens=12,
    )
    assert isinstance(ans, str) and ttft_ms >= 0.0


@pytest.mark.torch
def test_strataq_evolving_lifecycle_stage_a_append_and_stage_b_changelog() -> None:
    """Verify Plan C Stage A anchor thinning, incremental append, Stage B changelog merge, & pure-tensor invariants."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    assert set_qsa_indexer_token_budget(backbone, 4096) == 1
    tok = _TinyTokenizer()

    adapter = StrataQAdapterStack(
        layer_indices=(3,),
        hidden_size=64,
        num_heads=4,
        head_dim=32,
        indexer_q_dim=64,
        readout_rank=16,
        indexer_rank=8,
        salience_hidden=32,
        init_seed=77,
    ).to(device=device, dtype=torch.bfloat16)

    helios_core = (
        "Project Helios distributed search pipeline runs Milvus vector shards with Kafka ingestion workers "
        "and Prometheus latency monitors on cluster Helios-East."
    )
    sessions = [
        f"[Session 1 | 2025-02-01]\nUser: {helios_core} Version 1.0 budget is 12000 USD.\n"
        f"Assistant: Logged Helios Version 1.0 configuration and baseline telemetry parameters carefully.",
        "[Session 2 | 2025-02-03]\nUser: Baking sourdough loaves with rye flour, hydration 78 percent, Dutch oven 245C.\n"
        "Assistant: Noted your bread fermentation schedule and crust baking temperature targets.",
        f"[Session 3 | 2025-02-08]\nUser: {helios_core} Version 2.0 budget is 18000 USD.\n"
        f"Assistant: Logged Helios Version 2.0 configuration and updated telemetry parameters carefully.",
        "[Session 4 | 2025-02-11]\nUser: Observing Jupiter Galilean moons through Dobsonian Newtonian telescope aperture.\n"
        "Assistant: Recorded astronomy eyepiece magnification and planetary viewing logs.",
        f"[Session 5 | 2025-02-16]\nUser: {helios_core} Version 3.0 budget is 24000 USD.\n"
        f"Assistant: Logged Helios Version 3.0 configuration and production telemetry parameters carefully.",
    ]

    ecfg = EvolvingConsolidationConfig(
        lifecycle="evolving",
        stage_a_keep_ratio=0.35,
        stage_a_min_groups=16,
        contextual_sim_threshold=0.65,
        entity_overlap_threshold=0.35,
        min_versions_for_changelog=3,
        max_l2_kv_mib=4096.0,
        changelog_max_new_tokens=16,
        protect_negations=True,
        recent_full_horizon_tokens=0,
    )

    bank, raw_toks, commit_ms = commit_sessions_to_strataq_bank(
        backbone,
        tok,
        sessions,
        input_device=device,
        max_page_tokens=384,
        system_preamble="Answer concisely from memory.",
        rolling_window_tokens=1024,
        adapter=adapter,
        lifecycle="evolving",
        evolving_cfg=ecfg,
    )
    assert raw_toks > 0 and commit_ms >= 0.0
    assert bank.lifecycle == "evolving"
    assert bank.rope_mode == "rerotate"

    # Strict pure-tensor invariant: ZERO raw text or token IDs on any page!
    for pg in bank.pages:
        assert not hasattr(pg, "text")
        assert not hasattr(pg, "token_ids")
        assert pg.group_salience_q is not None
        assert pg.group_salience_q.dtype == torch.uint8
        assert int(pg.group_salience_q.shape[0]) == pg.token_len // 4

    # Stage A must have detected the 3-version Helios cluster, kept latest as HEAD, & thinned 2 older pages!
    stats_a = bank.lifecycle_stats(ecfg)
    assert bank.stage_a_thinned_pages >= 2
    assert bank.stage_a_freed_bytes > 0
    assert stats_a["stage_a_freed_mib"] > 0.0
    assert stats_a["thinned_pages"] >= 2
    assert stats_a["active_clusters"] >= 1
    assert bank.has_pending_stage_b(ecfg) is True

    # Stage B idle-time pure-tensor Changelog Delta Merge
    b_res = compact_evolving_clusters_idle(
        backbone,
        tok,
        bank,
        input_device=device,
        adapter=adapter,
        cfg=ecfg,
        max_clusters_per_step=2,
    )
    assert b_res["clusters_merged"] >= 1
    assert b_res["pages_replaced"] >= 2
    assert b_res["freed_bytes"] > 0
    assert b_res["freed_mib"] > 0.0
    assert bank.stage_b_merges >= 1
    assert bank.stage_b_freed_bytes > 0
    assert bank.has_pending_stage_b(ecfg) is False
    cl_pages = [pg for pg in bank.pages if pg.tier_state == 2]
    assert len(cl_pages) >= 1
    for i, pg in enumerate(bank.pages):
        assert pg.page_idx == i
        assert not hasattr(pg, "text")
        assert not hasattr(pg, "token_ids")
        assert pg.token_len % 4 == 0

    # Incremental append of Version 4 -> Stage A thins previous Version 3 HEAD & updates Changelog pointer!
    v4_session = (
        f"[Session 6 | 2025-02-22]\nUser: {helios_core} Version 4.0 budget is 31000 USD.\n"
        f"Assistant: Logged Helios Version 4.0 configuration and final telemetry parameters carefully."
    )
    prev_thinned = bank.stage_a_thinned_pages
    app_res = append_sessions_to_strataq_bank(
        backbone,
        tok,
        bank,
        [v4_session],
        input_device=device,
        max_page_tokens=384,
        adapter=adapter,
        evolving_cfg=ecfg,
    )
    assert app_res["appended_pages"] >= 1
    assert app_res["appended_tokens"] > 0
    assert bank.stage_a_thinned_pages > prev_thinned
    assert app_res["stage_a"]["freed_bytes"] > 0

    new_head = bank.pages[-1]
    assert new_head.tier_state == 0 and new_head.superseded_by_page == -1 and new_head.topic_cluster_id >= 0
    for cl_pg in [pg for pg in bank.pages if pg.tier_state == 2 and pg.topic_cluster_id == new_head.topic_cluster_id]:
        assert cl_pg.superseded_by_page == new_head.page_idx

    # Route + Changelog co-loading + L1 assembly + zero-leakage generation over evolving bank!
    sel_pids, rstats = route_l2_pages_for_query(
        backbone,
        tok,
        bank,
        "How did Project Helios budget change across versions?",
        input_device=device,
        l1_token_budget=bank.sys_token_len + 640,
    )
    assert len(sel_pids) >= 1 and sel_pids == sorted(sel_pids)
    if new_head.page_idx in sel_pids:
        for cl_pg in bank.pages:
            if cl_pg.tier_state == 2 and cl_pg.topic_cluster_id == new_head.topic_cluster_id:
                assert cl_pg.page_idx in sel_pids

    l1_cache, q_pos = assemble_l1_cache_for_query(
        backbone,
        bank,
        sel_pids,
        device=device,
        dtype=torch.bfloat16,
        full_page_ids=rstats.get("full_page_ids"),
    )
    ans, ttft_ms = generate_with_strataq(
        backbone,
        tok,
        base_cache=l1_cache,
        total_committed_tokens=q_pos,
        query="What is the latest Project Helios budget?",
        input_device=device,
        eos_token_ids=[2],
        adapter=adapter,
        memory_read=True,
        use_thinking=False,
        max_new_tokens=12,
    )
    assert isinstance(ans, str) and ttft_ms >= 0.0


@pytest.mark.torch
def test_generate_batch_with_strataq_matches_sequential_across_unequal_lengths() -> None:
    """Verify batched multi-question decode matches sequential greedy decode with unequal L1 & query lengths."""
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_and_eval_strataq as sq  # noqa: E402

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(108)
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    assert set_qsa_indexer_token_budget(backbone, 4096) == 1
    tok = _TinyTokenizer()

    sessions = [
        f"[Session {i + 1} | 2025-03-{i + 1:02d}]\nUser: System node {i} runs port {8000 + i} on cluster Beta{i}.\n"
        f"Assistant: Stored node {i} port {8000 + i} configuration."
        for i in range(5)
    ]
    bank, _, _ = commit_sessions_to_strataq_bank(
        backbone,
        tok,
        sessions,
        input_device=device,
        max_page_tokens=128,
        force_rope_mode="rerotate",
    )
    q0 = "Which port?"
    q1 = "Which port does system node 3 run on cluster Beta3 right now?"
    pids0, rs0 = route_l2_pages_for_query(
        backbone, tok, bank, q0, input_device=device, l1_token_budget=bank.sys_token_len + 128
    )
    pids1, rs1 = route_l2_pages_for_query(
        backbone, tok, bank, q1, input_device=device, l1_token_budget=bank.sys_token_len + 320
    )
    c0, pos0 = assemble_l1_cache_for_query(
        backbone, bank, pids0, device=device, dtype=torch.bfloat16, full_page_ids=rs0.get("full_page_ids")
    )
    c1, pos1 = assemble_l1_cache_for_query(
        backbone, bank, pids1, device=device, dtype=torch.bfloat16, full_page_ids=rs1.get("full_page_ids")
    )

    seq0, _ = generate_with_strataq(
        backbone,
        tok,
        base_cache=c0,
        total_committed_tokens=pos0,
        query=q0,
        input_device=device,
        eos_token_ids=[999999],
        memory_read=True,
        use_thinking=False,
        max_new_tokens=8,
    )
    seq1, _ = generate_with_strataq(
        backbone,
        tok,
        base_cache=c1,
        total_committed_tokens=pos1,
        query=q1,
        input_device=device,
        eos_token_ids=[999999],
        memory_read=True,
        use_thinking=False,
        max_new_tokens=8,
    )

    batch_outs = sq._generate_batch_with_strataq(
        backbone,
        tok,
        [
            {"base_cache": c0, "total_committed_tokens": pos0, "query": q0, "max_new_tokens": 8, "fork_needed": True},
            {"base_cache": c1, "total_committed_tokens": pos1, "query": q1, "max_new_tokens": 8, "fork_needed": True},
        ],
        input_device=device,
        eos_token_ids=[999999],
        memory_read=True,
        use_thinking=False,
    )
    assert len(batch_outs) == 2
    assert batch_outs[0][0] == seq0
    assert batch_outs[1][0] == seq1


@pytest.mark.torch
def test_strataq_rolling_horizon_protects_recent_and_graduates_smoothly() -> None:
    """Verify recent_full_horizon_tokens protects recent superseded pages and smoothly thins older ones on append."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    backbone = _build_tiny_qwen4_causal_lm(device=device)
    assert set_qsa_indexer_token_budget(backbone, 4096) == 1
    tok = _TinyTokenizer()

    topic_core = (
        "Project Atlas storage engine configures RocksDB compaction threads with NVMe queue depth "
        "and Grafana IOPS alerts on cluster Atlas-North."
    )
    init_sessions = [
        f"[Session 1 | 2025-04-01]\nUser: {topic_core} Revision 1 cache is 16 GiB.\nAssistant: Saved Atlas Revision 1.",
        f"[Session 2 | 2025-04-05]\nUser: {topic_core} Revision 2 cache is 32 GiB.\nAssistant: Saved Atlas Revision 2.",
    ]
    # Huge horizon -> protects ALL initial pages (zero immediate thinning cliff!)
    ecfg_wide = EvolvingConsolidationConfig(
        lifecycle="evolving",
        contextual_sim_threshold=0.65,
        entity_overlap_threshold=0.35,
        recent_full_horizon_tokens=100_000,
    )
    bank, _, _ = commit_sessions_to_strataq_bank(
        backbone,
        tok,
        init_sessions,
        input_device=device,
        max_page_tokens=384,
        lifecycle="evolving",
        evolving_cfg=ecfg_wide,
    )
    assert bank.stage_a_thinned_pages == 0
    assert all(pg.tier_state == 0 for pg in bank.pages)

    # Now append Revision 3 + filler with a 1-page trailing horizon -> Revision 1 smoothly graduates to tier_state=1!
    ecfg_tight = EvolvingConsolidationConfig(
        lifecycle="evolving",
        contextual_sim_threshold=0.65,
        entity_overlap_threshold=0.35,
        recent_full_horizon_tokens=bank.pages[-1].token_len,
    )
    app = append_sessions_to_strataq_bank(
        backbone,
        tok,
        bank,
        [f"[Session 3 | 2025-04-12]\nUser: {topic_core} Revision 3 cache is 64 GiB.\nAssistant: Saved Atlas Revision 3."],
        input_device=device,
        max_page_tokens=384,
        evolving_cfg=ecfg_tight,
    )
    assert app["appended_pages"] >= 1
    assert bank.stage_a_thinned_pages >= 1
    assert bank.pages[0].tier_state == 1
    assert bank.pages[-1].tier_state == 0


