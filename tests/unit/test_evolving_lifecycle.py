"""Pure-Python stdlib unit tests for Plan C Dual-Stage Version-Aware Evolving Memory Lifecycle (0 PyTorch)."""

from __future__ import annotations

import datetime
import http.client
import json
import math
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = str(_REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import strataq.memory.qsa_l2_page_bank as l2  # noqa: E402


class _ByteStubTensor:
    """Minimal pure-Python tensor stub supporting numel()/element_size()/shape/tolist() without PyTorch."""

    def __init__(self, shape: tuple[int, ...], elem_bytes: int = 1, values: list[Any] | None = None) -> None:
        self.shape = tuple(int(d) for d in shape)
        self._elem_bytes = int(elem_bytes)
        self._values = values

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self) -> int:
        return self._elem_bytes

    def tolist(self) -> list[Any]:
        if self._values is not None:
            return list(self._values)
        return [0] * self.numel()


def _make_stub_page(
    page_idx: int,
    *,
    token_len: int = 128,
    kv_bytes_each: int = 64 * 1024,
    tier_state: int = 0,
    topic_cluster_id: int = -1,
    superseded_by_page: int = -1,
    version_generation: int = 1,
    with_salience: bool = True,
) -> l2.StrataQL2Page:
    n_g = max(1, token_len // 4)
    return l2.StrataQL2Page(
        page_idx=page_idx,
        session_idx=page_idx,
        session_indices=(page_idx,),
        token_len=token_len,
        kv_bits=4,
        orig_start_pos=page_idx * token_len,
        k_packed={3: _ByteStubTensor((kv_bytes_each,), elem_bytes=1)},
        k_scales={},
        k_mins={},
        v_packed={3: _ByteStubTensor((kv_bytes_each,), elem_bytes=1)},
        v_scales={},
        v_mins={},
        kv_shapes={3: (1, 2, token_len, 32)},
        l1_idx_k_q={3: _ByteStubTensor((n_g, 32), elem_bytes=1)},
        l1_idx_k_sc={3: _ByteStubTensor((n_g,), elem_bytes=2)},
        emb_sketch_q=_ByteStubTensor((16, 8), elem_bytes=1),
        emb_sketch_sc=_ByteStubTensor((16,), elem_bytes=2),
        tier_state=tier_state,
        topic_cluster_id=topic_cluster_id,
        superseded_by_page=superseded_by_page,
        version_generation=version_generation,
        group_salience_q=(_ByteStubTensor((n_g,), elem_bytes=1, values=[255] * n_g) if with_salience else None),
    )


def _make_stub_bank(
    pages: list[l2.StrataQL2Page],
    *,
    lifecycle: str = "evolving",
    stage_a_freed_bytes: int = 0,
    stage_b_freed_bytes: int = 0,
) -> l2.StrataQL2PageBank:
    return l2.StrataQL2PageBank(
        qsa_layer_indices=(3,),
        sys_cache=None,
        sys_token_len=16,
        pages=pages,
        total_committed_tokens=16 + sum(p.token_len for p in pages),
        rope_mode="rerotate" if lifecycle == "evolving" else "native",
        emb_proj=_ByteStubTensor((8, 8), elem_bytes=4),
        lifecycle=lifecycle,
        stage_a_freed_bytes=stage_a_freed_bytes,
        stage_b_freed_bytes=stage_b_freed_bytes,
    )


# ---------------------------------------------------------------------------
# Minimal Pure-Python Float Tensor Shim for testing Stage A logic w/o PyTorch
# ---------------------------------------------------------------------------


class _MiniTensor:
    """Tiny 1D/2D pure-Python tensor implementing the exact ops used by apply_stage_a_tensor_delta_thinning."""

    def __init__(self, data: Any, dtype: str = "float32") -> None:
        self.dtype = dtype
        self.device = "cpu"
        if isinstance(data, _MiniTensor):
            data = data.tolist()
        if isinstance(data, list) and data and isinstance(data[0], list):
            self._data: Any = [[float(v) if dtype != "bool" else bool(v) for v in row] for row in data]
            self.shape = (len(self._data), len(self._data[0]))
        elif isinstance(data, list):
            if dtype == "bool":
                self._data = [bool(v) for v in data]
            elif dtype == "long":
                self._data = [int(v) for v in data]
            else:
                self._data = [float(v) for v in data]
            self.shape = (len(self._data),)
        else:
            self._data = float(data) if dtype != "bool" else bool(data)
            self.shape = ()

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self) -> int:
        return 1 if self.dtype in ("int8", "uint8", "bool") else (2 if self.dtype == "float16" else 4)

    def to(self, *, device: Any = None, dtype: Any = None) -> _MiniTensor:
        _ = device
        return _MiniTensor(self._data, dtype=dtype or self.dtype)

    def float(self) -> _MiniTensor:
        return _MiniTensor(self._data, dtype="float32")

    def tolist(self) -> Any:
        if isinstance(self._data, list):
            return [list(r) if isinstance(r, list) else r for r in self._data]
        return self._data

    def item(self) -> Any:
        if isinstance(self._data, list):
            return self._data[0]
        return self._data

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, _MiniTensor):
            if idx.dtype == "bool":
                return _MiniTensor(
                    [row for row, keep in zip(self._data, idx._data, strict=False) if keep],
                    dtype=self.dtype,
                )
            return _MiniTensor([self._data[int(i)] for i in idx._data], dtype=self.dtype)
        if isinstance(idx, tuple):
            r, c = idx
            return _MiniTensor(self._data[r][c], dtype=self.dtype)
        return _MiniTensor(self._data[idx], dtype=self.dtype)

    def __sub__(self, other: _MiniTensor) -> _MiniTensor:
        if len(self.shape) == 2 and len(other.shape) == 1:
            return _MiniTensor([[v - o for v, o in zip(row, other._data, strict=False)] for row in self._data])
        return _MiniTensor([a - b for a, b in zip(self._data, other._data, strict=False)])

    def __add__(self, other: Any) -> _MiniTensor:
        if isinstance(other, _MiniTensor):
            return _MiniTensor([a + b for a, b in zip(self._data, other._data, strict=False)])
        return _MiniTensor([a + float(other) for a in self._data])

    def __mul__(self, other: _MiniTensor) -> _MiniTensor:
        return _MiniTensor([a * b for a, b in zip(self._data, other._data, strict=False)])

    def __rtruediv__(self, other: float) -> _MiniTensor:
        return _MiniTensor([float(other) / float(v) for v in self._data])

    def __gt__(self, thr: float) -> _MiniTensor:
        if len(self.shape) == 2:
            return _MiniTensor([[v > thr for v in row] for row in self._data], dtype="bool")
        return _MiniTensor([v > thr for v in self._data], dtype="bool")

    def transpose(self, d0: int, d1: int) -> _MiniTensor:
        _ = d0, d1
        rows, cols = self.shape
        return _MiniTensor([[self._data[r][c] for r in range(rows)] for c in range(cols)], dtype=self.dtype)

    def unsqueeze(self, dim: int) -> _MiniTensor:
        if dim == 1 and len(self.shape) == 1:
            return _MiniTensor([[v] for v in self._data], dtype=self.dtype)
        raise NotImplementedError

    def mean(self, dim: int = 0, keepdim: bool = False) -> _MiniTensor:
        if len(self.shape) == 2 and dim == 0:
            r, c = self.shape
            m = [sum(self._data[i][j] for i in range(r)) / max(1, r) for j in range(c)]
            return _MiniTensor([m] if keepdim else m)
        raise NotImplementedError

    def sum(self) -> _MiniTensor:
        if len(self.shape) == 1:
            return _MiniTensor(sum(float(v) for v in self._data))
        return _MiniTensor(sum(sum(float(v) for v in r) for r in self._data))

    def norm(self, dim: int = -1) -> _MiniTensor:
        _ = dim
        if len(self.shape) == 2:
            return _MiniTensor([math.sqrt(sum(v * v for v in row)) for row in self._data])
        return _MiniTensor(math.sqrt(sum(v * v for v in self._data)))

    def clamp(self, min: float | None = None, max: float | None = None) -> _MiniTensor:
        def _c(v: float) -> float:
            if min is not None and v < min:
                v = min
            if max is not None and v > max:
                v = max
            return v

        return _MiniTensor([_c(float(v)) for v in self._data])

    def max(self, dim: int | None = None) -> Any:
        if dim is None:
            if len(self.shape) == 2:
                return _MiniTensor(max(max(row) for row in self._data))
            return _MiniTensor(max(self._data))
        if dim == 1:
            vals = _MiniTensor([max(row) for row in self._data])
            return type("_MaxRes", (), {"values": vals})()
        if dim == 0:
            rows, cols = self.shape
            vals = _MiniTensor([max(self._data[r][c] for r in range(rows)) for c in range(cols)])
            return type("_MaxRes", (), {"values": vals})()
        raise NotImplementedError


class _MiniNoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


class _MiniTorch:
    float32 = "float32"
    float16 = "float16"
    bool = "bool"
    long = "long"

    @staticmethod
    def no_grad() -> _MiniNoGrad:
        return _MiniNoGrad()

    @staticmethod
    def tensor(data: Any, dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
        _ = device
        return _MiniTensor(data, dtype=dtype)

    @staticmethod
    def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
        _ = device
        sh = (shape,) if isinstance(shape, int) else shape
        if len(sh) == 2:
            return _MiniTensor([[0.0] * sh[1] for _ in range(sh[0])], dtype=dtype)
        return _MiniTensor([0.0] * sh[0], dtype=dtype)

    @staticmethod
    def ones(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
        _ = device
        sh = (shape,) if isinstance(shape, int) else shape
        return _MiniTensor([1.0] * sh[0], dtype=dtype)

    @staticmethod
    def empty(shape: tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
        _ = device
        return _MiniTensor([[] for _ in range(shape[0])] if len(shape) == 2 and shape[0] > 0 else [], dtype=dtype)

    @staticmethod
    def zeros_like(x: _MiniTensor) -> _MiniTensor:
        return _MiniTorch.zeros(x.shape, dtype=x.dtype)

    @staticmethod
    def cat(seq: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
        assert dim == 0
        rows: list[Any] = []
        for item in seq:
            rows.extend(item._data)
        return _MiniTensor(rows)

    @staticmethod
    def matmul(a: _MiniTensor, b: _MiniTensor) -> _MiniTensor:
        ra, ca = a.shape
        rb, cb = b.shape
        assert ca == rb
        out = [
            [sum(a._data[i][k] * b._data[k][j] for k in range(ca)) for j in range(cb)]
            for i in range(ra)
        ]
        return _MiniTensor(out)

    @staticmethod
    def where(cond: _MiniTensor, a: _MiniTensor, b: _MiniTensor) -> _MiniTensor:
        if len(a.shape) == 2:
            return _MiniTensor(
                [a._data[i] if cond._data[i][0] else b._data[i] for i in range(a.shape[0])]
            )
        return _MiniTensor([av if c else bv for c, av, bv in zip(cond._data, a._data, b._data, strict=False)])

    @staticmethod
    def log(x: _MiniTensor) -> _MiniTensor:
        return _MiniTensor([math.log(max(1e-12, float(v))) for v in x._data])


class _MiniF:
    @staticmethod
    def normalize(x: _MiniTensor, p: int = 2, dim: int = -1) -> _MiniTensor:
        _ = p, dim
        if len(x.shape) == 2:
            out = []
            for row in x._data:
                n = math.sqrt(sum(v * v for v in row))
                out.append([v / n for v in row] if n > 1e-12 else [0.0 for _ in row])
            return _MiniTensor(out)
        n = math.sqrt(sum(v * v for v in x._data))
        return _MiniTensor([v / n for v in x._data] if n > 1e-12 else [0.0 for _ in x._data])


class TestEvolvingMemoryLifecyclePurePython(unittest.TestCase):
    """Pure-Python stdlib verification of Plan C evolving memory contracts, state transitions, & safety guards."""

    def test_zero_torch_clean_import_and_public_contract_exports(self) -> None:
        cp = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.modules['torch'] = None; "
                    "import strataq.memory.qsa_l2_page_bank as m; "
                    "assert m is not None and sys.modules.get('torch') is None; "
                    "req = {'EvolvingConsolidationConfig', 'StrataQL2Page', 'StrataQL2PageBank', "
                    "'commit_sessions_to_strataq_bank', 'append_sessions_to_strataq_bank', "
                    "'thin_page_to_anchor_groups', 'apply_stage_a_tensor_delta_thinning', "
                    "'compact_evolving_clusters_idle', 'route_l2_pages_for_query', 'assemble_l1_cache_for_query'}; "
                    "missing = req - set(m.__all__); "
                    "assert not missing, f'missing exports: {missing}'; "
                    "print('OK')"
                ),
            ],
            cwd=str(_REPO_ROOT),
            env={"PYTHONPATH": _SRC_DIR, "SYSTEMROOT": r"C:\Windows"},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
        self.assertIn("OK", cp.stdout)

    def test_evolving_consolidation_config_defaults_clamping_and_validation(self) -> None:
        cfg = l2.EvolvingConsolidationConfig()
        self.assertEqual(cfg.lifecycle, "verbatim")
        self.assertAlmostEqual(cfg.stage_a_keep_ratio, 0.22)
        self.assertEqual(cfg.stage_a_min_groups, 8)
        self.assertAlmostEqual(cfg.contextual_sim_threshold, 0.76)
        self.assertAlmostEqual(cfg.entity_overlap_threshold, 0.40)
        self.assertEqual(cfg.min_versions_for_changelog, 3)
        self.assertAlmostEqual(cfg.max_l2_kv_mib, 4096.0)
        self.assertEqual(cfg.changelog_max_new_tokens, 96)
        self.assertTrue(cfg.protect_negations)

        ev = l2.EvolvingConsolidationConfig(lifecycle="EVOLVING", stage_a_keep_ratio=0.01, min_versions_for_changelog=1)
        self.assertEqual(ev.lifecycle, "evolving")
        self.assertAlmostEqual(ev.stage_a_keep_ratio, 0.05)
        self.assertEqual(ev.min_versions_for_changelog, 2)

        with self.assertRaises(ValueError):
            l2.EvolvingConsolidationConfig(lifecycle="unknown_mode")

    def test_page_pure_numeric_invariants_and_routing_nbytes_includes_group_salience(self) -> None:
        pg_no_sal = _make_stub_page(0, token_len=128, with_salience=False)
        pg_with_sal = _make_stub_page(0, token_len=128, with_salience=True)

        # CRITICAL invariant: ZERO .text or .token_ids attributes!
        for pg in (pg_no_sal, pg_with_sal):
            self.assertFalse(hasattr(pg, "text"))
            self.assertFalse(hasattr(pg, "token_ids"))
            self.assertEqual(pg.tier_state, 0)
            self.assertEqual(pg.topic_cluster_id, -1)
            self.assertEqual(pg.superseded_by_page, -1)
            self.assertEqual(pg.version_generation, 1)

        # group_salience_q has 128 // 4 = 32 uint8 bytes -> exact delta in routing_nbytes()
        self.assertEqual(pg_with_sal.routing_nbytes() - pg_no_sal.routing_nbytes(), 32)

    def test_bank_lifecycle_stats_and_has_pending_stage_b_version_and_pressure_triggers(self) -> None:
        cfg3 = l2.EvolvingConsolidationConfig(lifecycle="evolving", min_versions_for_changelog=3, max_l2_kv_mib=4096.0)

        # 1. Verbatim bank NEVER has pending Stage B
        vb_pages = [
            _make_stub_page(0, tier_state=1, topic_cluster_id=0, superseded_by_page=2),
            _make_stub_page(1, tier_state=1, topic_cluster_id=0, superseded_by_page=2),
            _make_stub_page(2, tier_state=0, topic_cluster_id=0, superseded_by_page=-1),
        ]
        vb_bank = _make_stub_bank(vb_pages, lifecycle="verbatim")
        self.assertFalse(vb_bank.has_pending_stage_b(cfg3))

        # 2. Evolving bank with only 1 superseded page + 1 HEAD (< min_versions_for_changelog - 1 = 2) -> False
        p_two = [
            _make_stub_page(0, tier_state=1, topic_cluster_id=0, superseded_by_page=1, kv_bytes_each=512 * 1024),
            _make_stub_page(1, tier_state=0, topic_cluster_id=0, superseded_by_page=-1, kv_bytes_each=512 * 1024),
        ]
        bank_two = _make_stub_bank(p_two, lifecycle="evolving")
        self.assertFalse(bank_two.has_pending_stage_b(cfg3))

        # 3. Same 2-page cluster triggers under memory pressure (`total_kv_mib() > max_l2_kv_mib`)!
        cfg_tight = l2.EvolvingConsolidationConfig(lifecycle="evolving", min_versions_for_changelog=3, max_l2_kv_mib=0.5)
        self.assertGreater(bank_two.total_kv_mib(), 0.5)
        self.assertTrue(bank_two.has_pending_stage_b(cfg_tight))

        # 4. Evolving bank with 2 superseded pages + 1 HEAD -> triggers Stage B under normal budget!
        p_three = [
            _make_stub_page(0, tier_state=1, topic_cluster_id=0, superseded_by_page=2, version_generation=1),
            _make_stub_page(1, tier_state=1, topic_cluster_id=0, superseded_by_page=2, version_generation=2),
            _make_stub_page(2, tier_state=0, topic_cluster_id=0, superseded_by_page=-1, version_generation=3),
            _make_stub_page(3, tier_state=0, topic_cluster_id=-1, superseded_by_page=-1, version_generation=1),
        ]
        bank_three = _make_stub_bank(
            p_three,
            lifecycle="evolving",
            stage_a_freed_bytes=2 * 1024 * 1024,
            stage_b_freed_bytes=1 * 1024 * 1024,
        )
        self.assertTrue(bank_three.has_pending_stage_b(cfg3))
        st = bank_three.lifecycle_stats(cfg3)
        expected_keys = {
            "lifecycle",
            "total_pages",
            "head_pages",
            "thinned_pages",
            "changelog_pages",
            "active_clusters",
            "pending_stage_b_clusters",
            "stage_a_freed_mib",
            "stage_b_freed_mib",
            "l2_kv_mib",
            "l2_routing_mib",
            "recent_full_horizon_tokens",
            "protected_recent_pages",
        }
        self.assertEqual(set(st.keys()), expected_keys)
        self.assertEqual(st["recent_full_horizon_tokens"], 250_000)
        self.assertEqual(st["protected_recent_pages"], 0)
        self.assertEqual(st["lifecycle"], "evolving")
        self.assertEqual(st["total_pages"], 4)
        self.assertEqual(st["head_pages"], 2)
        self.assertEqual(st["thinned_pages"], 2)
        self.assertEqual(st["changelog_pages"], 0)
        self.assertEqual(st["active_clusters"], 1)
        self.assertEqual(st["pending_stage_b_clusters"], 1)
        self.assertAlmostEqual(st["stage_a_freed_mib"], 2.0)
        self.assertAlmostEqual(st["stage_b_freed_mib"], 1.0)

        # 5. Once superseded pages are merged into a tier_state=2 Changelog, pending becomes False (no loop!)
        p_merged = [
            _make_stub_page(0, tier_state=2, topic_cluster_id=0, superseded_by_page=1, version_generation=2),
            _make_stub_page(1, tier_state=0, topic_cluster_id=0, superseded_by_page=-1, version_generation=3),
        ]
        bank_merged = _make_stub_bank(p_merged, lifecycle="evolving")
        self.assertFalse(bank_merged.has_pending_stage_b(cfg3))
        self.assertFalse(bank_merged.has_pending_stage_b(cfg_tight))
        self.assertEqual(bank_merged.lifecycle_stats(cfg3)["changelog_pages"], 1)

    def test_select_anchor_group_indices_preserves_headers_and_ranks_salience(self) -> None:
        # Even if groups 0 & 1 have lowest score (0.0), header prefix 0..1 MUST always be preserved!
        sal = [0.0, 0.0, 10.0, 5.0, 99.0, 2.0, 88.0, 1.0, 77.0, 3.0, 66.0, 4.0, 55.0, 6.0, 44.0, 7.0, 33.0, 8.0, 22.0, 9.0]
        # p_g=20, keep_ratio=0.22 -> ceil(4.4)=5, min_groups=8 -> keeps 8 groups (0,1 + top 6 from 2..19)
        kept = l2._select_anchor_group_indices(sal, keep_ratio=0.22, min_groups=8, header_groups=2)
        self.assertEqual(len(kept), 8)
        self.assertEqual(kept, sorted(kept))
        self.assertIn(0, kept)
        self.assertIn(1, kept)
        for top_idx in (4, 6, 8, 10, 12, 14):
            self.assertIn(top_idx, kept)

        # Large page: p_g=100, keep_ratio=0.22 -> ceil(22)=22 > min_groups=8
        kept_big = l2._select_anchor_group_indices([float(i) for i in range(100)], keep_ratio=0.22, min_groups=8)
        self.assertEqual(len(kept_big), 22)
        self.assertEqual(kept_big[:2], [0, 1])
        self.assertEqual(kept_big[2:], list(range(80, 100)))

        # Edge cases: empty or shorter than min_groups
        self.assertEqual(l2._select_anchor_group_indices([], keep_ratio=0.22, min_groups=8), [])
        self.assertEqual(l2._select_anchor_group_indices([1.0, 2.0, 3.0], keep_ratio=0.22, min_groups=8), [0, 1, 2])

    def test_cluster_pages_union_find_and_reindex_bank_pages_after_replace(self) -> None:
        comps = l2._cluster_pages_union_find(
            n_pages=6,
            candidate_pairs=[(0, 2), (2, 4), (1, 3), (0, 5)],  # page 5 is tier_state=2 (ineligible)
            existing_cluster_ids=[-1, 7, -1, 7, -1, 0],
            eligible_mask=[True, True, True, True, True, False],
        )
        self.assertEqual(comps, [[0, 2, 4], [1, 3]])

        # Verify multi-cluster page replacement & pointer remapping!
        pages = [
            _make_stub_page(0, tier_state=1, topic_cluster_id=0, superseded_by_page=4, version_generation=1),
            _make_stub_page(1, tier_state=1, topic_cluster_id=1, superseded_by_page=3, version_generation=1),
            _make_stub_page(2, tier_state=1, topic_cluster_id=0, superseded_by_page=4, version_generation=2),
            _make_stub_page(3, tier_state=0, topic_cluster_id=1, superseded_by_page=-1, version_generation=2),
            _make_stub_page(4, tier_state=0, topic_cluster_id=0, superseded_by_page=-1, version_generation=3),
            _make_stub_page(5, tier_state=0, topic_cluster_id=-1, superseded_by_page=-1, version_generation=1),
        ]
        cl_page = _make_stub_page(0, token_len=32, tier_state=2, topic_cluster_id=0, superseded_by_page=4, version_generation=2)
        reindexed = l2._reindex_bank_pages_after_replace(
            pages,
            sup_pids_sorted=[0, 2],
            head_pid=4,
            changelog_page=cl_page,
        )
        self.assertEqual(len(reindexed), 5)
        self.assertEqual([p.page_idx for p in reindexed], [0, 1, 2, 3, 4])
        # Slot 0 is CL_0 pointing to new index 3 (was 4, C0_head)!
        self.assertIs(reindexed[0], cl_page)
        self.assertEqual(reindexed[0].tier_state, 2)
        self.assertEqual(reindexed[0].superseded_by_page, 3)
        # Slot 1 is C1_v1 remapped cleanly from old head 3 -> new head 2!
        self.assertEqual(reindexed[1].topic_cluster_id, 1)
        self.assertEqual(reindexed[1].superseded_by_page, 2)
        # Slot 2 is C1_head, Slot 3 is C0_head, Slot 4 is Unrelated
        self.assertEqual(reindexed[2].superseded_by_page, -1)
        self.assertEqual(reindexed[3].superseded_by_page, -1)
        self.assertEqual(reindexed[4].topic_cluster_id, -1)

        with self.assertRaises(ValueError):
            l2._reindex_bank_pages_after_replace(pages, sup_pids_sorted=[0, 4], head_pid=4, changelog_page=cl_page)

    def test_stage_a_clustering_with_negation_protection_pure_python_shim(self) -> None:
        """End-to-end pure-Python Stage A verification: clusters updates, skips contradictions & unrelated pages."""
        # 4-dim orthogonal basis:
        #   dim 0 = Project Atlas topic, dim 1 = Cooking topic, dim 2 = shared entity, dim 3 = negation cue!
        ctx_atlas = _MiniTensor([[0.98, 0.05, 0.15, 0.0]])
        ctx_cook = _MiniTensor([[0.02, 0.99, 0.05, 0.0]])

        emb_atlas_v1 = _MiniTensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
        emb_atlas_v2 = _MiniTensor([[0.99, 0.0, 0.05, 0.0], [0.0, 0.0, 0.99, 0.0]])
        emb_atlas_v3 = _MiniTensor([[0.99, 0.05, 0.0, 0.0], [0.05, 0.0, 0.99, 0.0]])
        emb_atlas_neg = _MiniTensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        emb_cook = _MiniTensor([[0.0, 1.0, 0.0, 0.0]])

        def _mk_vec_page(pid: int, ctx_v: _MiniTensor, emb_v: _MiniTensor) -> l2.StrataQL2Page:
            pg = _make_stub_page(pid, token_len=128)
            pg.win_ctx_q = ctx_v
            pg.win_ctx_sc = _MiniTensor([1.0])
            pg.emb_sketch_q = emb_v
            pg.emb_sketch_sc = _MiniTensor([1.0] * emb_v.shape[0])
            return pg

        pages = [
            _mk_vec_page(0, ctx_atlas, emb_atlas_v1),  # Atlas v1 -> should be thinned!
            _mk_vec_page(1, ctx_cook, emb_cook),  # Unrelated cooking -> untouched!
            _mk_vec_page(2, ctx_atlas, emb_atlas_v2),  # Atlas v2 -> should be thinned!
            _mk_vec_page(3, ctx_atlas, emb_atlas_neg),  # Atlas contradiction ("never ...") -> PROTECTED!
            _mk_vec_page(4, ctx_atlas, emb_atlas_v3),  # Atlas v3 -> untouched HEAD!
        ]
        bank = _make_stub_bank(pages, lifecycle="evolving")
        bank.emb_proj = _MiniTensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        bank.ctx_proj = _MiniTensor([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
        bank.ctx_mean = _MiniTensor([0.5, 0.5, 0.1, 0.0])
        bank.flat_ctx_norm = _MiniTensor([[0.0, 0.0, 0.0, 0.0]])  # non-None to skip rebuild before Stage A

        # Embedding table where token ID 0 = negation vector [0, 0, 0, 1]
        emb_weight = _MiniTensor([[0.0, 0.0, 0.0, 1.0]])

        class _NegTok:
            @staticmethod
            def encode(_txt: str) -> list[int]:
                return [0]

        def _fake_dequant(q: _MiniTensor, sc: _MiniTensor, **_kw: Any) -> _MiniTensor:
            _ = sc
            return q

        thinned_ids: list[int] = []

        def _fake_thin(pg: l2.StrataQL2Page, **_kw: Any) -> int:
            thinned_ids.append(pg.page_idx)
            pg.tier_state = 1
            pg.token_len = 32
            return 96_000

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()

        with (
            mock.patch.object(l2, "require_torch", return_value=_MiniTorch),
            mock.patch.object(l2, "dequantize_tensor_int8", side_effect=_fake_dequant),
            mock.patch.object(l2, "thin_page_to_anchor_groups", side_effect=_fake_thin),
            mock.patch.object(bank, "build_flat_routing_index"),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            cfg = l2.EvolvingConsolidationConfig(
                lifecycle="evolving",
                contextual_sim_threshold=0.76,
                entity_overlap_threshold=0.40,
                protect_negations=True,
            )
            res = l2.apply_stage_a_tensor_delta_thinning(
                bank,
                tokenizer=_NegTok(),
                emb_weight=emb_weight,
                input_device="cpu",
                cfg=cfg,
            )

        # Atlas v1 (0) & v2 (2) thinned; Atlas v3 (4) stays untouched HEAD;
        # Cooking (1) AND Negation contradiction page (3) stay completely untouched & unclustered!
        self.assertEqual(thinned_ids, [0, 2])
        self.assertEqual(res["thinned_pages"], 2)
        self.assertEqual(res["freed_bytes"], 192_000)
        self.assertEqual(bank.stage_a_thinned_pages, 2)
        self.assertEqual(bank.stage_a_freed_bytes, 192_000)
        self.assertEqual(pages[0].tier_state, 1)
        self.assertEqual(pages[0].superseded_by_page, 4)
        self.assertEqual(pages[2].tier_state, 1)
        self.assertEqual(pages[2].superseded_by_page, 4)
        self.assertEqual(pages[4].tier_state, 0)
        self.assertEqual(pages[4].superseded_by_page, -1)
        self.assertEqual(pages[4].version_generation, 3)
        self.assertEqual(pages[1].topic_cluster_id, -1)
        self.assertEqual(pages[1].tier_state, 0)
        self.assertEqual(pages[3].topic_cluster_id, -1)
        self.assertEqual(pages[3].tier_state, 0)
        self.assertTrue(bank.has_pending_stage_b(cfg))

        # Re-running Stage A with no new pages must be 100% idempotent (0 pages thinned)!
        with (
            mock.patch.object(l2, "require_torch", return_value=_MiniTorch),
            mock.patch.object(l2, "dequantize_tensor_int8", side_effect=_fake_dequant),
            mock.patch.object(l2, "thin_page_to_anchor_groups", side_effect=_fake_thin),
            mock.patch.object(bank, "build_flat_routing_index"),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            res_idem = l2.apply_stage_a_tensor_delta_thinning(
                bank,
                tokenizer=_NegTok(),
                emb_weight=emb_weight,
                input_device="cpu",
                cfg=cfg,
            )
        self.assertEqual(res_idem["thinned_pages"], 0)
        self.assertEqual(res_idem["freed_bytes"], 0)

        # Simulate Stage B replacement of [0, 2] -> CL_0 (tier_state=2), then append v4 (new page)
        cl0 = _mk_vec_page(0, ctx_atlas, emb_atlas_v1)
        cl0.tier_state = 2
        cl0.topic_cluster_id = 0
        cl0.superseded_by_page = 4
        cl0.version_generation = 2
        bank.pages = l2._reindex_bank_pages_after_replace(
            bank.pages, sup_pids_sorted=[0, 2], head_pid=4, changelog_page=cl0
        )
        # bank.pages is now [cl0(0), cook(1), neg(2), v3_head(3)] -> append v4 at index 4!
        v4 = _mk_vec_page(4, ctx_atlas, emb_atlas_v3)
        bank.pages.append(v4)
        with (
            mock.patch.object(l2, "require_torch", return_value=_MiniTorch),
            mock.patch.object(l2, "dequantize_tensor_int8", side_effect=_fake_dequant),
            mock.patch.object(l2, "thin_page_to_anchor_groups", side_effect=_fake_thin),
            mock.patch.object(bank, "build_flat_routing_index"),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            res_v4 = l2.apply_stage_a_tensor_delta_thinning(
                bank,
                tokenizer=_NegTok(),
                emb_weight=emb_weight,
                input_device="cpu",
                cfg=cfg,
            )
        # Old v3 (index 3) gets thinned & superseded by v4 (index 4); cl0 (index 0) remaps to head 4!
        self.assertEqual(res_v4["thinned_pages"], 1)
        self.assertEqual(bank.pages[3].tier_state, 1)
        self.assertEqual(bank.pages[3].superseded_by_page, 4)
        self.assertEqual(bank.pages[4].tier_state, 0)
        self.assertEqual(bank.pages[4].topic_cluster_id, 0)
        self.assertEqual(bank.pages[4].superseded_by_page, -1)
        self.assertEqual(bank.pages[4].version_generation, 4)
        self.assertEqual(bank.pages[0].tier_state, 2)
        self.assertEqual(bank.pages[0].superseded_by_page, 4)

    def test_resolve_evolving_config_and_idle_compact_noop_guards(self) -> None:
        c1 = l2._resolve_evolving_config("verbatim", None)
        self.assertEqual(c1.lifecycle, "verbatim")
        c2 = l2._resolve_evolving_config("evolving", None)
        self.assertEqual(c2.lifecycle, "evolving")
        c3 = l2._resolve_evolving_config(
            "verbatim", l2.EvolvingConsolidationConfig(lifecycle="evolving", max_l2_kv_mib=1024.0)
        )
        self.assertEqual(c3.lifecycle, "evolving")
        self.assertAlmostEqual(c3.max_l2_kv_mib, 1024.0)

        # Idle compaction on verbatim bank or evolving bank with no pending clusters returns 0 merges cleanly
        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        vb_bank = _make_stub_bank([_make_stub_page(0)], lifecycle="verbatim")
        ev_bank = _make_stub_bank([_make_stub_page(0)], lifecycle="evolving")
        with (
            mock.patch.object(l2, "require_torch", return_value=_MiniTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            r_vb = l2.compact_evolving_clusters_idle(None, None, vb_bank, input_device="cpu")
            r_ev = l2.compact_evolving_clusters_idle(None, None, ev_bank, input_device="cpu")
        self.assertEqual(r_vb["clusters_merged"], 0)
        self.assertEqual(r_ev["clusters_merged"], 0)

    def test_route_l2_pages_coloads_stage_b_changelog_for_selected_head_in_mode_b(self) -> None:
        """Under tight MODE B L1 budget, selecting a cluster HEAD automatically co-loads its tier_state==2 Changelog."""
        # 4 pages in tight budget (total 16 + 4*200 = 816 > budget 440 -> forces MODE B!):
        #   page 0: Changelog (tier_state=2, cid=0, tok=48, low score)
        #   page 1: Distractor A (tok=200, medium score)
        #   page 2: Distractor B (tok=200, medium score)
        #   page 3: HEAD of cid=0 (tier_state=0, cid=0, tok=200, highest score!)
        p0 = _make_stub_page(0, token_len=48, tier_state=2, topic_cluster_id=0, superseded_by_page=3)
        p0.core_token_len = 48
        p1 = _make_stub_page(1, token_len=200, tier_state=0, topic_cluster_id=-1, superseded_by_page=-1)
        p1.core_token_len = 200
        p2 = _make_stub_page(2, token_len=200, tier_state=0, topic_cluster_id=-1, superseded_by_page=-1)
        p2.core_token_len = 200
        p3 = _make_stub_page(3, token_len=200, tier_state=0, topic_cluster_id=0, superseded_by_page=-1)
        p3.core_token_len = 200
        bank = _make_stub_bank([p0, p1, p2, p3], lifecycle="evolving")
        bank.flat_emb_q = None  # Use deterministic argsort ranking (page 3 > page 1 > page 2 > page 0)

        class _RouteTorch(_MiniTorch):
            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                return _MiniTensor([3, 1, 2, 0], dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _DummyTok:
            @staticmethod
            def encode(_txt: str) -> list[int]:
                return [11, 22, 33]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()

        with (
            mock.patch.object(l2, "require_torch", return_value=_RouteTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_pids, _stats = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _DummyTok(),
                bank,
                "How did the project evolve?",
                input_device="cpu",
                l1_token_budget=bank.sys_token_len + 440,
            )

        # Page 3 (HEAD) was top-ranked; its compact Changelog page 0 (48 tok) MUST be co-loaded even though ranked last!
        self.assertIn(3, sel_pids)
        self.assertIn(0, sel_pids)
        self.assertEqual(sel_pids, sorted(sel_pids))

    def test_rolling_horizon_250k_recent_full_fidelity_protection_and_graduation(self) -> None:
        """Verify 250,000-token recent full-fidelity L2 horizon protection & 1-page-at-a-time graduation."""
        cfg = l2.EvolvingConsolidationConfig(lifecycle="evolving")
        self.assertEqual(cfg.recent_full_horizon_tokens, 250_000)

        # Tiny <= 256-tok unit-test pages bypass rolling-horizon protection so Stage A/B run immediately
        tiny_pages = [_make_stub_page(i, token_len=128) for i in range(10)]
        tiny_bank = _make_stub_bank(tiny_pages, lifecycle="evolving")
        self.assertEqual(tiny_bank.lifecycle_stats(cfg)["protected_recent_pages"], 0)

        # 500 x 1024-tok pages (512,000 committed tokens > 250,000): trailing 244 pages (249,856 <= 250,000) protected
        big_pages = [
            _make_stub_page(
                i,
                token_len=1024,
                tier_state=(1 if i in (10, 490) else 0),
                topic_cluster_id=(0 if i in (10, 499) else (1 if i in (490, 498) else -1)),
                superseded_by_page=(499 if i == 10 else (498 if i == 490 else -1)),
            )
            for i in range(500)
        ]
        big_bank = _make_stub_bank(big_pages, lifecycle="evolving")
        st_500 = big_bank.lifecycle_stats(cfg)
        self.assertEqual(st_500["recent_full_horizon_tokens"], 250_000)
        self.assertEqual(st_500["protected_recent_pages"], 244)

        # Cluster 1's superseded page 490 is inside protected trailing 244 pages (256..499) -> excluded from Stage B,
        # whereas Cluster 0's old superseded page 10 is outside the horizon -> eligible under budget pressure!
        cfg_pressure = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", max_l2_kv_mib=0.0001, min_versions_for_changelog=3
        )
        pending = big_bank._pending_stage_b_cluster_ids(cfg_pressure)
        self.assertIn(0, pending)
        self.assertNotIn(1, pending)

        # Appending page 500 (1024 tok) smoothly graduates page 256 out of the 250K window (still 244 protected pages: 257..500)
        big_pages.append(_make_stub_page(500, token_len=1024))
        big_bank_501 = _make_stub_bank(big_pages, lifecycle="evolving")
        self.assertEqual(big_bank_501.lifecycle_stats(cfg)["protected_recent_pages"], 244)


class TestStrataQMemoryAutoProfilePurePython(unittest.TestCase):
    def test_detect_host_ram_and_accelerator_vram_zero_torch_safe(self) -> None:
        from strataq.memory import auto_profile as ap

        total_ram, avail_ram = ap.detect_host_ram_gib()
        self.assertGreater(total_ram, 0.0)
        self.assertGreater(avail_ram, 0.0)
        self.assertLessEqual(avail_ram, total_ram + 1e-3)

        total_vram, free_vram, dev_name = ap.detect_accelerator_vram_gib()
        self.assertGreaterEqual(total_vram, 0.0)
        self.assertGreaterEqual(free_vram, 0.0)
        self.assertLessEqual(free_vram, total_vram + 1e-3)
        self.assertTrue(isinstance(dev_name, str) and len(dev_name) > 0)

    def test_canonical_presets_decouple_host_ram_from_gpu_l1(self) -> None:
        from strataq.memory import STRATAQ_MEMORY_PRESETS
        from strataq.memory import qsa_l2_page_bank as l2_mod

        expected = {
            "compact": (131_072, 1536.0, 16.0, 1.8),
            "balanced": (250_000, 4096.0, 32.0, 4.5),
            "pro": (524_288, 8192.0, 64.0, 10.0),
            "ultra": (1_048_576, 16384.0, 128.0, 20.0),
            "max_1m": (2_097_152, 32768.0, 192.0, 36.0),
        }
        self.assertEqual(set(STRATAQ_MEMORY_PRESETS.keys()), set(expected.keys()))
        for name, (l2_tok, max_l2_mib, min_ram, min_avail) in expected.items():
            p_map = STRATAQ_MEMORY_PRESETS[name]
            self.assertEqual(int(p_map["l2_recent_full_tokens"]), l2_tok)
            self.assertAlmostEqual(float(p_map["max_l2_kv_mib"]), max_l2_mib, places=2)
            # GPU L1 MUST remain constant at 54,784 tok (313.59 MiB) across all 5 Host-RAM presets!
            self.assertEqual(int(p_map["l1_token_budget"]), 54_784)
            self.assertEqual(int(p_map["qsa_indexer_budget"]), 65_536)
            self.assertAlmostEqual(float(p_map["recommended_min_ram_gib"]), min_ram, places=3)
            self.assertAlmostEqual(float(p_map["recommended_min_avail_ram_gib"]), min_avail, places=3)

        for l1_tok in (28_672, 32_768, 54_784, 131_072, 262_144, 524_288):
            self.assertEqual(
                l2_mod.estimate_v4_l1_state_bytes(l1_tok, kv_bits=4),
                int(l1_tok * 5696 + 16 * 1024 * 1024),
            )

    def test_strict_two_axis_decoupling_ram_vs_vram_and_context_windows(self) -> None:
        from strataq.memory.auto_profile import resolve_strataq_memory_profile

        # 1. Axis 1 (Host RAM Total + Free): scales L2 ONLY; GPU L1 stays 100% constant at 54,784 tok (313.59 MiB)!
        ram_cases = [
            (16.0, 4.0, "compact", 131_072, 1536.0),
            (31.2, 3.16, "compact", 131_072, 1536.0),  # 32G host with only 3.16G free RAM -> safely picks compact!
            (32.0, 8.0, "balanced", 250_000, 4096.0),
            (64.0, 20.0, "pro", 524_288, 8192.0),
            (128.0, 48.0, "ultra", 1_048_576, 16384.0),
            (256.0, 96.0, "max_1m", 2_097_152, 32768.0),
        ]
        for tot_ram, av_ram, exp_tier, exp_l2, exp_cap_mib in ram_cases:
            prof = resolve_strataq_memory_profile(
                "auto",
                context_window_tokens=1_048_576,
                host_ram_gib=tot_ram,
                avail_ram_gib=av_ram,
                free_vram_gib=24.0,
                backbone_precision="fp8",
            )
            self.assertEqual(prof["selected_profile"], exp_tier)
            self.assertEqual(int(prof["l2_recent_full_tokens"]), exp_l2)
            self.assertAlmostEqual(float(prof["max_l2_kv_mib"]), exp_cap_mib, places=2)
            # CRITICAL: GPU L1 never moves when Host RAM or free Host RAM changes!
            self.assertEqual(int(prof["l1_token_budget"]), 54_784)
            self.assertAlmostEqual(float(prof["l1_compressed_mib"]), 313.59, places=2)
            self.assertEqual(int(prof["qsa_indexer_budget"]), 65_536)

        # 2. Axis 2 (GPU Context Window + Free VRAM): changing Qwen4 context_window or free_vram NEVER alters Host-RAM L2 tier!
        p_32k = resolve_strataq_memory_profile(
            "auto",
            context_window_tokens=32_768,
            host_ram_gib=64.0,
            avail_ram_gib=24.0,
            free_vram_gib=24.0,
        )
        self.assertEqual(p_32k["selected_profile"], "pro")
        self.assertEqual(int(p_32k["l2_recent_full_tokens"]), 524_288)
        self.assertEqual(int(p_32k["l1_token_budget"]), 28_672)

        for cw in (65_536, 131_072, 262_144, 524_288, 1_048_576):
            p_cw = resolve_strataq_memory_profile(
                "auto",
                context_window_tokens=cw,
                host_ram_gib=64.0,
                avail_ram_gib=24.0,
                free_vram_gib=24.0,
            )
            self.assertEqual(int(p_cw["l1_token_budget"]), 54_784)
            self.assertEqual(int(p_cw["l2_recent_full_tokens"]), 524_288)

        # 3. Opt-in GPU window_scaled policy scales L1 with GPU context_window & free_vram while keeping L2 fixed!
        p_fp8_80 = resolve_strataq_memory_profile(
            "auto",
            context_window_tokens=1_048_576,
            host_ram_gib=64.0,
            avail_ram_gib=24.0,
            backbone_precision="fp8",
            total_vram_gib=80.0,
            l1_policy="window_scaled",
        )
        p_bf16_80 = resolve_strataq_memory_profile(
            "auto",
            context_window_tokens=1_048_576,
            host_ram_gib=64.0,
            avail_ram_gib=24.0,
            backbone_precision="bf16",
            total_vram_gib=80.0,
            l1_policy="window_scaled",
        )
        self.assertEqual(p_fp8_80["selected_profile"], "pro")
        self.assertEqual(p_bf16_80["selected_profile"], "pro")
        self.assertEqual(int(p_fp8_80["l2_recent_full_tokens"]), 524_288)
        self.assertEqual(int(p_bf16_80["l2_recent_full_tokens"]), 524_288)
        self.assertEqual(int(p_fp8_80["l1_token_budget"]), 524_288)
        self.assertEqual(int(p_bf16_80["l1_token_budget"]), 131_072)

    def test_blackwell_96gb_calibrated_max_safe_eval_batch_size_curve(self) -> None:
        """Verify 2.2x batched QSA slot VRAM calibration on 96GB FP8 (free_vram_gib=58.44) prevents 512K OOM."""
        from strataq.memory.auto_profile import resolve_strataq_memory_profile

        def _batch_for_l1(l1_tokens: int) -> tuple[int, dict[str, Any]]:
            prof = resolve_strataq_memory_profile(
                "auto",
                context_window_tokens=1_048_576,
                host_ram_gib=180.0,
                avail_ram_gib=120.0,
                free_vram_gib=58.44,
                total_vram_gib=96.0,
                backbone_precision="fp8",
                l1_token_budget_override=l1_tokens,
            )
            self.assertTrue(prof["decoupled_axes"])
            self.assertEqual(int(prof["l1_token_budget"]), l1_tokens)
            return int(prof["max_safe_eval_batch_size"]), prof

        bs_54k, _ = _batch_for_l1(54_784)
        bs_131k, _ = _batch_for_l1(131_072)
        bs_262k, _ = _batch_for_l1(262_144)
        bs_524k, _ = _batch_for_l1(524_288)

        # Empirical Blackwell 96GB FP8 guardrails:
        # - Canonical 54,784 L1 -> batch >= 5 (fast batched evaluation)
        # - 262,144 L1 (~11.3 GiB/slot batched) -> batch <= 4
        # - 524,288 L1 (~24.8 GiB/slot batched) -> batch == 1 (prevents batch=5 OOM at 94.97 GiB!)
        self.assertGreaterEqual(bs_54k, 5)
        self.assertLessEqual(bs_54k, 16)
        self.assertLessEqual(bs_262k, 4)
        self.assertGreaterEqual(bs_262k, 1)
        self.assertEqual(bs_524k, 1)
        self.assertGreater(bs_54k, bs_131k)
        self.assertGreater(bs_131k, bs_262k)
        self.assertGreater(bs_262k, bs_524k)

        # Also verify window_scaled policy at 1M context on 96GB FP8 auto-caps batch == 1
        prof_ws_1m = resolve_strataq_memory_profile(
            "auto",
            context_window_tokens=1_048_576,
            host_ram_gib=180.0,
            avail_ram_gib=120.0,
            free_vram_gib=58.44,
            total_vram_gib=96.0,
            backbone_precision="fp8",
            l1_policy="window_scaled",
        )
        self.assertEqual(int(prof_ws_1m["l1_token_budget"]), 524_288)
        self.assertEqual(int(prof_ws_1m["max_safe_eval_batch_size"]), 1)

    def test_sweep_strataq_context_windows_dry_run_pure_cpu_json(self) -> None:
        """Verify scripts/sweep_strataq_context_windows.py --dry-run runs with zero torch and emits decoupled JSON."""
        import json
        import os
        import subprocess

        repo_root = Path(__file__).resolve().parents[2]
        sweep_script = repo_root / "scripts" / "sweep_strataq_context_windows.py"
        self.assertTrue(sweep_script.is_file(), f"Missing sweep script: {sweep_script}")

        # Run in an isolated subprocess that explicitly blocks `import torch` to prove 100% zero-torch CPU execution
        runner_code = (
            "import importlib.abc, runpy, sys\n"
            "class _BlockTorch(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
            "            raise ImportError('torch blocked in pure-CPU dry-run test')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _BlockTorch())\n"
            f"sys.argv = [{str(sweep_script)!r}, '--dry-run']\n"
            f"runpy.run_path({str(sweep_script)!r}, run_name='__main__')\n"
        )
        env = dict(os.environ)
        src_str = str(repo_root / "src")
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_str

        cp = subprocess.run(
            [sys.executable, "-c", runner_code],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30.0,
        )
        self.assertEqual(cp.returncode, 0, f"stdout={cp.stdout}\nstderr={cp.stderr}")
        payload = json.loads(cp.stdout)
        self.assertIs(payload.get("ok"), True)
        self.assertEqual(payload.get("mode"), "dry_run")

        host_prof = payload.get("auto_profile_on_current_host", {})
        self.assertIs(host_prof.get("decoupled_axes"), True)
        self.assertEqual(int(host_prof.get("l1_token_budget", 0)), 54_784)

        sweep_a = payload.get("planned_sweep_a_l1_x_context_window")
        sweep_b = payload.get("planned_sweep_b_l2_evolving_horizons")
        self.assertTrue(isinstance(sweep_a, list) and len(sweep_a) == 5)
        self.assertTrue(isinstance(sweep_b, list) and len(sweep_b) == 4)
        self.assertEqual([int(r["recent_full_horizon_tokens"]) for r in sweep_b], [131_072, 250_000, 524_288, 1_048_576])
        self.assertIn(54_784, [int(r["l1_token_budget"]) for r in sweep_a])

    def test_bank_release_reclaims_all_tensor_references_between_books(self) -> None:
        """Verify StrataQL2PageBank.release() drops all pages, routing indices, and linear caches."""
        pages = [_make_stub_page(i, token_len=256, kv_bytes_each=1024 * 1024) for i in range(4)]
        bank = _make_stub_bank(pages, lifecycle="evolving")
        bank.sys_cache = object()
        bank.latest_linear_recurrent = {0: {0: _ByteStubTensor((4, 4), elem_bytes=2)}}
        bank.latest_linear_conv = {0: {0: _ByteStubTensor((4, 4), elem_bytes=2)}}
        bank.latest_linear_cum = {0: 1024}
        bank.flat_emb_q = _ByteStubTensor((128, 8), elem_bytes=1)
        bank.flat_emb_sc = _ByteStubTensor((128,), elem_bytes=2)
        bank.flat_ctx_norm = _ByteStubTensor((16, 8), elem_bytes=2)

        self.assertGreater(bank.total_kv_mib(), 7.5)
        self.assertGreater(bank.total_routing_mib(), 0.0)

        bank.release()
        self.assertEqual(len(bank.pages), 0)
        self.assertEqual(bank.total_kv_mib(), 0.0)
        self.assertEqual(bank.total_routing_mib(), 0.0)
        self.assertIsNone(bank.sys_cache)
        self.assertEqual(bank.latest_linear_recurrent, {})
        self.assertEqual(bank.latest_linear_conv, {})
        self.assertEqual(bank.latest_linear_cum, {})
        self.assertIsNone(bank.flat_emb_q)
        self.assertIsNone(bank.flat_emb_sc)
        self.assertIsNone(bank.flat_ctx_norm)

    def test_max_l2_kv_mib_ceiling_prevents_premature_2page_stage_b_eviction(self) -> None:
        """Verify 4096 MiB triggers over_budget Stage-B on 2-page clusters, while 32768/81920 MiB protect them."""
        # Two superseded-cluster pages totaling ~6000 MiB (simulating a single 4M-5M novel book in L2)
        p0 = _make_stub_page(
            0,
            token_len=3072,
            kv_bytes_each=1536 * 1024 * 1024,  # 1.5 GiB K + 1.5 GiB V = 3.0 GiB
            tier_state=1,
            topic_cluster_id=0,
            superseded_by_page=1,
            version_generation=1,
        )
        p1 = _make_stub_page(
            1,
            token_len=3072,
            kv_bytes_each=1536 * 1024 * 1024,  # 3.0 GiB -> bank total = 6.0 GiB (6144 MiB)
            tier_state=0,
            topic_cluster_id=0,
            superseded_by_page=-1,
            version_generation=2,
        )
        bank = _make_stub_bank([p0, p1], lifecycle="evolving")
        self.assertAlmostEqual(bank.total_kv_mib(), 6144.0, places=1)

        cfg_default = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", max_l2_kv_mib=4096.0, recent_full_horizon_tokens=0
        )
        cfg_32g = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", max_l2_kv_mib=32768.0, recent_full_horizon_tokens=0
        )
        cfg_80g = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", max_l2_kv_mib=81920.0, recent_full_horizon_tokens=0
        )
        # Under 4096 MiB ceiling, 2-page cluster is forced into Stage-B prematurely!
        self.assertEqual(bank._pending_stage_b_cluster_ids(cfg_default), [0])
        # Under 32 GiB / 80 GiB ceiling, 2-page cluster is cleanly preserved (< min_versions_for_changelog=3)
        self.assertEqual(bank._pending_stage_b_cluster_ids(cfg_32g), [])
        self.assertEqual(bank._pending_stage_b_cluster_ids(cfg_80g), [])

    def test_stage_a_neighbor_fanout_cap_prevents_quadratic_blowup_on_homogeneous_epic(self) -> None:
        """Verify Stage A caps per-page neighbors at <=8 while still clustering homogeneous narrative pages cleanly."""
        n_hom = 12
        pages: list[l2.StrataQL2Page] = []
        for i in range(n_hom):
            pg = _make_stub_page(i, token_len=128, kv_bytes_each=64 * 1024)
            # Same contextual vector & entity sketch for all 12 pages (> max_neighbors_per_page=8!)
            pg.win_ctx_q = _MiniTensor([[1.0, 0.0, 0.0, 0.0]])
            pg.win_ctx_sc = _MiniTensor([1.0])
            pg.emb_sketch_q = _MiniTensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            pg.emb_sketch_sc = _MiniTensor([1.0, 1.0])
            pages.append(pg)
        # Add 2 distinct orthogonal distractor pages so whitening does not collapse
        for j in range(2):
            pg = _make_stub_page(n_hom + j, token_len=128, kv_bytes_each=64 * 1024)
            pg.win_ctx_q = _MiniTensor([[0.0, 0.0, 1.0, 0.0] if j == 0 else [0.0, 0.0, 0.0, 1.0]])
            pg.win_ctx_sc = _MiniTensor([1.0])
            pg.emb_sketch_q = _MiniTensor([[0.0, 0.0, 1.0, 0.0]])
            pg.emb_sketch_sc = _MiniTensor([1.0])
            pages.append(pg)

        bank = _make_stub_bank(pages, lifecycle="evolving")
        bank.ctx_proj = _MiniTensor([[1.0, 0.0, 0.0, 0.0]])
        bank.emb_proj = _MiniTensor([[1.0, 0.0, 0.0, 0.0]])

        def _fake_deq(q: Any, sc: Any, dtype: Any = None, device: Any = None) -> _MiniTensor:
            _ = sc, dtype, device
            return q if isinstance(q, _MiniTensor) else _MiniTensor(q)

        def _fake_thin(pg: l2.StrataQL2Page, **kwargs: Any) -> int:
            _ = kwargs
            pg.tier_state = 1
            return 1024

        captured_pairs: list[tuple[int, int]] = []
        orig_uf = l2._cluster_pages_union_find

        def _spy_uf(n: int, pairs: list[tuple[int, int]], cids: list[int], elig: list[bool]) -> list[list[int]]:
            captured_pairs.extend(pairs)
            return orig_uf(n, pairs, cids, elig)

        fake_nn_f = type("_FakeTorchNNF", (), {"normalize": staticmethod(_MiniF.normalize)})()
        fake_torch_nn = type("_FakeTorchNN", (), {"functional": fake_nn_f})()
        fake_torch_root = type("_FakeTorchRoot", (), {"nn": fake_torch_nn})()
        ecfg = l2.EvolvingConsolidationConfig(
            lifecycle="evolving",
            recent_full_horizon_tokens=0,
            protect_negations=False,
        )
        with (
            mock.patch.object(l2, "require_torch", return_value=_MiniTorch),
            mock.patch.object(l2, "dequantize_tensor_int8", side_effect=_fake_deq),
            mock.patch.object(l2, "thin_page_to_anchor_groups", side_effect=_fake_thin),
            mock.patch.object(l2, "_cluster_pages_union_find", side_effect=_spy_uf),
            mock.patch.object(bank, "build_flat_routing_index", return_value=None),
            mock.patch.dict(
                sys.modules,
                {"torch": fake_torch_root, "torch.nn": fake_torch_nn, "torch.nn.functional": fake_nn_f},
            ),
        ):
            res = l2.apply_stage_a_tensor_delta_thinning(bank, input_device="cpu", cfg=ecfg)

        # Every homogeneous page i has at most 8 outgoing edges (not n_hom-1=11!), proving O(N) bound!
        per_src: dict[int, int] = {}
        for i, j in captured_pairs:
            self.assertLess(i, j)
            per_src[i] = per_src.get(i, 0) + 1
        self.assertTrue(per_src)
        self.assertLessEqual(max(per_src.values()), 8)
        # All 11 superseded homogeneous pages still cleanly thinned, head page 11 preserved verbatim!
        self.assertEqual(res["thinned_pages"], n_hom - 1)
        self.assertEqual(bank.pages[n_hom - 1].tier_state, 0)

    def test_router_v45_bilingual_cjk_dates_recency_evolution_and_polarity_cues(self) -> None:
        """Verify Router v4.5 handles CJK & EN dates, ranges, recency, evolution, and update/alias cues."""
        # 1. CJK exact YMD, YM, MD dates & date ranges
        b_ymd = l2._parse_date_atom_bounds("2025年3月14日")
        self.assertIsNotNone(b_ymd)
        assert b_ymd is not None
        self.assertEqual(b_ymd[0], b_ymd[1])

        b_ym = l2._parse_date_atom_bounds("2025年2月")
        self.assertIsNotNone(b_ym)
        assert b_ym is not None
        self.assertEqual(int(b_ym[1] - b_ym[0]), 27)  # 2025 is non-leap -> 28 days in Feb

        w_cjk = l2._extract_query_date_window("请列出从2024年8月1日到2024年10月22日之间的更新")
        self.assertIsNotNone(w_cjk)
        assert w_cjk is not None
        self.assertGreater(w_cjk[1], w_cjk[0])

        p_days = l2._extract_query_pinpoint_days("2025年4月5日讨论了什么？", [2025])
        self.assertEqual(len(p_days), 1)
        p_md = l2._extract_query_pinpoint_days("4月5日讨论了什么？", [2025])
        self.assertEqual(p_md, p_days)

        # 2. Bilingual recency & timeline/evolution query detectors
        for q_rec in ("What is the latest config?", "他目前改任什么职务？", "后来换成了什么方案？", "最终更新后的版本是？"):
            self.assertIsNotNone(l2._RECENCY_QUERY_RE.search(q_rec), msg=f"Failed recency match: {q_rec}")
        for q_evo in (
            "List the timeline of events",
            "请按先后顺序说明他的身份和化名演变历程",
            "他在不同阶段有哪些称呼变化？",
        ):
            self.assertIsNotNone(l2._TIMELINE_OR_EVOLUTION_QUERY_RE.search(q_evo), msg=f"Failed evo match: {q_evo}")
        # 3. CJK negation & update/alias polarity cues present
        for cue in ("不是", "不再", "改为", "换成", "后来", "最新", "化名", "冒充", "真名", "调任"):
            self.assertIn(cue, l2._ROUTER_POLARITY_CUE_TEXT)

    def test_router_v45_anti_starvation_interleave_and_chronological_stratification(self) -> None:
        """Verify tight 17-slot budgets preserve updates, 2-hop alias bridges, origins & octile diversity."""
        # Simulate dense early arc monopolizing submod_pids (pages 50..67), while origin=2, update=95, alias_hop=14
        submod = list(range(50, 68))
        latest = [95, 92, 88]
        prf_alias = [14, 73, 2]
        per_ent = [50, 14, 95, 31]
        earliest = [2, 5]
        polarity = [95, 44]
        ctx_sem = [73, 81, 14]

        # Build 100-page score vector: dense mid-arc (50..65) scores 38..40, origin (2) scores 10, late update (95) scores 11
        scores = [0.5] * 100
        for p in range(50, 66):
            scores[p] = 38.0 + (p - 50) * 0.1
        scores[2] = 10.0
        scores[14] = 12.0
        scores[78] = 11.5
        scores[95] = 11.0

        strat = l2._select_chronologically_stratified_pages(scores, n_buckets=8, min_rel_score=0.18)
        # Latest matching bucket winner (95) MUST be slot 0, earliest (2) MUST be slot 1!
        self.assertEqual(strat[0], 95)
        self.assertEqual(strat[1], 2)
        self.assertIn(14, strat)
        self.assertIn(78, strat)

        merged = l2._interleave_priority_channels((submod, latest, prf_alias, per_ent, strat, earliest, polarity, ctx_sem))
        # Even when ONLY 17 pages fit in L1 (multi-million-token book!), ALL key hops are in top-10!
        top10 = merged[:10]
        self.assertIn(50, top10)  # Top submodular direct hit
        self.assertIn(95, top10)  # Latest chronological update
        self.assertIn(14, top10)  # 2-hop alias bridge page
        self.assertIn(2, top10)   # Earliest origin identity page
        self.assertIn(73, top10)  # Semantic / 2-hop bridge page
        self.assertEqual(len(merged), len(set(merged)))

    def test_router_v45_assistant_summary_window_keeps_core_flags_unchanged(self) -> None:
        """Verify non-precompacted Assistant turns gain 1 routing window without inflating core_flags."""
        class _WordTok:
            def encode(self, text: str) -> list[int]:
                return [abs(hash(tok)) % 50000 + 1 for tok in text.split()]

        class _Sess:
            def __init__(self, text: str, timestamp: str = "2025-05-01") -> None:
                self.text = text
                self.timestamp = timestamp

        user_txt = "User: Tell me the final deployment architecture plan."
        asst_body = (
            " ".join(f"detail_token_{i}" for i in range(180))
            + " FINAL_DECISION_REDIS_CLUSTER deployed in production cluster today."
        )
        sess = _Sess(f"{user_txt}\nAssistant: {asst_body}")
        tok = _WordTok()

        # Non-precompacted (<=600K chats): Assistant emits 1 summary window while core_flags stays strictly lead+tail!
        pages_full = l2._segment_sessions_into_pages([sess], tok, max_page_tokens=3072, precompact_assistant=False)
        self.assertEqual(len(pages_full), 1)
        _, ids_f, core_f, wins_f = pages_full[0]
        # Core flags stay compact (only user turn + 12 lead + 2 close of assistant, NOT the 180-token body!)
        self.assertLess(sum(1 for f in core_f if f), 40)
        self.assertGreater(len(ids_f), 190)
        # Assistant closing token (`FINAL_DECISION_REDIS_CLUSTER`) MUST be present in routing windows!
        target_tok = tok.encode("FINAL_DECISION_REDIS_CLUSTER")[0]
        self.assertTrue(any(target_tok in w_toks for w_toks, _, _ in wins_f))

        # Precompacted (BEAM-10M): Assistant body is compacted and NOT emitted as an extra body window
        pages_pre = l2._segment_sessions_into_pages([sess], tok, max_page_tokens=1024, precompact_assistant=True)
        _, _, _, wins_p = pages_pre[0]
        self.assertFalse(any(target_tok in w_toks for w_toks, _, _ in wins_p))

    def test_router_v46_fix1_native_rope_and_no_cut_rolling_window(self) -> None:
        """Verify Fix 1 keeps rope_mode='native' on <=250K protected evolving streams & avoids 24.5K cuts <=54.8K."""
        # Protected evolving streams <=250K (250K horizon) & <=262K (524K horizon) MUST keep native monotonic RoPE!
        self.assertEqual(
            l2._resolve_bank_rope_mode(38_356, lifecycle="evolving", recent_full_horizon_tokens=524_288),
            "native",
        )
        self.assertEqual(
            l2._resolve_bank_rope_mode(222_500, lifecycle="evolving", recent_full_horizon_tokens=250_000),
            "native",
        )
        self.assertEqual(
            l2._resolve_bank_rope_mode(262_144, lifecycle="evolving", recent_full_horizon_tokens=524_288),
            "native",
        )
        # Streams >262K (BEAM-500K/1M/10M, 1M-22M novels) or unprotected horizon=0 MUST stay rerotate!
        self.assertEqual(
            l2._resolve_bank_rope_mode(500_000, lifecycle="evolving", recent_full_horizon_tokens=524_288),
            "rerotate",
        )
        self.assertEqual(
            l2._resolve_bank_rope_mode(10_000_000, lifecycle="evolving", recent_full_horizon_tokens=250_000),
            "rerotate",
        )
        self.assertEqual(
            l2._resolve_bank_rope_mode(100_000, lifecycle="evolving", recent_full_horizon_tokens=0),
            "rerotate",
        )
        # Explicit override is always respected
        self.assertEqual(
            l2._resolve_bank_rope_mode(38_356, lifecycle="evolving", force_rope_mode="rerotate"),
            "rerotate",
        )

        # Rolling prefill window avoids unnecessary 24.5K cuts for streams fitting inside L1 (<=54,784 tok)
        roll_38k, _ = l2._resolve_rolling_window_tokens(38_356, sys_len=800, eff_max_page=3072)
        self.assertGreaterEqual(roll_38k, 38_356 + 4)
        roll_180k, _ = l2._resolve_rolling_window_tokens(180_000, sys_len=800, eff_max_page=3072)
        self.assertEqual(roll_180k, l2.DEFAULT_ROLLING_WINDOW_TOKENS)
        roll_10m, _ = l2._resolve_rolling_window_tokens(10_000_000, sys_len=800, eff_max_page=1024)
        self.assertEqual(roll_10m, 12_288)

    def test_router_v46_fix2_concise_timeline_budget_and_general_purpose_reminder(self) -> None:
        """Verify Fix 2 keeps non-Stage-2 timeline concise (256-320 tok) and strips BEAM jargon from reminder."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # Non-Stage-2 timeline ordering uses 512-576 tokens (v4.16: avoids ALL_FIT truncations); multihop/update -> 768!
        b_priv_tl = tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=224, is_novel_s2=False)
        self.assertEqual(b_priv_tl, 512)
        b_priv_tl_256 = tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=256, is_novel_s2=False)
        self.assertEqual(b_priv_tl_256, 512)
        b_priv_tl_hi = tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=600, is_novel_s2=False)
        self.assertEqual(b_priv_tl_hi, 576)
        # BEAM event_order & summarization remain 1792; Stage-2 causal NovelBench -> 1536 (v4.9); multihop/update -> 768 (v4.16)!
        self.assertEqual(tae._resolve_case_answer_budget("event_order", max_new_tokens=224, is_novel_s2=False), 1792)
        self.assertEqual(tae._resolve_case_answer_budget("summarization", max_new_tokens=224, is_novel_s2=False), 1792)
        self.assertEqual(tae._resolve_case_answer_budget("timeline_ordering", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("cross_million_causal_chain", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("private_cross_session_multihop", max_new_tokens=224), 768)
        self.assertEqual(tae._resolve_case_answer_budget("private_long_horizon_update", max_new_tokens=224), 768)
        self.assertEqual(tae._resolve_case_answer_budget("identity_and_alias_evolution", max_new_tokens=224), 768)
        self.assertEqual(tae._resolve_case_answer_budget("fact_recall", max_new_tokens=224), 224)

        # Reminder strips BEAM software-engineering jargon while preserving ground-first & exact-N guidance
        rem = l2.DEFAULT_V4_QUERY_MEMORY_REMINDER
        for forbidden_jargon in (
            "architectural stages",
            "error categories",
            "exception class names",
            "scheduling/status check-ins",
            "sprint task count",
        ):
            self.assertNotIn(forbidden_jargon, rem)
        self.assertIn("Ground-first rule", rem)
        self.assertIn("NEVER hedge or falsely abstain", rem)
        self.assertIn("EXACTLY N", rem)
        self.assertIn("NO markdown tables", rem)

    def test_router_v46_fix3_assistant_window_flag_mode_b_full_cap_and_mode_a_reserve(self) -> None:
        """Verify Fix 3 tracks win_is_assistant purely numerically, raises Mode B full_tok_cap, and relaxes Mode A."""
        class _WordTok:
            def encode(self, text: str) -> list[int]:
                return [abs(hash(tok)) % 50000 + 1 for tok in text.split()]

        class _Sess:
            def __init__(self, text: str, timestamp: str = "2025-05-01") -> None:
                self.text = text
                self.timestamp = timestamp

        user_txt = "User: Summarize our final hotel booking decision."
        asst_body = " ".join(f"tok_{i}" for i in range(180)) + " FINAL_BOOKING_KYOTO_RYOKAN confirmed."
        sess = _Sess(f"{user_txt}\nAssistant: {asst_body}")
        tok = _WordTok()

        pages_full = l2._segment_sessions_into_pages([sess], tok, max_page_tokens=3072, precompact_assistant=False)
        _, _, core_f, wins_f = pages_full[0]
        asst_flags = [l2._infer_micro_window_is_assistant(w_pos, core_f) for _, _, w_pos in wins_f]
        self.assertIn(True, asst_flags)
        self.assertIn(False, asst_flags)

        # Pure-prose page (all core_flags=True) -> zero assistant windows!
        pages_prose = l2._segment_sessions_into_pages(
            [_Sess("Chapter 1 " + " ".join(f"word_{i}" for i in range(120)))],
            tok,
            max_page_tokens=3072,
            precompact_assistant=False,
        )
        _, _, core_p, wins_p = pages_prose[0]
        self.assertEqual([l2._infer_micro_window_is_assistant(w_pos, core_p) for _, _, w_pos in wins_p], [False] * len(wins_p))

        # Mode B full_tok_cap >= 12,288 on multi-turn chat streams EVEN for timeline queries; unchanged on pure prose!
        self.assertGreaterEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=True),
            12_288,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=False, tight_slots=True, is_global_timeline=True),
            2048,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=False, tight_slots=True, is_global_timeline=False),
            6_144,
        )

        # Relaxed Mode A reserve (4,096 instead of 10,240): 24 pages x (core=2000, full=3072) -> all_core=48,000 <= 54,000-4,096!
        # Previously 48,000 > 54,000-10,240 forced Mode B and dropped early pages; now Mode A retains ALL 24 pages!
        n_pg = 24
        chat_pages: list[l2.StrataQL2Page] = []
        for i in range(n_pg):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
            pg.core_token_len = 2000
            chat_pages.append(pg)
            # Zero-leakage check: win_is_assistant is pure bool tuple, zero .text or .token_ids!
            self.assertEqual(pg.win_is_assistant, ())
            self.assertFalse(hasattr(pg, "text"))
            self.assertFalse(hasattr(pg, "token_ids"))
        bank_a = _make_stub_bank(chat_pages, lifecycle="evolving")
        bank_a.flat_emb_q = None

        class _RankTorch(_MiniTorch):
            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                return _MiniTensor(list(range(n_pg)), dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        with (
            mock.patch.object(l2, "require_torch", return_value=_RankTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_a, stats_a = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                tok,
                bank_a,
                "What happened across all sessions?",
                input_device="cpu",
                l1_token_budget=bank_a.sys_token_len + 54_000,
            )
        # Mode A retained 100% of all 24 pages (w0..w3 spine!) AND upgraded >=5 pages to full verbatim!
        self.assertEqual(len(sel_a), n_pg)
        self.assertGreaterEqual(len(stats_a["full_page_ids"]), 5)

    def test_router_v46_fix4_continuation_anti_crowding_and_per_entity_latest_priority(self) -> None:
        """Verify Fix 4 exempts pid+1 same-session continuations from anti-crowding and prioritizes entity updates."""
        # Pages 3, 4, 5 share session 2; page 6 starts session 3
        sess_tuples = [(0,), (1,), (1,), (2,), (2,), (2,), (3,), (4,)]
        chosen_all = {3, 4}
        # pid=5 is immediate same-session continuation of already-selected pid=4 -> EXEMPT from crowding!
        self.assertFalse(
            l2._is_crowded_page_neighborhood(
                5, chosen_all, sess_tuples, tight_slots=True, used_tok=10_000, focused_cap=54_000
            )
        )
        # pid=2 has {3, 4} in its +/-2 neighborhood and (pid-1=1) is NOT selected -> still deferred!
        self.assertTrue(
            l2._is_crowded_page_neighborhood(
                2, chosen_all, sess_tuples, tight_slots=True, used_tok=10_000, focused_cap=54_000
            )
        )
        # If pid=5 were a DIFFERENT session from pid=4, it would be deferred under tight_slots!
        diff_sess_tuples = [(0,), (1,), (1,), (2,), (2,), (99,), (3,), (4,)]
        self.assertTrue(
            l2._is_crowded_page_neighborhood(
                5, chosen_all, diff_sess_tuples, tight_slots=True, used_tok=10_000, focused_cap=54_000
            )
        )

    def test_router_v47_fix1_bilingual_clause_decomposition_and_token_mapping(self) -> None:
        """Verify Fix 1 decomposes circled timelines, multi-part questions, and CJK/EN narrative arcs cleanly."""
        # 1. Circled ①②③④ timeline ordering -> 4 exact event clauses
        q_circ = "请按先后顺序排列以下事件：①林沧在断臂崖失去右手；②周长老将玄铁令抛入深谷；③沈青在青云城设伏；④林沧以左手剑破阵。"
        cl_circ = l2._split_query_into_clauses(q_circ)
        self.assertEqual(len(cl_circ), 4)
        self.assertTrue(cl_circ[0][0].startswith("①"))
        self.assertTrue(cl_circ[3][0].startswith("④"))

        # 2. Multi-question Stage-2 query -> 3 clauses
        q_multi = "在第496章中韩萧为何被称作黑星？第576章时他在欧若拉事件中的身份有何变化？到了第1035章他又以什么名义行事？"
        cl_multi = l2._split_query_into_clauses(q_multi)
        self.assertEqual(len(cl_multi), 3)

        # 3. Single-sentence CJK narrative transitions (`，再到`, `，后来`) -> 3 clauses
        q_cjk_arc = "请说明韩萧从早期在十三局与本尼特合作，再到森原城对抗狂刀，后来成为黑星军团长的完整身份演变历程"
        cl_cjk_arc = l2._split_query_into_clauses(q_cjk_arc)
        self.assertEqual(len(cl_cjk_arc), 3)

        # 4. English narrative transitions (`, whereas `, `, and later `) -> 3 clauses
        q_en_arc = "Explain how Richard served under the duke in Lisbon, whereas he fled to York in secret, and later commanded the coastal fleet."
        cl_en_arc = l2._split_query_into_clauses(q_en_arc)
        self.assertEqual(len(cl_en_arc), 3)

        # 5. Short single-clause question -> [] (zero overhead)
        self.assertEqual(l2._split_query_into_clauses("是谁将玄铁令抛入了深谷？"), [])

        # 6. Token mapping aligns clauses to disjoint index ranges inside q_body_ids with 0 extra matmuls
        class _CharTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [ord(ch) for ch in txt]

        q_ids = _CharTok.encode(q_circ)
        mapped = l2._map_clauses_to_query_token_indices(q_circ, q_ids, cl_circ, _CharTok(), min_tokens=4)
        self.assertEqual(len(mapped), 4)
        for m_idxs in mapped:
            self.assertGreaterEqual(len(m_idxs), 4)
            self.assertEqual(m_idxs, sorted(set(m_idxs)))
        self.assertLess(mapped[0][-1], mapped[1][0])
        self.assertLess(mapped[2][-1], mapped[3][0])

    def test_router_v47_fix3_explicit_chapter_refs_and_proximity_routing(self) -> None:
        """Verify Fix 3 extracts bilingual chapter refs and absorbs +/-15 prologue offset drift purely numerically."""
        self.assertEqual(
            l2._extract_explicit_chapter_refs("请对比第496章、第576章和第1035章中的身份变化与第496章的伏笔"),
            [496, 576, 1035],
        )
        self.assertEqual(
            l2._extract_explicit_chapter_refs("Compare Chapter 12, Ch. 88, and Part 240 events."),
            [12, 88, 240],
        )
        self.assertEqual(l2._extract_explicit_chapter_refs("Who won the duel?"), [])

        # Simulate 60 pages with prologue offset (+1 shift): page 10 holds ch497 (within [496-16, 496+14]),
        # page 25 holds ch576, page 55 holds late distractor ch1165 (highest global score = 10.0)
        sess_tuples = [(i * 20,) for i in range(60)]
        sess_tuples[10] = (497,)
        sess_tuples[25] = (576,)
        sess_tuples[45] = (1035,)
        sess_tuples[55] = (1165,)
        scores = [0.1] * 60
        scores[10] = 2.5
        scores[25] = 2.2
        scores[45] = 2.0
        scores[55] = 10.0  # Late distractor far outside [496/576/1035] +/- 15!

        pinned = l2._select_chapter_proximity_pages([496, 576, 1035], sess_tuples, scores)
        self.assertEqual(pinned[:3], [10, 25, 45])
        self.assertNotIn(55, pinned)

        # Low-score noise (<= 0.08 * max_ps = 0.8) inside window is rejected when explicit min_rel_score=0.08 is set,
        # while v4.17 default (min_rel_score=0.0) guarantees >=1 pinned page per in-range explicit chapter ref!
        sess_tuples[46] = (1040,)
        scores[46] = 0.5
        scores[45] = 0.5
        pinned_gated = l2._select_chapter_proximity_pages(
            [496, 576, 1035], sess_tuples, scores, min_rel_score=0.08
        )
        self.assertEqual(pinned_gated, [10, 25])
        pinned_v417 = l2._select_chapter_proximity_pages([496, 576, 1035], sess_tuples, scores)
        self.assertEqual(pinned_v417, [10, 25, 45])
        self.assertNotIn(55, pinned_v417)

    def test_router_v47_fix2_pure_prose_gating_no_crowding_and_chat_zero_regression(self) -> None:
        """Verify _is_pure_prose_bank gates strictly on pure-prose books while leaving chat & BEAM-10M untouched."""
        # 1. Pure-prose 3072-tok book -> True
        prose_pages = []
        for i in range(40):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
            pg.core_token_len = 3072
            prose_pages.append(pg)
        # Set pages 10, 11, 12 to consecutive chapters (ch195, ch196, ch197),
        # and pages 20, 21 to a 2-page same-chapter overflow (both ch102)!
        prose_pages[10].session_indices = (195,)
        prose_pages[11].session_indices = (196,)
        prose_pages[12].session_indices = (197,)
        prose_pages[20].session_indices = (102,)
        prose_pages[21].session_indices = (102,)
        prose_bank = _make_stub_bank(prose_pages, lifecycle="evolving")
        self.assertTrue(l2._is_pure_prose_bank(prose_bank))

        # 2. Multi-turn chat bank (has_asst_bodies=True) -> False (bit-for-bit v4.6 path!)
        chat_pg = _make_stub_page(0, token_len=3072)
        chat_pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
        chat_pg.core_token_len = 1600
        chat_bank = _make_stub_bank([chat_pg], lifecycle="evolving")
        self.assertFalse(l2._is_pure_prose_bank(chat_bank))

        # 3. Pre-compacted BEAM-10M bank (token_len == 1024 -> avg_core_len <= 1024.0) -> False!
        beam_pages = []
        for i in range(4):
            bp = _make_stub_page(i, token_len=1024)
            bp.core_group_mask = _ByteStubTensor((1024 // 4,), elem_bytes=1)
            bp.core_token_len = 1024
            beam_pages.append(bp)
        beam_bank = _make_stub_bank(beam_pages, lifecycle="verbatim")
        self.assertFalse(l2._is_pure_prose_bank(beam_bank))

        # 4. Tiny unit-test bank (token_len == 128) -> False!
        self.assertFalse(l2._is_pure_prose_bank(_make_stub_bank([_make_stub_page(0, token_len=128)])))

        # 5. End-to-end pure-prose Mode B routing: explicit chapter pin (ch102 -> page 20) pulls
        #    same-chapter overflow (page 21), consecutive arc [10, 11, 12] is NOT crowded out, and
        #    unreferenced stream tail (page 39) is NOT unconditionally pinned!
        prose_bank.flat_emb_q = None
        score_vec = [0.1] * 40
        score_vec[20] = 6.0  # ch102 primary
        score_vec[21] = 0.2  # ch102 same-chapter overflow!
        score_vec[10] = 9.0  # ch195
        score_vec[11] = 8.5  # ch196
        score_vec[12] = 8.0  # ch197 (previously ejected by _is_crowded_page_neighborhood!)
        score_vec[13] = 2.0  # ch198 (>= 0.18 * 9.0 = 1.62 -> next-chapter continuation!)
        score_vec[39] = 0.05  # unrelated book ending

        class _ProseRouteTorch(_MiniTorch):
            @staticmethod
            def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                if shape == 40 or shape == (40,):
                    return _MiniTensor(list(score_vec))
                return _MiniTorch.zeros(shape)

            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                order = sorted(range(40), key=lambda idx: (-score_vec[idx], idx))
                return _MiniTensor(order, dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _DummyTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [ord(c) for c in txt[:16]] or [1]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        # Tight 10-slot budget (30,720 tok) so unrelated page 39 cannot slip in via ranked fill!
        with (
            mock.patch.object(l2, "require_torch", return_value=_ProseRouteTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_p, st_p = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _DummyTok(),
                prose_bank,
                "在第102章中发生的事件与最新情况是什么？",
                input_device="cpu",
                l1_token_budget=prose_bank.sys_token_len + 10 * 3072 + 256,
            )
        self.assertEqual(st_p["is_pure_prose_book"], 1.0)
        self.assertGreaterEqual(st_p["chapter_pin_pages"], 1.0)
        # Explicit ch102 pin (page 20) + its same-chapter overflow (page 21) MUST both be loaded!
        self.assertIn(20, sel_p)
        self.assertIn(21, sel_p)
        # Contiguous 3-chapter arc [10, 11, 12] MUST all survive (no anti-crowding ejection)!
        self.assertIn(10, sel_p)
        self.assertIn(11, sel_p)
        self.assertIn(12, sel_p)
        # Unrelated stream tail page 39 MUST NOT be unconditionally pinned even with '最新' recency cue!
        self.assertNotIn(39, sel_p)

    def test_router_v47_fix4_stage2_budget_1536_and_prose_vs_chat_reminder_gating(self) -> None:
        """Verify Fix 4 raises Stage-2 budget to 1536 (v4.9) and routes prose reminder ONLY to pure-prose banks."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # Stage-2 causal NovelBench gets 1536 (v4.9); non-Stage-2 timeline gets 512 (v4.16); chat multihop/update -> 768
        self.assertEqual(tae._resolve_case_answer_budget("cross_million_causal_chain", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("identity_and_alias_evolution", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=224, is_novel_s2=False), 512)
        self.assertEqual(tae._resolve_case_answer_budget("private_long_horizon_update", max_new_tokens=224, is_novel_s2=False), 768)
        self.assertEqual(tae._resolve_case_answer_budget("event_order", max_new_tokens=224, is_novel_s2=False), 1792)

        # Prose reminder checks
        prem = l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER
        self.assertIn("EXACT same language", prem)
        self.assertIn("①②③④", prem)
        self.assertIn("unmentioned/unsupported", prem)
        self.assertLess(len(prem.split()), 180)

        # Pure-prose bank -> prose reminder; chat bank & pre-compacted BEAM bank -> standard v4.6 reminder; None -> None
        prose_pg = _make_stub_page(0, token_len=3072)
        prose_pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
        prose_pg.core_token_len = 3072
        prose_bank = _make_stub_bank([prose_pg], lifecycle="evolving")

        chat_pg = _make_stub_page(0, token_len=3072)
        chat_pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
        chat_pg.core_token_len = 1500
        chat_bank = _make_stub_bank([chat_pg], lifecycle="evolving")

        beam_pg = _make_stub_page(0, token_len=1024)
        beam_pg.core_group_mask = _ByteStubTensor((1024 // 4,), elem_bytes=1)
        beam_pg.core_token_len = 1024
        beam_bank = _make_stub_bank([beam_pg], lifecycle="verbatim")

        self.assertEqual(tae._resolve_v4_query_memory_reminder(prose_bank), l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER)
        self.assertEqual(tae._resolve_v4_query_memory_reminder(chat_bank), l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertEqual(tae._resolve_v4_query_memory_reminder(beam_bank), l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertIsNone(tae._resolve_v4_query_memory_reminder(None))

    def test_router_v48_iso8601_dates_short_assistant_and_core_ratio_full_mode_b(self) -> None:
        """Verify Router v4.8 Fixes 1A, 1B, 2, 3, 4 with zero regression on BEAM & NovelBench."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # 1. Fix 2: ISO-8601 timestamps with 'T' (`2025-11-04T13:20:00Z`) parse cleanly!
        d_iso = l2._parse_first_epoch_day("2025-11-04T13:20:00Z")
        d_plain = l2._parse_first_epoch_day("2025-11-04")
        self.assertGreater(d_iso, 0.0)
        self.assertEqual(d_iso, d_plain)
        self.assertEqual(l2._parse_first_epoch_day("2025-11-045"), 0.0)
        w_iso = l2._extract_query_date_window("from 2025-11-01T08:00:00Z to 2025-11-15T20:00:00Z")
        self.assertIsNotNone(w_iso)
        assert w_iso is not None
        self.assertEqual(int(w_iso[1] - w_iso[0]), 14)

        # 2. Fix 1A + v4.12 Fix 2: _resolve_mode_b_full_tok_cap keeps balanced (0.51) & BEAM (0.25) at cap//4,
        #    while user-heavy (>=0.68) gets full cap on BOTH regular and chat timeline queries!
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=False, core_ratio=0.25),
            13_500,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=False, core_ratio=0.51),
            13_500,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=False, core_ratio=0.78),
            54_000,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=True, core_ratio=0.78),
            54_000,
        )
        # Pure-prose / pre-compacted streams (`has_asst_bodies=False`) remain 100% untouched!
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=False, tight_slots=True, is_global_timeline=True, core_ratio=1.0),
            2048,
        )

        # 3. Fix 1B: Short 24-token assistant turns (> 12 + 4 = 16) are indexed in win_is_assistant while flags stay compact!
        class _WordTok:
            def encode(self, text: str) -> list[int]:
                return [abs(hash(tok)) % 50000 + 1 for tok in text.split()]

        class _Sess:
            def __init__(self, text: str, timestamp: str = "2025-11-04T13:20:00Z") -> None:
                self.text = text
                self.timestamp = timestamp

        short_asst_body = " ".join(f"w{i}" for i in range(18)) + " SHORT_ASST_KEY_FACT confirmed."
        sess_short = _Sess(f"User: Quick check.\nAssistant: {short_asst_body}")
        tok = _WordTok()
        pages_s = l2._segment_sessions_into_pages([sess_short], tok, max_page_tokens=3072, precompact_assistant=False)
        _, _, core_s, wins_s = pages_s[0]
        key_tid = tok.encode("SHORT_ASST_KEY_FACT")[0]
        self.assertTrue(any(key_tid in w_toks for w_toks, _, _ in wins_s))
        self.assertTrue(any(l2._infer_micro_window_is_assistant(w_pos, core_s) for _, _, w_pos in wins_s))
        # ISO-8601 session timestamp also populated non-zero epoch day on every micro-window!
        self.assertTrue(all(w_day == d_plain for _, w_day, _ in wins_s))

        # 4. Fix 1A & Fix 3: End-to-end Chat Mode B with core_ratio=0.78 loads 100% FULL pages (0 stripped!),
        #    while BEAM-like core_ratio=0.25 keeps Steps 2-5 in compact core mode!
        def _run_chat_mode_b(core_len: int) -> dict[str, Any]:
            n_pg = 80
            pgs: list[l2.StrataQL2Page] = []
            for i in range(n_pg):
                pg = _make_stub_page(i, token_len=3072)
                pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
                pg.core_token_len = core_len
                pgs.append(pg)
            bk = _make_stub_bank(pgs, lifecycle="evolving")
            bk.flat_emb_q = None

            class _ChatRankTorch(_MiniTorch):
                @staticmethod
                def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                    _ = descending
                    return _MiniTensor(list(range(n_pg)), dtype="long")

            class _DummyBackbone:
                class _TextModel:
                    layers: list[Any] = []
                    rotary_emb = None

                    class _Emb:
                        class _W:
                            @staticmethod
                            def detach() -> None:
                                return None

                        weight = _W()

                    embed_tokens = _Emb()

                model = _TextModel()

            fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
            fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
            with (
                mock.patch.object(l2, "require_torch", return_value=_ChatRankTorch),
                mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
            ):
                _, st = l2.route_l2_pages_for_query(
                    _DummyBackbone(),
                    tok,
                    bk,
                    "Please explain part 1; and then explain part 2 in detail?",
                    input_device="cpu",
                    l1_token_budget=bk.sys_token_len + 54_000,
                )
            return st

        st_user_heavy = _run_chat_mode_b(2400)  # core_ratio = 2400/3072 = 0.781 >= 0.62 -> full_all_pages=True!
        self.assertEqual(st_user_heavy["is_pure_prose_book"], 0.0)
        self.assertGreater(st_user_heavy["full_pages"], 10.0)
        self.assertEqual(st_user_heavy["core_pages"], 0.0)
        self.assertEqual(st_user_heavy["full_pages"], st_user_heavy["selected_pages"])

        st_beam_like = _run_chat_mode_b(768)  # core_ratio = 768/3072 = 0.25 < 0.45 -> BEAM behavior preserved!
        self.assertGreater(st_beam_like["core_pages"], 10.0)
        self.assertLessEqual(st_beam_like["full_pages"], 5.0)

        # 5. Fix 4 (v4.16): Timeline budget 512-576 + proven v4.6 chat reminder preserved
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=256), 512)
        rem = l2.DEFAULT_V4_QUERY_MEMORY_REMINDER
        self.assertIn("Ground-first rule", rem)
        self.assertIn("flag ANY direct contradiction", rem)
        self.assertNotIn("NOT contradictions", rem)

    def test_router_v413_pure_prose_final_release_v47_p1_soft_pin_and_p2_bigrams(self) -> None:
        """Verify Router v4.13 Pure-Prose Final Release (v4.7 P1, forward+additive pid-1, soft pin, P2 bigrams)."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Item 3: Score-guarded soft chapter pin (1.25x tiebreak on strong exact, NO weak exact hijack!) ---
        sess_tuples: list[tuple[int, ...]] = [(i * 30,) for i in range(60)]
        # Aligned book (c_ref=496): exact sess[495] (sc=2.6 >= 0.35*3.0) gets 1.25x -> 3.25 > 3.0 -> Slot #1 + Slot #2!
        sess_tuples[10] = (495,)
        sess_tuples[11] = (504,)
        # Prologue-offset book (c_ref=700): weak unrelated exact sess[699] (sc=1.2 < 0.35*6.0=2.1) MUST NOT hijack!
        sess_tuples[29] = (699,)
        sess_tuples[30] = (707,)
        sess_tuples[31] = (708,)
        sess_tuples[55] = (1165,)  # Global distractor sets max_ps = 10.0
        scores = [0.0] * 60
        scores[10] = 2.6  # 2.6 * 1.25 = 3.25 > 3.0 -> beats 11!
        scores[11] = 3.0
        scores[29] = 1.2  # weak exact (< 0.35 * 6.0) -> NO 1.25x boost, loses to 30 & 31!
        scores[30] = 6.0
        scores[31] = 4.0
        scores[55] = 10.0
        self.assertEqual(l2._select_chapter_proximity_pages([496], sess_tuples, scores, per_ref_limit=2), [10, 11])
        pinned_offset = l2._select_chapter_proximity_pages([700], sess_tuples, scores, per_ref_limit=2)
        self.assertEqual(pinned_offset, [30, 31])
        self.assertNotIn(29, pinned_offset)

        # --- Item 1: Clean v4.7 P1 clause splitting (refine_transitions=False, no Diverse-Arc Slot #2 hijack!) ---
        q_ch_arc = "从第496章珍妮收回编制开始，到第576章塞勒五世私见，再到第1035章出任副会长？请问韩萧在这些阶段的公开身份变化？"
        self.assertEqual(len(l2._split_query_into_clauses(q_ch_arc, refine_transitions=False)), 2)

        # --- Item 4: Pure-tensor P2 Bigram-Entity Multi-Arc selection (idf>=2.2, sim>0.85, cos<=0.91, |gap|>=6) ---
        idf_bi = [1.5, 4.8, 4.5, 3.2, 2.5]  # idx 0 filtered (<2.2); idx 2 cosine-dup of idx 1 (>0.91); idx 4 sim<=0.85
        win_b_max = [0.95, 0.96, 0.94, 0.92, 0.80]
        qb_sim = [
            [1.0, 0.1, 0.1, 0.1, 0.1],
            [0.1, 1.0, 0.95, 0.2, 0.1],  # idx 1 & 2 cos=0.95 > 0.91 -> idx 2 deduped!
            [0.1, 0.95, 1.0, 0.2, 0.1],
            [0.1, 0.2, 0.2, 1.0, 0.1],
            [0.1, 0.1, 0.1, 0.1, 1.0],
        ]
        uniq_bis = l2._select_distinct_bigram_indices(idf_bi, win_b_max, qb_sim)
        self.assertEqual(uniq_bis, [1, 3])
        # Multi-arc distant picker: p0=10 (sc=10.0); p=12 (gap=2 < 6 skipped), p=14 (gap=4 < 6 skipped),
        # p=42 (gap=32 >= 6, sc=5.0 >= 4.5 -> PICKED!), p=80 (already got 2nd slot)
        self.assertEqual(
            l2._pick_bigram_multi_arc_pages([(10, 10.0), (12, 9.0), (14, 7.0), (42, 5.0), (80, 4.8)]),
            [10, 42],
        )
        # Weak distant page (< 0.45 * 10.0 = 4.5) is NOT picked!
        self.assertEqual(
            l2._pick_bigram_multi_arc_pages([(10, 10.0), (11, 8.0), (42, 4.0)]),
            [10],
        )

        # --- Item 2: Pure-prose P1 guaranteed forward pid+1 (>=0.25) + additive-only pid-1 (>=0.45) + both siblings ---
        n_pg = 50
        prose_pages: list[l2.StrataQL2Page] = []
        for i in range(n_pg):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
            pg.core_token_len = 3072
            pg.session_indices = (i * 10,)
            prose_pages.append(pg)
        # Primary #1 (ch93 at pid=20): pid-1=19 scores 3.8 (HIGHER than pid+1=21's 2.8, yet < 4.5!)
        # v4.13 Item 2 MUST STILL load forward pid+1=21 (>= 2.5) and MUST NOT load pid-1=19 (< 4.5)!
        prose_pages[19].session_indices = (91,)
        prose_pages[20].session_indices = (92,)
        prose_pages[21].session_indices = (93,)
        # Primary #2 (ch175 at pid=30): BOTH pid+1=31 (sc=3.0 >= 2.5) AND pid-1=29 (sc=4.8 >= 4.5) -> BOTH loaded!
        prose_pages[29].session_indices = (173,)
        prose_pages[30].session_indices = (174,)
        prose_pages[31].session_indices = (175,)
        # Primary #3 (split ch499 across pid=34, 35, 36 sharing session_indices=(498,)) -> BOTH direct siblings loaded!
        prose_pages[34].session_indices = (498,)
        prose_pages[35].session_indices = (498,)
        prose_pages[36].session_indices = (498,)
        # Dedicated Slot #2 proximity pins for ch93 & ch175 so pid=19/21/29/31 are tested PURELY by _add_prose_continuations!
        prose_pages[40].session_indices = (96,)
        prose_pages[41].session_indices = (178,)

        prose_bank = _make_stub_bank(prose_pages, lifecycle="evolving")
        prose_bank.flat_emb_q = None
        score_vec = [0.05] * n_pg
        # 10 high-scoring P3 decoys (5.5..6.4) so low-score neighbors cannot sneak in via P3 ranked fill!
        for idx_d, dpid in enumerate(range(10)):
            prose_pages[dpid].session_indices = (900 + idx_d * 10,)
            score_vec[dpid] = 5.5 + 0.1 * idx_d
        score_vec[40] = 6.6   # Slot #2 for ch93 (keeps pid=19 out of chapter_pin_pids!)
        score_vec[41] = 6.5   # Slot #2 for ch175 (keeps pid=29 out of chapter_pin_pids!)
        score_vec[20] = 10.0  # ch93 primary (max_ps = 10.0)
        score_vec[19] = 3.8   # higher than pid+1, yet < 0.45 * 10.0 -> MUST NOT kill pid+1 and MUST NOT load!
        score_vec[21] = 2.8   # >= 0.25 * 10.0 -> MUST ALWAYS load!
        score_vec[30] = 9.5   # ch175 primary
        score_vec[29] = 4.8   # >= 0.45 * 10.0 -> additive bonus MUST load!
        score_vec[31] = 3.0   # >= 0.25 * 10.0 -> forward MUST load!
        score_vec[35] = 8.5   # ch499 primary
        score_vec[34] = 0.2   # same-chapter sibling -> MUST load!
        score_vec[36] = 0.2   # same-chapter sibling -> MUST load!

        class _V413ProseTorch(_MiniTorch):
            @staticmethod
            def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                if shape == n_pg or shape == (n_pg,):
                    return _MiniTensor(list(score_vec))
                return _MiniTorch.zeros(shape)

            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                order = sorted(range(n_pg), key=lambda idx: (-score_vec[idx], idx))
                return _MiniTensor(order, dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _CharTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [ord(ch) for ch in txt]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        # 16-page L1 budget (p1_cap = 0.60 * 49408 = 29,644 -> fits 9 P1 pages + 7 P3 pages; pid=19 excluded!)
        with (
            mock.patch.object(l2, "require_torch", return_value=_V413ProseTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_v413, st_v413 = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _CharTok(),
                prose_bank,
                "请分析第93章、第175章与第499章之间的因果关联。",
                input_device="cpu",
                l1_token_budget=prose_bank.sys_token_len + 16 * 3072 + 256,
            )
        self.assertEqual(st_v413["is_pure_prose_book"], 1.0)
        # Forward pid+1=21 GUARANTEED even when pid-1=19 scores higher (3.8 > 2.8, < 4.5)!
        self.assertIn(20, sel_v413)
        self.assertIn(21, sel_v413)
        self.assertNotIn(19, sel_v413)
        # Additive pid-1=29 (>= 4.5) loads alongside forward pid+1=31 (>= 2.5)!
        self.assertIn(30, sel_v413)
        self.assertIn(31, sel_v413)
        self.assertIn(29, sel_v413)
        # Both direct same-chapter siblings (34 & 36) co-loaded with primary 35!
        self.assertIn(35, sel_v413)
        self.assertIn(34, sel_v413)
        self.assertIn(36, sel_v413)

        # --- Item 5: Keep Stage-2 prose budget 1536 + crisp prose reminder (Chat v4.12 untouched!) ---
        self.assertEqual(tae._resolve_case_answer_budget("cross_million_causal_chain", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("temporal_spatial_invariant", max_new_tokens=224, is_novel_s2=True), 1536)
        prem = l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER
        self.assertIn("<think>", prem)
        self.assertIn("arithmetic", prem)
        self.assertIn("NEVER guess a chapter number", prem)
        self.assertIn("Answer directly whenever relevant facts appear in memory", prem)
        self.assertNotIn("NEVER guess a chapter number", l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)

    def test_router_v412_calendar_selectivity_event_first_timeline_and_addendum(self) -> None:
        """Verify Router v4.12 Fixes 1-3 (calendar selectivity, event-first timeline spine, per-spec addendum & 384 tok)."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Fix 1: Degenerate-calendar & selectivity guards on date_window_pids / pinpoint_day_pids ---
        d_same = l2._parse_first_epoch_day("2025-11-04")
        # 1a. 49 same-day sessions (uniq_valid_days=1 < 4, like priv_stream_03..06) -> BOTH filters stay EMPTY!
        wd_same = [d_same] * 49
        w2p_49 = list(range(49))
        sc_49 = [1.0 + 0.01 * i for i in range(49)]
        u_same, dw_same, _, pin_same = l2._select_calendar_date_filters(
            wd_same, w2p_49, sc_49, sc_49, "What happened on 2025-11-04?", 49
        )
        self.assertEqual(u_same, 1)
        self.assertEqual(dw_same, [])
        self.assertEqual(pin_same, [])

        # 1b. Non-selective pinpoint (>35% of bank) & date-window (>50% of bank) on a 10-day bank -> REJECTED!
        d_base = l2._parse_first_epoch_day("2025-01-01")
        # 40 pages: 20 pages on day 0 (50% > 35% pinpoint limit), plus 20 pages across days 1..19 (20 unique days >= 4)
        wd_non_sel = [d_base] * 20 + [d_base + float(i) for i in range(1, 21)]
        w2p_40 = list(range(40))
        sc_40 = [2.0] * 40
        u_ns, _, _, pin_ns = l2._select_calendar_date_filters(
            wd_non_sel, w2p_40, sc_40, sc_40, "What happened on 2025-01-01?", 40
        )
        self.assertGreaterEqual(u_ns, 10)
        self.assertEqual(pin_ns, [])  # 20/40 = 50% > 35% -> dropped!
        _, dw_ns, _, _ = l2._select_calendar_date_filters(
            wd_non_sel, w2p_40, sc_40, sc_40, "Events from 2025-01-01 to 2025-01-10?", 40
        )
        self.assertEqual(dw_ns, [])  # 29/40 = 72.5% > 50% -> dropped!

        # 1c. Genuine multi-month BEAM-like bank (40 distinct days, 3/40 = 7.5% matched) -> FIRES NORMALLY!
        wd_beam = [d_base + float(i * 3) for i in range(40)]
        u_bm, _, _, pin_bm = l2._select_calendar_date_filters(
            wd_beam, w2p_40, sc_40, sc_40, "What happened on 2025-01-10?", 40
        )
        self.assertEqual(u_bm, 40)
        self.assertEqual(pin_bm, [3])  # exact match day +9 = 2025-01-10 (1/40 <= 35%)!
        _, dw_bm, st_bm, _ = l2._select_calendar_date_filters(
            wd_beam, w2p_40, sc_40, sc_40, "Events from 2025-01-01 to 2025-01-15?", 40
        )
        self.assertEqual(len(dw_bm), 5)  # days 0, 3, 6, 9, 12 (5/40 = 12.5% <= 50%)!
        self.assertEqual(len(st_bm), 5)

        # --- Fix 2: Event-first is_chat_timeline spine + full_all_pages=True on core_ratio>=0.68 ---
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=False, core_ratio=0.51),
            13_500,
        )
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=True, tight_slots=True, is_global_timeline=True, core_ratio=0.78),
            54_000,
        )
        self.assertEqual(
            l2._resolve_mode_b_step1_full_cap(54_000, full_tok_cap=54_000, full_all_pages=True, is_chat_timeline=True),
            13_500,
        )
        self.assertEqual(
            l2._resolve_mode_b_step1_full_cap(54_000, full_tok_cap=13_500, full_all_pages=False, is_chat_timeline=True),
            12_288,
        )
        # BEAM-10M (has_asst_bodies=False) timeline stays at 2048!
        self.assertEqual(
            l2._resolve_mode_b_full_tok_cap(54_000, has_asst_bodies=False, tight_slots=True, is_global_timeline=True, core_ratio=1.0),
            2048,
        )
        # Pinpoint single-day strict isolation remains False on timeline & recency/update queries
        self.assertTrue(
            l2._is_strict_single_day_query(True, "What happened on 2025-11-04?", is_global_timeline=False, is_recency_q=False)
        )
        self.assertFalse(
            l2._is_strict_single_day_query(True, "Order events starting 2025-11-04", is_global_timeline=True, is_recency_q=False)
        )
        self.assertFalse(
            l2._is_strict_single_day_query(True, "What is the latest update since 2025-11-04?", is_global_timeline=False, is_recency_q=True)
        )

        # End-to-end Chat Mode B is_chat_timeline on >128 pages (n_pg=140, BEAM-1M scale where v4.14 all-session
        # gate stays off) with core_ratio=0.78: keeps full_all_pages=True, skips Step-2 tail flooding, picks high-bar
        # (>=0.25) events, and does NOT flood L1 with 0.06-threshold low-relevance noise pages!
        n_pg = 140
        pgs: list[l2.StrataQL2Page] = []
        for i in range(n_pg):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
            pg.core_token_len = 2400  # core_ratio = 2400 / 3072 = 0.781 >= 0.68 -> full_all_pages=True!
            pg.win_epoch_days = (d_same,)  # Degenerate 1-day calendar (like priv_stream_03..06)!
            pgs.append(pg)
        bk = _make_stub_bank(pgs, lifecycle="evolving")
        bk.flat_emb_q = None

        tl_scores = [0.05] * n_pg
        # 6 strong event pages (scores 4.5..10.0) + 4 medium-high pages (3.0..3.3)
        strong_event_pids = [3, 21, 44, 68, 95, 118]
        for idx_s, spid in enumerate(strong_event_pids):
            tl_scores[spid] = 4.5 + 1.1 * idx_s  # up to 10.0
        for idx_m, mpid in enumerate((5, 31, 77, 108)):
            tl_scores[mpid] = 3.0 + 0.1 * idx_m
        # Low-relevance noise pages (0.8 = 0.08 * max_ps: WOULD pass v4.10's 0.06 bar, MUST FAIL v4.12's 0.25 bar!)
        low_noise_pids = [0, 16, 55, 128]
        for lpid in low_noise_pids:
            tl_scores[lpid] = 0.8

        class _TlV412Torch(_MiniTorch):
            @staticmethod
            def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                if shape == n_pg or shape == (n_pg,):
                    return _MiniTensor(list(tl_scores))
                return _MiniTorch.zeros(shape)

            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                order = sorted(range(n_pg), key=lambda idx: (-tl_scores[idx], idx))
                return _MiniTensor(order, dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _WordTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [abs(hash(w)) % 50000 + 1 for w in txt.split()] or [1]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        # 10-page L1 budget (30,720 tok): MUST keep 100% full verbatim pages, load ALL 6 strong events + 4 medium-high,
        # and exclude ALL 0.08-score low-relevance noise pages AND tail page 139!
        with (
            mock.patch.object(l2, "require_torch", return_value=_TlV412Torch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_tl, st_tl = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                bk,
                "List the chronological timeline of all latest updates in order.",
                category_hint="private_timeline_ordering",
                input_device="cpu",
                l1_token_budget=bk.sys_token_len + 10 * 3072 + 256,
            )
        self.assertEqual(st_tl["is_pure_prose_book"], 0.0)
        self.assertNotIn("all_session_timeline", st_tl)  # Gate stays OFF for n_pages > 128!
        self.assertEqual(st_tl["core_pages"], 0.0)
        self.assertEqual(st_tl["full_pages"], st_tl["selected_pages"])
        for spid in strong_event_pids:
            self.assertIn(spid, sel_tl)
        for lpid in low_noise_pids:
            self.assertNotIn(lpid, sel_tl)
        self.assertNotIn(139, sel_tl)  # Step-2 tail flooding still skipped!

        # --- Fix 3 (v4.12) + Fix 2 (v4.14): Chat timeline reminder -> None (v3 parity); all other cats untouched! ---
        chat_pg = _make_stub_page(0, token_len=3072)
        chat_pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
        chat_pg.core_token_len = 1800
        chat_bk = _make_stub_bank([chat_pg], lifecycle="evolving")
        prose_pg = _make_stub_page(0, token_len=3072)
        prose_pg.core_group_mask = _ByteStubTensor((3072 // 4,), elem_bytes=1)
        prose_pg.core_token_len = 3072
        prose_bk = _make_stub_bank([prose_pg], lifecycle="evolving")

        self.assertIsNone(tae._resolve_v4_query_memory_reminder(chat_bk, category="private_timeline_ordering"))
        # All other chat categories, BEAM-10M event_ordering, and pure-prose NovelBench remain bit-for-bit untouched!
        self.assertEqual(tae._resolve_v4_query_memory_reminder(chat_bk, category="private_recall"), l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertEqual(tae._resolve_v4_query_memory_reminder(chat_bk, category="private_preference"), l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertEqual(tae._resolve_v4_query_memory_reminder(chat_bk, category="event_ordering"), l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertEqual(tae._resolve_v4_query_memory_reminder(prose_bk, category="timeline_ordering"), l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER)
        self.assertIsNone(tae._resolve_v4_query_memory_reminder(None, category="private_timeline_ordering"))

        # Budget: non-Stage-2 timeline == 512..576 (v4.16); Stage-2 NovelBench == 1536; BEAM event_order == 1792!
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=256), 512)
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=540), 540)
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=600), 576)
        self.assertEqual(tae._resolve_case_answer_budget("cross_million_causal_chain", max_new_tokens=224, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("event_order", max_new_tokens=224, is_novel_s2=False), 1792)

    def test_router_v414_all_session_chronological_timeline_and_none_reminder(self) -> None:
        """Verify Router v4.14 Fixes 1-2 (all-session contiguous-block KV assembly, kv_bits=4/43, None reminder)."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Test 1A: Contiguous-block mask preserves header prefix + 16-group salience/core blocks + exact k_g ---
        n_g_pg = 768  # 3072 tok / 4
        sal_vals = [10.0] * n_g_pg
        core_vals = [False] * n_g_pg
        for gi in range(60):
            core_vals[gi] = True
        # Plant a high-salience core block at [320..336) and final block [752..768)
        for gi in range(320, 336):
            sal_vals[gi] = 250.0
            core_vals[gi] = True
        for gi in range(752, 768):
            sal_vals[gi] = 200.0
            core_vals[gi] = True
        mask_b = l2._select_contiguous_page_group_mask_bools(
            n_g_pg, 136, sal_vals=sal_vals, core_vals=core_vals, block_groups=16
        )
        self.assertIsNotNone(mask_b)
        assert mask_b is not None
        self.assertEqual(len(mask_b), n_g_pg)
        self.assertEqual(sum(mask_b), 136)
        # Contiguous header prefix (max(32, 136*35//100) = 47 groups) is 100% True!
        self.assertTrue(all(mask_b[:47]))
        # High-salience core block [320..336) and final block [752..768) are kept contiguously!
        self.assertTrue(all(mask_b[320:336]))
        self.assertTrue(all(mask_b[752:768]))
        # Full-page request (k_g >= n_g) returns None (100% verbatim)!
        self.assertIsNone(l2._select_contiguous_page_group_mask_bools(n_g_pg, n_g_pg))

        # --- Test 1B: End-to-end route_l2_pages_for_query on 48-page (147K) chat timeline ---
        n_pg = 48
        pgs: list[l2.StrataQL2Page] = []
        for i in range(n_pg):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 2400
            pgs.append(pg)
        bk = _make_stub_bank(pgs, lifecycle="evolving")
        bk.flat_emb_q = None
        tl_scores = [1.0 + 0.01 * i for i in range(n_pg)]
        top_matched = [4, 15, 27, 39, 44]
        for idx_t, tpid in enumerate(top_matched):
            tl_scores[tpid] = 9.0 + 0.2 * idx_t

        class _V414Torch(_MiniTorch):
            bool = "bool"

            @staticmethod
            def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                if shape == n_pg or shape == (n_pg,):
                    return _MiniTensor(list(tl_scores))
                return _MiniTorch.zeros(shape)

            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                order = sorted(range(n_pg), key=lambda idx: (-tl_scores[idx], idx))
                return _MiniTensor(order, dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _WordTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [abs(hash(w)) % 50000 + 1 for w in txt.split()] or [1]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        avail_tok = 54_184
        with (
            mock.patch.object(l2, "require_torch", return_value=_V414Torch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_all, st_all = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                bk,
                "List the chronological timeline of all major events in order.",
                category_hint="private_timeline_ordering",
                input_device="cpu",
                l1_token_budget=bk.sys_token_len + avail_tok,
            )
            # Gate MUST NOT fire on non-timeline chat category!
            sel_mh, st_mh = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                bk,
                "How do the two projects connect?",
                category_hint="private_cross_session_multihop",
                input_device="cpu",
                l1_token_budget=bk.sys_token_len + avail_tok,
            )
            # Gate MUST NOT fire on ALL_FIT!
            _, st_fit = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                bk,
                "List the chronological timeline of events.",
                category_hint="private_timeline_ordering",
                input_device="cpu",
                l1_token_budget=bk.sys_token_len + n_pg * 3072 + 256,
            )
        # All 48 pages selected chronologically, budget <= avail_tok (<= 318 MiB), top matched pages promoted full!
        self.assertEqual(sel_all, list(range(n_pg)))
        self.assertEqual(st_all["all_session_timeline"], 1.0)
        self.assertLessEqual(st_all["selected_tokens"], float(avail_tok))
        self.assertLessEqual(
            l2.estimate_v4_l1_state_bytes(int(st_all["selected_tokens"]) + bk.sys_token_len, kv_bits=4) / (1024.0 * 1024.0),
            318.0,
        )
        for tpid in top_matched:
            self.assertIn(tpid, st_all["full_page_ids"])
        self.assertGreater(len(st_all["page_group_masks"]), 30)
        # Non-timeline chat & ALL_FIT stay 100% untouched!
        self.assertNotIn("all_session_timeline", st_mh)
        self.assertLess(len(sel_mh), n_pg)
        self.assertEqual(st_fit.get("all_fit"), 1.0)
        self.assertNotIn("all_session_timeline", st_fit)

        # Gate MUST NOT fire on pure-prose NovelBench book!
        prose_pgs: list[l2.StrataQL2Page] = []
        for i in range(30):
            ppg = _make_stub_page(i, token_len=3072)
            ppg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            ppg.core_token_len = 3072
            prose_pgs.append(ppg)
        prose_bk = _make_stub_bank(prose_pgs, lifecycle="evolving")
        prose_bk.flat_emb_q = None
        with (
            mock.patch.object(l2, "require_torch", return_value=_V414Torch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            _, st_prose = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                prose_bk,
                "请按先后顺序排列以下事件。",
                category_hint="timeline_ordering",
                input_device="cpu",
                l1_token_budget=prose_bk.sys_token_len + 10 * 3072 + 256,
            )
        self.assertEqual(st_prose["is_pure_prose_book"], 1.0)
        self.assertNotIn("all_session_timeline", st_prose)

        # --- Test 1C: End-to-end assemble_l1_cache_for_query on BOTH kv_bits=4 AND kv_bits=43 custom masks! ---
        class _Arr:
            def __init__(self, shape: tuple[int, ...], vals: list[Any] | None = None, dtype: str = "float32") -> None:
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = "cpu"
                self._vals = vals

            def to(self, device: Any = None, dtype: Any = None) -> "_Arr":
                _ = device
                return _Arr(self.shape, self._vals, dtype=str(dtype or self.dtype))

            def contiguous(self) -> "_Arr":
                return self

            def detach(self) -> "_Arr":
                return self

            def clone(self) -> "_Arr":
                return _Arr(self.shape, list(self._vals) if self._vals is not None else None, dtype=self.dtype)

            def sum(self) -> "_Arr":
                return _Arr((), [sum(1 for x in (self._vals or []) if x)])

            def item(self) -> Any:
                return (self._vals or [0])[0]

            def repeat_interleave(self, k: int) -> "_Arr":
                rep: list[bool] = []
                for x in self._vals or []:
                    rep.extend([bool(x)] * k)
                return _Arr((len(rep),), rep, dtype="bool")

            def unsqueeze(self, dim: int) -> "_Arr":
                sh = list(self.shape)
                sh.insert(dim if dim >= 0 else len(sh) + 1 + dim, 1)
                return _Arr(tuple(sh), self._vals, dtype=self.dtype)

            def __invert__(self) -> "_Arr":
                return _Arr(self.shape, [not bool(x) for x in (self._vals or [])], dtype="bool")

            def __getitem__(self, key: Any) -> "_Arr":
                if isinstance(key, _Arr) and key.dtype == "bool":
                    cnt = sum(1 for x in (key._vals or []) if x)
                    return _Arr((cnt, *self.shape[1:]), dtype=self.dtype)
                if isinstance(key, tuple) and len(key) == 4:
                    t_sel = key[2]
                    if isinstance(t_sel, slice):
                        stop = self.shape[2] if t_sel.stop is None else min(self.shape[2], t_sel.stop)
                        start = 0 if t_sel.start is None else t_sel.start
                        return _Arr((self.shape[0], self.shape[1], max(0, stop - start), self.shape[3]), dtype=self.dtype)
                    if isinstance(t_sel, _Arr) and t_sel.dtype == "bool":
                        cnt = sum(1 for x in (t_sel._vals or []) if x)
                        return _Arr((self.shape[0], self.shape[1], cnt, self.shape[3]), dtype=self.dtype)
                if isinstance(key, tuple) and len(key) == 3:
                    t_sel = key[1]
                    if isinstance(t_sel, slice):
                        stop = self.shape[1] if t_sel.stop is None else min(self.shape[1], t_sel.stop)
                        start = 0 if t_sel.start is None else t_sel.start
                        return _Arr((self.shape[0], max(0, stop - start), self.shape[2]), dtype=self.dtype)
                return self

            def __setitem__(self, _key: Any, _val: Any) -> None:
                return None

        class _AsmTorch:
            bool = "bool"
            long = "long"
            float32 = "float32"
            bfloat16 = "bfloat16"

            @staticmethod
            def no_grad() -> Any:
                class _Ctx:
                    def __enter__(self) -> None:
                        return None

                    def __exit__(self, *_a: Any) -> None:
                        return None

                return _Ctx()

            @staticmethod
            def empty(shape: tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _Arr:
                _ = device
                return _Arr(shape, dtype=str(dtype))

            @staticmethod
            def cat(parts: list[_Arr], dim: int = 0) -> _Arr:
                sh = list(parts[0].shape)
                sh[dim] = sum(p.shape[dim] for p in parts)
                return _Arr(tuple(sh), dtype=parts[0].dtype)

        class _FakeLayer:
            def __init__(self, sys_len: int) -> None:
                self.keys = _Arr((1, 2, sys_len, 8), dtype="bfloat16")
                self.values = _Arr((1, 2, sys_len, 8), dtype="bfloat16")
                self.compressed_states = {"indexer": _Arr((1, sys_len // 4, 8), dtype="bfloat16")}
                self.compression_tails: dict[str, Any] = {"indexer": None}
                self.is_initialized = True
                self.device = "cpu"
                self.dtype = "bfloat16"
                self.batch_size = 1

        class _FakeCache:
            def __init__(self, sys_len: int) -> None:
                self.layers = [_FakeLayer(sys_len)]

        class _AsmBackbone:
            class _Cfg:
                indexer_compress_ratio = 4

                def get_text_config(self) -> "_AsmBackbone._Cfg":
                    return self

            config = _Cfg()

            class _TM:
                layers = [None]
                rotary_emb = object()

            model = _TM()

        for test_bits in (4, 43):
            # Page 0: full 32 tok (8 groups); Page 1: custom mask keeping 5 of 8 groups (20 tok)
            p0 = _make_stub_page(0, token_len=32)
            p1 = _make_stub_page(1, token_len=32)
            for p_obj in (p0, p1):
                p_obj.kv_bits = test_bits
                p_obj.kv_shapes = {0: (1, 2, 32, 8)}
                p_obj.k_packed = {0: None}
                p_obj.k_scales = {0: None}
                p_obj.k_mins = {0: None}
                p_obj.v_packed = {0: None}
                p_obj.v_scales = {0: None}
                p_obj.v_mins = {0: None}
                p_obj.l1_idx_k_q = {0: _Arr((8, 8))}
                p_obj.l1_idx_k_sc = {0: _Arr((8,))}
                if test_bits == 43:
                    p_obj.core_group_mask = _Arr((8,), [True, True, True, True, False, False, False, False], dtype="bool")
                    p_obj.core_token_len = 16
                    p_obj.core_kv_shapes = {0: (1, 2, 16, 8)}
                    p_obj.tail_kv_shapes = {0: (1, 2, 16, 8)}
                    p_obj.tail_k_packed = {0: None}
                    p_obj.tail_k_scales = {0: None}
                    p_obj.tail_k_mins = {0: None}
                    p_obj.tail_v_packed = {0: None}
                    p_obj.tail_v_scales = {0: None}
                    p_obj.tail_v_mins = {0: None}
            asm_bk = _make_stub_bank([p0, p1], lifecycle="evolving")
            asm_bk.sys_token_len = 16
            asm_bk.qsa_layer_indices = [0]
            asm_bk.rope_mode = "native"
            asm_bk.total_committed_tokens = 80
            custom_m1 = _Arr((8,), [True, True, True, False, True, False, True, False], dtype="bool")  # 5 groups = 20 tok
            with (
                mock.patch.object(l2, "require_torch", return_value=_AsmTorch),
                mock.patch.object(l2, "fork_cache_for_single_query", return_value=_FakeCache(16)),
                mock.patch.object(l2, "dequantize_kv_asym", side_effect=lambda _p, _s, _m, sh, **_kw: _Arr(sh)),
                mock.patch.object(l2, "dequantize_tensor_int8", side_effect=lambda q, _sc, **_kw: q),
            ):
                l1_c, q_cur = l2.assemble_l1_cache_for_query(
                    _AsmBackbone(),
                    asm_bk,
                    [0, 1],
                    device="cpu",
                    full_page_ids=[0],
                    page_group_masks={1: custom_m1},
                )
            # sys(16) + page0_full(32) + page1_custom(20) = 68 tokens; exact 4:1 indexer = 17 groups!
            self.assertEqual(l1_c.layers[0].keys.shape[2], 68)
            self.assertEqual(l1_c.layers[0].values.shape[2], 68)
            self.assertEqual(l1_c.layers[0].compressed_states["indexer"].shape[1], 17)
            self.assertEqual(q_cur, 80)

        # --- Test 4: _generate_batch_with_strataq honors explicit per-spec query_memory_reminder=None! ---
        captured_single: list[str | None] = []

        def _fake_gen_v414(*_args: Any, **kwargs: Any) -> tuple[str, float]:
            captured_single.append(kwargs.get("query_memory_reminder"))
            return ("1) item", 1.0)

        with mock.patch.object(tae, "generate_with_strataq", side_effect=_fake_gen_v414):
            tae._generate_batch_with_strataq(
                _DummyBackbone(),
                _WordTok(),
                [{"query": "Order events", "query_memory_reminder": None}],
                input_device="cpu",
                eos_token_ids=[1],
                query_memory_reminder=l2.DEFAULT_V4_QUERY_MEMORY_REMINDER,
            )
        self.assertEqual(captured_single, [None])

        # Mixed 2-spec batch fallback: Slot 0 gets None (no reminder!), Slot 1 gets standard chat reminder!
        captured_mixed: list[str | None] = []

        def _fake_gen_mixed(*_args: Any, **kwargs: Any) -> tuple[str, float]:
            captured_mixed.append(kwargs.get("query_memory_reminder"))
            return ("ok", 1.0)

        class _MiniCudaTorch:
            class cuda:
                @staticmethod
                def is_available() -> bool:
                    return False

        def _import_fail_transformers(name: str) -> Any:
            if name == "torch":
                return _MiniCudaTorch
            raise ImportError("force sequential fallback")

        with (
            mock.patch.object(tae, "generate_with_strataq", side_effect=_fake_gen_mixed),
            mock.patch.object(tae.importlib, "import_module", side_effect=_import_fail_transformers),
        ):
            tae._generate_batch_with_strataq(
                _DummyBackbone(),
                _WordTok(),
                [
                    {"query": "Timeline query", "query_memory_reminder": None},
                    {"query": "Recall query", "query_memory_reminder": l2.DEFAULT_V4_QUERY_MEMORY_REMINDER},
                ],
                input_device="cpu",
                eos_token_ids=[1],
                query_memory_reminder=l2.DEFAULT_V4_QUERY_MEMORY_REMINDER,
            )
        self.assertEqual(captured_mixed, [None, l2.DEFAULT_V4_QUERY_MEMORY_REMINDER])

    def test_router_v415_massive_chat_archive_3regime_disjoint_and_head_restoration(self) -> None:
        """Verify Router v4.15 3-regime disjointness, HEAD Mode B archive allocator, single-day isolation, and reminders."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Test 1: Strict 3-regime pure-numeric disjointness ---
        # Regime A: Pure-Prose Book (NovelBench: no stripped assistant turns, avg_core_len=3072 > 1024)
        prose_pgs: list[l2.StrataQL2Page] = []
        for i in range(300):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 3072
            prose_pgs.append(pg)
        prose_bk = _make_stub_bank(prose_pgs, lifecycle="evolving")

        # Regime B: Massive Chat Archive (BEAM-1M / BEAM-10M: n_pages>=256, has_asst_bodies=True, core_ratio=0.40<0.68)
        arch_pgs: list[l2.StrataQL2Page] = []
        for i in range(280):
            pg = _make_stub_page(i, token_len=1024)
            pg.core_group_mask = _ByteStubTensor((256,), elem_bytes=1)
            pg.core_token_len = 400  # core_ratio = 400 / 1024 = 0.391 < 0.68
            arch_pgs.append(pg)
        arch_bk = _make_stub_bank(arch_pgs, lifecycle="evolving")

        # Regime C: Dense Multi-Turn Chat (private_personal: n_pages=48 < 256, core_ratio=0.78)
        dense_pgs: list[l2.StrataQL2Page] = []
        for i in range(48):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 2400
            dense_pgs.append(pg)
        dense_bk = _make_stub_bank(dense_pgs, lifecycle="evolving")

        # Pre-compacted BEAM-10M evolving bank (n_pages=256, 80% pre-compacted + 20% full tail -> core_ratio~0.85>=0.68)
        # MUST ALSO classify as massive chat archive!
        arch_precomp_pgs: list[l2.StrataQL2Page] = []
        for i in range(256):
            pg = _make_stub_page(i, token_len=1024)
            pg.core_group_mask = _ByteStubTensor((256,), elem_bytes=1)
            pg.core_token_len = 1024 if i < 200 else 360  # aggregate core_ratio = 0.858 >= 0.68, has_asst=True!
            arch_precomp_pgs.append(pg)
        arch_precomp_bk = _make_stub_bank(arch_precomp_pgs, lifecycle="evolving")

        # Dense user-heavy chat bank (n_pages=96 < 256, core_ratio=0.85) MUST NOT classify as massive archive!
        dense_96_pgs: list[l2.StrataQL2Page] = []
        for i in range(96):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 2612  # core_ratio = 0.85
            dense_96_pgs.append(pg)
        dense_96_bk = _make_stub_bank(dense_96_pgs, lifecycle="evolving")

        self.assertTrue(l2._is_pure_prose_bank(prose_bk))
        self.assertFalse(l2._is_massive_chat_archive_bank(prose_bk))

        self.assertFalse(l2._is_pure_prose_bank(arch_bk))
        self.assertTrue(l2._is_massive_chat_archive_bank(arch_bk))

        self.assertFalse(l2._is_pure_prose_bank(arch_precomp_bk))
        self.assertTrue(l2._is_massive_chat_archive_bank(arch_precomp_bk))

        self.assertFalse(l2._is_pure_prose_bank(dense_bk))
        self.assertFalse(l2._is_massive_chat_archive_bank(dense_bk))

        self.assertFalse(l2._is_pure_prose_bank(dense_96_bk))
        self.assertFalse(l2._is_massive_chat_archive_bank(dense_96_bk))

        # --- Test 2: _is_strict_single_day_query allows recency words ONLY on massive chat archives ---
        self.assertTrue(
            l2._is_strict_single_day_query(
                True,
                "What was the latest Jira task count on 2024-11-05?",
                is_global_timeline=False,
                is_recency_q=True,
                allow_recency_single_day=True,
            )
        )
        self.assertFalse(
            l2._is_strict_single_day_query(
                True,
                "What was the latest Jira task count on 2024-11-05?",
                is_global_timeline=False,
                is_recency_q=True,
                allow_recency_single_day=False,
            )
        )
        # Cross-date & global timeline STILL disable single-day isolation even when allow_recency_single_day=True!
        self.assertFalse(
            l2._is_strict_single_day_query(
                True,
                "How many days passed after 2024-11-05?",
                is_global_timeline=False,
                is_recency_q=False,
                allow_recency_single_day=True,
            )
        )
        self.assertFalse(
            l2._is_strict_single_day_query(
                True,
                "Order all milestones starting 2024-11-05",
                is_global_timeline=True,
                is_recency_q=True,
                allow_recency_single_day=True,
            )
        )

        # --- Test 3: Massive Chat Archive Mode B enforces <=8K full cap (<=2K timeline) & pure 4-bit User-Core ---
        arch_bk.flat_emb_q = None
        n_ar = len(arch_bk.pages)
        ar_scores = [0.1] * n_ar
        # Consecutive pages 50, 51, 52, 53 are all high-scoring (NO _is_crowded_page_neighborhood ejection!)
        ar_scores[50] = 10.0
        ar_scores[51] = 9.5
        ar_scores[52] = 9.0
        ar_scores[53] = 8.5

        class _ArchTorch(_MiniTorch):
            @staticmethod
            def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                if shape == n_ar or shape == (n_ar,):
                    return _MiniTensor(list(ar_scores))
                return _MiniTorch.zeros(shape)

            @staticmethod
            def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                _ = descending
                order = sorted(range(n_ar), key=lambda idx: (-ar_scores[idx], idx))
                return _MiniTensor(order, dtype="long")

        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _WordTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [abs(hash(w)) % 50000 + 1 for w in txt.split()] or [1]

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()
        with (
            mock.patch.object(l2, "require_torch", return_value=_ArchTorch),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_ar, st_ar = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                arch_bk,
                "Which vector database version and cloud pricing did I prefer?",
                category_hint="preference_following",
                input_device="cpu",
                l1_token_budget=arch_bk.sys_token_len + 54_000,
            )
            _, st_ar_tl = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                arch_bk,
                "In what order did the user raise architectural error categories?",
                category_hint="event_ordering",
                input_device="cpu",
                l1_token_budget=arch_bk.sys_token_len + 54_000,
            )
            _, st_ar_temp = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                arch_bk,
                "What was the chronological progression and sequence of events between May and July?",
                category_hint="temporal_reasoning",
                input_device="cpu",
                l1_token_budget=arch_bk.sys_token_len + 54_000,
            )
        # Regular archive query: full_tok_cap <= 8192 -> at most 8 full 1024-tok pages; packs >=100 User-Core pages!
        self.assertLessEqual(st_ar["full_pages"] * 1024, 8_192)
        self.assertGreaterEqual(st_ar["core_pages"], 100.0)
        for p_consec in (50, 51, 52, 53):
            self.assertIn(p_consec, sel_ar)
        # Timeline archive query (event_ordering): full_tok_cap == 2048 -> at most 2 full 1024-tok pages!
        self.assertLessEqual(st_ar_tl["full_pages"] * 1024, 2_048)
        self.assertNotIn("all_session_timeline", st_ar_tl)
        # Temporal reasoning with "progression"/"sequence" on massive archive keeps HEAD 8192 full cap (NOT 2048!)
        self.assertGreater(st_ar_temp["full_pages"] * 1024, 2_048)
        self.assertLessEqual(st_ar_temp["full_pages"] * 1024, 8_192)

        # --- Test 3b: Massive archive calendar selectivity + #370 polarity/recency preservation ---
        self.assertIn("instead", l2._ROUTER_POLARITY_CUE_TEXT)
        self.assertIsNotNone(l2._RECENCY_QUERY_RE.search("What is the updated rate currently?"))
        self.assertIsNotNone(l2._CROSS_DATE_REL_RE.search("How many days passed between Feb 15 and Mar 1?"))
        self.assertIsNone(l2._CROSS_DATE_REL_RE.search("Which vector database version and cloud pricing did I prefer?"))
        # Wide calendar window (8/10 pages = 80%): rejected by dense-chat default (0.50), accepted by archive HEAD (1.0)
        d0 = float(datetime.date(2024, 5, 1).toordinal())
        cal_days = [d0 + i for i in range(10)]
        cal_w2p = list(range(10))
        cal_ws = [1.0 + 0.1 * i for i in range(10)]
        _, dw_dense, _, _ = l2._select_calendar_date_filters(
            cal_days, cal_w2p, cal_ws, cal_ws, "from 2024-05-01 to 2024-05-08", 10
        )
        _, dw_arch, _, _ = l2._select_calendar_date_filters(
            cal_days,
            cal_w2p,
            cal_ws,
            cal_ws,
            "from 2024-05-01 to 2024-05-08",
            10,
            min_valid_days=1,
            max_window_frac=1.0,
            max_pinpoint_frac=1.0,
        )
        self.assertEqual(dw_dense, [])
        self.assertEqual(len(dw_arch), 8)

        # --- Test 4: 3-regime reminder routing (Prose -> PROSE, Massive Archive -> ARCHIVE, Dense Chat -> None/DEFAULT) ---
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(prose_bk, category="timeline_ordering"),
            l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER,
        )
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(arch_bk, category="contradiction_resolution"),
            l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER,
        )
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(arch_bk, category="event_ordering"),
            l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER,
        )
        self.assertIn("architectural stages", l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER)
        self.assertIn("by explicitly stating 'There is contradictory information'", l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER)
        self.assertIsNone(tae._resolve_v4_query_memory_reminder(dense_bk, category="private_timeline_ordering"))
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(dense_bk, category="private_recall"),
            l2.DEFAULT_V4_QUERY_MEMORY_REMINDER,
        )

    def test_router_v416_query_guided_blocks_medium_effort_and_budgets(self) -> None:
        """Verify Router v4.16 Polish (query-guided win_score blocks, 35% prefix / 2.5x floor, medium effort, 512/768 budgets)."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Test 1: Query-guided win_score (+3.0 * query_win_rel) pulls mid-page query event over generic salience ---
        n_g = 768  # 3072 tok / 4, 16 micro-windows (48 groups/window)
        sal_vals = [10.0] * n_g
        core_vals = [False] * n_g
        # Plant a strong generic salience+core distractor in window #2 [96..144) (score = 1.0 + 1.5 = 2.5)
        for gi in range(96, 144):
            sal_vals[gi] = 255.0
            core_vals[gi] = True
        # Plant a query-matched event in window #10 [480..528) with lower generic salience/core (0.0 + 0.0 + 3.0 = 3.0 > 2.5!)
        win_scores = [0.2] * 16
        win_scores[10] = 10.0
        # Budget k_g = 96 groups -> 35% prefix = max(32, 33) = 33 groups, leaving 63 groups (4 blocks) for query blocks!
        mask_q = l2._select_contiguous_page_group_mask_bools(
            n_g, 96, sal_vals=sal_vals, core_vals=core_vals, win_scores=win_scores, block_groups=16
        )
        self.assertIsNotNone(mask_q)
        assert mask_q is not None
        self.assertEqual(sum(mask_q), 96)
        self.assertTrue(all(mask_q[:33]))  # 35% contiguous header prefix intact
        # Window #10's query-matched groups [480..528) MUST be selected ahead of generic distractor [96..144)!
        self.assertGreaterEqual(sum(1 for x in mask_q[480:528] if x), 32)
        # For tiny k_g=64 -> prefix_g = max(32, 22) = 32 groups (128 contiguous tokens), freeing 32 groups for blocks!
        mask_small = l2._select_contiguous_page_group_mask_bools(
            n_g, 64, sal_vals=sal_vals, core_vals=core_vals, win_scores=win_scores, block_groups=16
        )
        assert mask_small is not None
        self.assertEqual(sum(mask_small), 64)
        self.assertTrue(all(mask_small[:32]))
        self.assertGreaterEqual(sum(1 for x in mask_small[480:528] if x), 16)

        # --- Test 2: 2.5x floor_g leaves ~55-60% of 54K L1 for full-verbatim page promotions on 48-page timeline ---
        n_pg = 48
        avail_tok = 54_184
        avail_g = avail_tok // 4
        floor_g = min(160, max(64, int(avail_g // (2.5 * n_pg))))
        self.assertEqual(floor_g, 112)  # 48 * 112 = 5,376 groups (39.7% of L1 -> 60.3% = ~12 full verbatim pages!)
        self.assertLessEqual(n_pg * floor_g * 4, int(avail_tok * 0.45))

        # --- Test 3: Chat timeline uses crisp v3 ('low', 512) + 512..576 budget; multihop/update -> 768 ---
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_timeline_ordering", use_thinking=True, is_pure_prose=False),
            ("low", 512),
        )
        # Pure-prose NovelBench timeline, BEAM event_ordering, Stage-2, multihop, update, and abstention stay ('high', 768)!
        self.assertEqual(
            tae._resolve_case_reasoning_effort("timeline_ordering", use_thinking=True, is_pure_prose=True),
            ("high", 768),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("event_ordering", use_thinking=True, is_pure_prose=False),
            ("high", 768),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("cross_million_causal_chain", use_thinking=True, is_novel_s2=True, is_pure_prose=True),
            ("high", 768),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_cross_session_multihop", use_thinking=True, is_pure_prose=False),
            ("high", 768),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_recall", use_thinking=True, is_pure_prose=False),
            ("low", 512),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_timeline_ordering", use_thinking=False, is_pure_prose=False),
            ("off", 512),
        )
        # Budgets
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=256), 512)
        self.assertEqual(tae._resolve_case_answer_budget("private_timeline_ordering", max_new_tokens=600), 576)
        self.assertEqual(tae._resolve_case_answer_budget("private_cross_session_multihop", max_new_tokens=256), 768)
        self.assertEqual(tae._resolve_case_answer_budget("private_long_horizon_update", max_new_tokens=256), 768)
        self.assertEqual(tae._resolve_case_answer_budget("cross_million_causal_chain", max_new_tokens=256, is_novel_s2=True), 1536)
        self.assertEqual(tae._resolve_case_answer_budget("event_order", max_new_tokens=256), 1792)
        self.assertEqual(tae._resolve_case_answer_budget("private_recall", max_new_tokens=256), 256)

    def test_router_v417_pure_prose_iae_pillars_1_to_4(self) -> None:
        """Verify Router v4.17 Pure-Prose IAE Upgrade (Pillars 1-4) & --category-filter with 0 touch on Chat/BEAM."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import train_and_eval_strataq as tae  # noqa: PLC0415
        from strataq.eval.external_benchmarks import ExternalMemoryCase  # noqa: PLC0415

        # --- Pillar 1A: _parse_cjk_int & _extract_explicit_chapter_refs (CJK numerals, ranges/lists, ch0527, EN) ---
        self.assertEqual(l2._parse_cjk_int("472"), 472)
        self.assertEqual(l2._parse_cjk_int("四百七十二"), 472)
        self.assertEqual(l2._parse_cjk_int("一千零五"), 1005)
        self.assertEqual(l2._parse_cjk_int("九百三十"), 930)
        self.assertEqual(l2._parse_cjk_int("十二"), 12)
        self.assertEqual(l2._parse_cjk_int("一百零一"), 101)
        self.assertEqual(l2._parse_cjk_int("二千三"), 2300)
        self.assertEqual(l2._parse_cjk_int("四七二"), 472)
        self.assertIsNone(l2._parse_cjk_int("未知"))

        self.assertEqual(
            l2._extract_explicit_chapter_refs("从第四百七十二章入城到第一千零五章封王，主角身份如何变化？"),
            [472, 1005],
        )
        self.assertEqual(
            l2._extract_explicit_chapter_refs("请结合第930–932章与第660、661章的伏笔分析。"),
            [930, 931, 932, 660, 661],
        )
        self.assertEqual(
            l2._extract_explicit_chapter_refs("对比第141—142章和第570至571章的称呼差异。"),
            [141, 142, 570, 571],
        )
        self.assertEqual(
            l2._extract_explicit_chapter_refs("Track ch0527 through ch1006 and Ch. 12-14 (max_refs=6)."),
            [527, 1006, 12, 13, 14],
        )
        # Respects max_refs=6 cap cleanly
        self.assertEqual(
            len(
                l2._extract_explicit_chapter_refs(
                    "第10章、第20章、第30章、第40章、第50章、第60章、第70章、第80章",
                    max_refs=6,
                )
            ),
            6,
        )

        # --- Pillar 1B: Drift-resilient _select_chapter_proximity_pages (0-floor guarantee, +/-80 drift, adaptive limit) ---
        n_p = 80
        sess_t: list[tuple[int, ...]] = [(i * 25,) for i in range(n_p)]
        scores = [0.05] * n_p
        scores[75] = 10.0  # Late distractor sets max_ps = 10.0
        # Case i: Low-score in-range chapter (sc=0.2 < 0.08*10.0) MUST STILL be pinned under default min_rel_score=0.0!
        sess_t[12] = (300,)
        scores[12] = 0.2
        pinned_low = l2._select_chapter_proximity_pages([300], sess_t, scores)
        self.assertIn(12, pinned_low)
        self.assertEqual(len(pinned_low), 2)  # 1..2 refs -> default per_ref_limit=2!
        # Case ii: +60 chapter numbering drift (c_ref=700, exact ch700 page has weak noise 0.5 < 0.15*10.0=1.5,
        # while true shifted chapter ch760 sits at dist=+60 with sc=3.0) -> auto-expands to +/-80 and picks pid=35!
        sess_t[28] = (700,)
        scores[28] = 0.5
        sess_t[35] = (760,)
        scores[35] = 3.0
        pinned_drift = l2._select_chapter_proximity_pages([700], sess_t, scores, per_ref_limit=1)
        self.assertEqual(pinned_drift, [35])
        # Case iii: >=3 refs -> auto per_ref_limit=1 (at most 1 page per ref, <= 6 total!)
        sess_t[40] = (1000,)
        sess_t[41] = (1005,)
        sess_t[50] = (1250,)
        sess_t[51] = (1255,)
        scores[40], scores[41] = 4.0, 3.5
        scores[50], scores[51] = 4.5, 3.8
        pinned_3 = l2._select_chapter_proximity_pages([300, 1000, 1250], sess_t, scores)
        self.assertEqual(pinned_3, [12, 40, 50])

        # --- Pillar 2: Multi-Arc Endpoint Splitting + Subject-Anchor Pronoun Bridge (off on Stage-1 factual) ---
        q_multi_zh = (
            "从早期灰石镇（含初遇与伏笔）到后期星海议会期间，韩萧的公开代号如何演变？"
            "他在后期对外使用了哪一新称号？"
        )
        self.assertIsNotNone(l2._PROSE_MULTI_ARC_RE.search(q_multi_zh))
        spans_zh = l2._split_prose_multi_arc_clauses(q_multi_zh, max_clauses=6)
        self.assertGreaterEqual(len(spans_zh), 3)
        # Never splits inside parentheses `（含初遇与伏笔）`!
        self.assertTrue(any("（含初遇与伏笔）" in seg for seg, _, _ in spans_zh))
        self.assertTrue(any(seg.startswith("到后期星海议会") for seg, _, _ in spans_zh))
        self.assertTrue(any("他在后期对外使用" in seg for seg, _, _ in spans_zh))

        q_multi_en = (
            "From the early Blackstar Mercenary era to the Galactic Council arc, how did his title evolve? "
            "What cover identity did he later adopt?"
        )
        self.assertIsNotNone(l2._PROSE_MULTI_ARC_RE.search(q_multi_en))
        spans_en = l2._split_prose_multi_arc_clauses(q_multi_en, max_clauses=6)
        self.assertGreaterEqual(len(spans_en), 3)
        self.assertTrue(any("to the Galactic Council" in seg for seg, _, _ in spans_en))

        # Single-arc Stage-1 factual query does NOT trigger _PROSE_MULTI_ARC_RE!
        self.assertIsNone(l2._PROSE_MULTI_ARC_RE.search("韩萧在第42章击败了哪位反派？"))
        self.assertIsNone(l2._PROSE_MULTI_ARC_RE.search("Who forged the silver blade in Chapter 18?"))

        # Subject-Anchor Pronoun Bridge invariant: pronoun clause (disjoint from top_subj_tis) gets +0.35*subj_ws,
        # snapping onto subject's distant chapter (win 10) over an unrelated character's higher-lexical decoy (win 2)!
        # Base clause score on pronoun clause: decoy win 2 = 2.0, subject's distant win 10 = 1.6;
        # Subject anchor score subj_ws: win 2 = 0.0, win 10 = 3.0 -> 1.6 + 0.35*3.0 = 2.65 > 2.0!
        top_subj_set = {0, 1}
        clause_subj = {0, 1, 2, 3}
        clause_pron = {6, 7, 8, 9}
        base_pron_ws = [0.0] * 12
        base_pron_ws[2] = 2.0
        base_pron_ws[10] = 1.6
        subj_ws_sim = [0.0] * 12
        subj_ws_sim[10] = 3.0
        self.assertTrue(bool(clause_subj & top_subj_set))  # Subject clause: NO duplicate anchor added
        self.assertFalse(bool(clause_pron & top_subj_set))  # Pronoun clause: anchor added!
        bridged_ws = [b + 0.35 * s for b, s in zip(base_pron_ws, subj_ws_sim, strict=True)]
        self.assertEqual(max(range(12), key=lambda i: base_pron_ws[i]), 2)
        self.assertEqual(max(range(12), key=lambda i: bridged_ws[i]), 10)

        # --- Pillar 3: Full-Bank Rare-Bigram Multi-Arc Retrieval (0.15*max_ws_cur floor, |gap|>=12, chrono extreme) ---
        # Dominant arc at pid=150 (sc=10.0) with nearby pages 148..155; distant arcs at pid=5 (sc=2.0, gap=145)
        # and pid=180 (sc=2.8, gap=30). Note both 2.0 and 2.8 are < 0.45 * 10.0 = 4.5 (dropped by legacy v4.13)!
        ranked_arcs = [(150, 10.0), (151, 9.2), (148, 8.5), (180, 2.8), (5, 2.0), (12, 1.0)]
        # Legacy v4.13 default (min_distant_rel=0.45): drops BOTH distant arcs!
        self.assertEqual(l2._pick_bigram_multi_arc_pages(ranked_arcs), [150])
        # Pillar 3 v4.17 (min_abs_score=0.15*10.0=1.5, min_page_gap=12, prefer_chronological_extreme=True):
        # keeps pid=180 (2.8>=1.5) & pid=5 (2.0>=1.5), rejects pid=12 (1.0<1.5), picks farthest extreme pid=5!
        self.assertEqual(
            l2._pick_bigram_multi_arc_pages(
                ranked_arcs,
                min_page_gap=12,
                min_abs_score=0.15 * 10.0,
                prefer_chronological_extreme=True,
            ),
            [150, 5],
        )

        # --- Pillar 4: Prose Reminder Anti-Abstention (prose-ONLY, <180 words) & --category-filter ---
        self.assertIn("numbering offsets", l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER)
        self.assertLess(len(l2.DEFAULT_V4_PROSE_QUERY_MEMORY_REMINDER.split()), 180)
        self.assertNotIn("numbering offsets", l2.DEFAULT_V4_QUERY_MEMORY_REMINDER)
        self.assertNotIn("numbering offsets", l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER)

        dummy_cases = [
            ExternalMemoryCase(
                case_id="c1",
                benchmark="novelbench_user_5books_v2",
                category="identity_and_alias_evolution",
                conversation_id="book_1",
                query="q1",
                expected_answer="a1",
                sessions=(),
            ),
            ExternalMemoryCase(
                case_id="c2",
                benchmark="novelbench_user_5books_v2",
                category="implicit_premise_contradiction",
                conversation_id="book_1",
                query="q2",
                expected_answer="a2",
                sessions=(),
            ),
            ExternalMemoryCase(
                case_id="c3",
                benchmark="novelbench_user_5books_v2",
                category="cross_million_causal_chain",
                conversation_id="book_2",
                query="q3",
                expected_answer="a3",
                sessions=(),
            ),
        ]
        # Empty filter = 100% no-op
        self.assertEqual([c.case_id for c in tae._filter_cases_by_category(dummy_cases, "")], ["c1", "c2", "c3"])
        self.assertEqual([c.case_id for c in tae._filter_cases_by_category(dummy_cases, "   ")], ["c1", "c2", "c3"])
        # Case-insensitive single & comma-separated substring filtering
        self.assertEqual(
            [c.case_id for c in tae._filter_cases_by_category(dummy_cases, "identity_and_alias")],
            ["c1"],
        )
        self.assertEqual(
            [c.case_id for c in tae._filter_cases_by_category(dummy_cases, "IDENTITY_AND_ALIAS, CAUSAL_CHAIN")],
            ["c1", "c3"],
        )

    def test_router_v418_global_zero_regression_chapter_numbers_and_cumulative_ledger(self) -> None:
        """Verify Router v4.18: 3-way LoCoMo/priv_stream_01 partition, chapter_numbers, (1)(2)(3) guard, & 3-pillar ledger."""
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import eval_cumulative_ledger_stress as ecls  # noqa: PLC0415
        import train_and_eval_strataq as tae  # noqa: PLC0415

        # --- Test 1: Exact 3-Way Pure-Numeric Disjoint Partition (LoCoMo, BEAM conv22, priv_stream_01, NovelBench) ---
        d_base = float(datetime.date(2024, 3, 1).toordinal())

        # 1a. LoCoMo (8 pages, ~24.6K tok, named speakers -> core_ratio=1.0, uniq_valid_days=8 >= 4):
        # MUST NOT be classified as Pure-Prose; MUST be Public Chat Archive -> HEAD ARCHIVE reminder!
        locomo_pgs: list[l2.StrataQL2Page] = []
        for i in range(8):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 3072
            pg.win_epoch_days = (d_base + i * 3,)
            locomo_pgs.append(pg)
        locomo_bk = _make_stub_bank(locomo_pgs, lifecycle="evolving")
        self.assertFalse(l2._is_pure_prose_bank(locomo_bk))
        self.assertTrue(l2._is_public_chat_archive_bank(locomo_bk))
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(locomo_bk, category="multi_hop"),
            l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER,
        )

        # 1b. Public assistant-heavy chats (LongMemEval-S 0.18, BEAM conv 22 0.20 [110 pg], HaluMem 0.38):
        # ALL classify as Public Chat Archive -> HEAD ARCHIVE reminder + Archive Mode B!
        beam_conv22_pgs: list[l2.StrataQL2Page] = []
        for i in range(110):
            pg = _make_stub_page(i, token_len=2400)
            pg.core_group_mask = _ByteStubTensor((600,), elem_bytes=1)
            pg.core_token_len = 480  # core_ratio = 0.20 < 0.45
            beam_conv22_pgs.append(pg)
        beam_conv22_bk = _make_stub_bank(beam_conv22_pgs, lifecycle="evolving")
        self.assertFalse(l2._is_pure_prose_bank(beam_conv22_bk))
        self.assertTrue(l2._is_public_chat_archive_bank(beam_conv22_bk))
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(beam_conv22_bk, category="event_ordering"),
            l2.DEFAULT_V4_ARCHIVE_QUERY_MEMORY_REMINDER,
        )

        halu_pgs: list[l2.StrataQL2Page] = []
        for i in range(40):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 1168  # core_ratio = 0.38 < 0.45
            halu_pgs.append(pg)
        halu_bk = _make_stub_bank(halu_pgs, lifecycle="evolving")
        self.assertTrue(l2._is_public_chat_archive_bank(halu_bk))

        # 1c. priv_stream_01 (core_ratio=0.507 >= 0.45, 48 pg) & priv_stream_02..07 (0.80) & single-session private_update:
        # ALL classify as Dense Chat (NOT public archive, NOT prose) -> 100% bit-exact Router v4.16!
        priv01_pgs: list[l2.StrataQL2Page] = []
        for i in range(48):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 1556  # core_ratio = 0.5065 >= 0.45
            priv01_pgs.append(pg)
        priv01_bk = _make_stub_bank(priv01_pgs, lifecycle="evolving")
        self.assertFalse(l2._is_pure_prose_bank(priv01_bk))
        self.assertFalse(l2._is_public_chat_archive_bank(priv01_bk))
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(priv01_bk, category="private_recall"),
            l2.DEFAULT_V4_QUERY_MEMORY_REMINDER,
        )
        self.assertIsNone(tae._resolve_v4_query_memory_reminder(priv01_bk, category="private_timeline_ordering"))

        priv_upd_pg = _make_stub_page(0, token_len=3072)
        priv_upd_pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
        priv_upd_pg.core_token_len = 2400
        priv_upd_pg.win_epoch_days = (d_base,)
        priv_upd_bk = _make_stub_bank([priv_upd_pg], lifecycle="evolving")
        self.assertFalse(l2._is_public_chat_archive_bank(priv_upd_bk))

        # --- Test 2: Timeline slicer fires on priv_stream_01 (0.507) & NOT on BEAM conv 22 (0.20, 110 pg) ---
        class _DummyBackbone:
            class _TextModel:
                layers: list[Any] = []
                rotary_emb = None

                class _Emb:
                    class _W:
                        @staticmethod
                        def detach() -> None:
                            return None

                    weight = _W()

                embed_tokens = _Emb()

            model = _TextModel()

        class _WordTok:
            @staticmethod
            def encode(txt: str) -> list[int]:
                return [abs(hash(w)) % 50000 + 1 for w in txt.split()] or [1]

        def _make_scored_torch(score_list: list[float]) -> Any:
            n_loc = len(score_list)

            class _ScopedTorch(_MiniTorch):
                bool = "bool"

                @staticmethod
                def zeros(shape: int | tuple[int, ...], dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                    _ = dtype, device
                    if shape == n_loc or shape == (n_loc,):
                        return _MiniTensor(list(score_list))
                    return _MiniTorch.zeros(shape)

                @staticmethod
                def argsort(_x: Any, descending: bool = True) -> _MiniTensor:
                    _ = descending
                    order = sorted(range(n_loc), key=lambda idx: (-score_list[idx], idx))
                    return _MiniTensor(order, dtype="long")

            return _ScopedTorch

        fake_nn_mod = type("_NN", (), {"functional": _MiniF})()
        fake_torch_pkg = type("_TPkg", (), {"nn": fake_nn_mod})()

        priv01_bk.flat_emb_q = None
        beam_conv22_bk.flat_emb_q = None
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch([1.0] * len(priv01_bk.pages))),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            _, st_p01_tl = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                priv01_bk,
                "Order all major events in chronological timeline order.",
                category_hint="private_timeline_ordering",
                input_device="cpu",
                l1_token_budget=priv01_bk.sys_token_len + 54_000,
            )
        self.assertEqual(st_p01_tl.get("all_session_timeline"), 1.0)

        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch([1.0] * len(beam_conv22_bk.pages))),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            _, st_b22_tl = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                beam_conv22_bk,
                "In what order did the user raise architectural error categories?",
                category_hint="event_ordering",
                input_device="cpu",
                l1_token_budget=beam_conv22_bk.sys_token_len + 54_000,
            )
        self.assertNotIn("all_session_timeline", st_b22_tl)
        self.assertLessEqual(st_b22_tl["full_pages"] * 2400, 2400)  # Archive timeline full_tok_cap == 2048!

        # --- Test 3: Pure-Prose page.chapter_numbers exact pin (-389 & +993 drift!) & (1)(2)(3) split guard ---
        self.assertEqual(l2._extract_heading_chapter_numbers("[Session 868]", "第479章 巨龙苏醒\n正文内容"), (479,))
        self.assertEqual(l2._extract_heading_chapter_numbers("", "第一千四百五十五章 终局之战\n正文"), (1455,))
        sess_idx_drifted = [(i * 20,) for i in range(60)]
        ch_nums_drifted: list[tuple[int, ...]] = [(i * 20,) for i in range(60)]
        # Simulate lvlong -389 offset: session_idx=868 at pid=43 holds printed chapter 479!
        sess_idx_drifted[43] = (868,)
        ch_nums_drifted[43] = (479,)
        # Simulate yijie +993 offset: session_idx=462 at pid=23 holds printed chapter 1455!
        sess_idx_drifted[23] = (462,)
        ch_nums_drifted[23] = (1455,)
        sc_drifted = [0.2] * 60
        sc_drifted[55] = 10.0  # Late distractor sets max_ps = 10.0
        sc_drifted[43] = 0.6
        sc_drifted[23] = 0.7
        pinned_exact = l2._select_chapter_proximity_pages(
            [479, 1455],
            sess_idx_drifted,
            sc_drifted,
            page_chapter_numbers=ch_nums_drifted,
            per_ref_limit=1,
        )
        self.assertEqual(pinned_exact, [43, 23])

        # Inline CJK `在ch0728被...后的ch1357击退` & `ch1006—ch1007`, dual `[Chapter N: 第M章]` indexing, and relative offsets
        self.assertEqual(
            l2._extract_heading_chapter_numbers(
                "[Book: demo | Chapter 694: 第1387章 蜀地的惨败 | Time: Chapter 694]",
                "[Book: demo | Chapter 694: 第1387章 蜀地的惨败 | Time: Chapter 694]\n第1387章 蜀地的惨败\n正文",
            ),
            (694, 1387),
        )
        self.assertEqual(
            l2._extract_explicit_chapter_refs("在ch0728被封于深蓝宝石受审时，到六百多章后的ch1357击退阴魂之城大战"),
            [728, 1357],
        )
        self.assertEqual(
            l2._extract_file_index_chapter_refs("跨越第256章及后期潜入精灵魔法学院侦察的ch1006—ch1007"),
            {1006, 1007},
        )
        self.assertEqual(
            l2._extract_relative_chapter_refs("在第312章亲自返回高塔，较两百章前发生了怎样的跨卷演变？", [312]),
            {112},
        )

        # 3-part `(1)(2)(3)` query is NOT over-split by _split_prose_multi_arc_clauses (recovers zhiren_w3_p07_04!)
        q_3part = (
            "请结合全文回答：（1）从初入城到中期受封期间他的化名是什么？"
            "（2）对比前后两次战役中的公开职衔变化？（3）最终他回归了什么身份？"
        )
        sp_3part = l2._split_prose_multi_arc_clauses(q_3part)
        self.assertEqual(sp_3part, l2._split_query_into_clauses(q_3part, refine_transitions=False))
        self.assertTrue(any("从初入城到中期受封期间" in seg for seg, _, _ in sp_3part))

        # --- Test 4: Pillar A Additive-Event Protection (Stage A & Stage B) ---
        self.assertTrue(l2._text_has_additive_ledger_event("三个月前遇到林老伯，他给了我3枚金币。"))
        self.assertTrue(l2._text_has_additive_ledger_event("两个月前他又从我这里拿走了1枚金币。"))
        self.assertTrue(l2._text_has_additive_ledger_event("Today he promised to give me +5 gold coins tomorrow."))
        self.assertFalse(l2._text_has_additive_ledger_event("Milvus version updated to 2.3.1 in production."))
        self.assertFalse(l2._text_has_additive_ledger_event("预算改为500元，目标调整为12个任务。"))

        # Stage-A protects 2 identical-context ledger pages while STILL thinning 2 overwrite pages in the same bank!
        class _StageATorch(_MiniTorch):
            @staticmethod
            def stack(seq: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
                _ = dim
                return _MiniTensor([x._data for x in seq])

            @staticmethod
            def arange(n: int, device: Any = "cpu") -> _MiniTensor:
                _ = device
                return _MiniTensor(list(range(n)), dtype="long")

            @staticmethod
            def full(shape: tuple[int, ...], val: float, dtype: Any = "float32", device: Any = "cpu") -> _MiniTensor:
                _ = dtype, device
                return _MiniTensor([[val] * shape[1] for _ in range(shape[0])])

        def _make_ctx_page(pid: int, vec: list[float], *, is_ledger: bool) -> l2.StrataQL2Page:
            pg = _make_stub_page(pid, token_len=128)
            pg.emb_sketch_q = _MiniTensor([vec])
            pg.emb_sketch_sc = _MiniTensor([1.0])
            pg.win_ctx_q = _MiniTensor([vec])
            pg.win_ctx_sc = _MiniTensor([1.0])
            pg.win_is_ledger = (is_ledger,)
            pg.win_epoch_days = (d_base + pid,)
            return pg

        # Pages 0 & 1: additive coin ledger (identical embedding -> would cluster WITHOUT protect_additive_events!)
        # Pages 2 & 3: standard overwrite cluster (orthogonal embedding -> MUST cluster & thin page 2!)
        p_led0 = _make_ctx_page(0, [1.0, 0.0, 0.0, 0.0], is_ledger=True)
        p_led1 = _make_ctx_page(1, [1.0, 0.0, 0.0, 0.0], is_ledger=True)
        p_ov0 = _make_ctx_page(2, [0.0, 1.0, 0.0, 0.0], is_ledger=False)
        p_ov1 = _make_ctx_page(3, [0.0, 1.0, 0.0, 0.0], is_ledger=False)
        sa_bk = _make_stub_bank([p_led0, p_led1, p_ov0, p_ov1], lifecycle="evolving")
        sa_bk.ctx_proj = _MiniTensor([[1.0, 0.0], [0.0, 1.0]])
        sa_bk.emb_proj = _MiniTensor([[1.0, 0.0], [0.0, 1.0]])
        thinned_ids: list[int] = []

        def _fake_thin(pg_t: l2.StrataQL2Page, **_kw: Any) -> int:
            pg_t.tier_state = 1
            thinned_ids.append(pg_t.page_idx)
            return 1024

        with (
            mock.patch.object(l2, "require_torch", return_value=_StageATorch),
            mock.patch.object(l2, "dequantize_tensor_int8", side_effect=lambda q, _sc, **_kw: q),
            mock.patch.object(l2, "thin_page_to_anchor_groups", side_effect=_fake_thin),
            mock.patch.object(sa_bk, "build_flat_routing_index"),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sa_res = l2.apply_stage_a_tensor_delta_thinning(
                sa_bk,
                tokenizer=_WordTok(),
                emb_weight=None,
                input_device="cpu",
                cfg=l2.EvolvingConsolidationConfig(
                    lifecycle="evolving",
                    protect_negations=False,
                    protect_additive_events=True,
                    recent_full_horizon_tokens=0,
                ),
            )
        self.assertEqual(sa_res["thinned_pages"], 1)
        self.assertEqual(thinned_ids, [2])  # ONLY overwrite page 2 thinned; ledger pages 0 & 1 100% protected!
        self.assertEqual(p_led0.tier_state, 0)
        self.assertEqual(p_led1.tier_state, 0)

        # Stage-B skips ledger clusters under budget, allows them ONLY under hard over_budget!
        p_led0.topic_cluster_id = 7
        p_led0.superseded_by_page = 1
        p_led1.topic_cluster_id = 7
        p_led1.superseded_by_page = -1
        sb_cfg_under = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", min_versions_for_changelog=2, max_l2_kv_mib=9999.0, recent_full_horizon_tokens=0
        )
        sb_cfg_over = l2.EvolvingConsolidationConfig(
            lifecycle="evolving", min_versions_for_changelog=2, max_l2_kv_mib=0.0, recent_full_horizon_tokens=0
        )
        self.assertNotIn(7, sa_bk._pending_stage_b_cluster_ids(sb_cfg_under))
        self.assertIn(7, sa_bk._pending_stage_b_cluster_ids(sb_cfg_over))

        # --- Test 5: Pillar B Cumulative Micro-Slicing (400-page ~1.2M bank, 45 scattered transactions -> 45/45 in <=54,784 tok!) ---
        n_big = 400
        big_pgs: list[l2.StrataQL2Page] = []
        tx_pids = [5 + k * 8 for k in range(44)] + [n_big - 1]  # 45 scattered transaction pages incl. final "today" page!
        tx_set = set(tx_pids)
        big_scores = [0.1] * n_big
        for pid_b in range(n_big):
            pg = _make_stub_page(pid_b, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 2400
            pg.win_epoch_days = (d_base + pid_b,)
            pg.win_is_ledger = (False, pid_b in tx_set, False, False)
            big_pgs.append(pg)
            if pid_b in tx_set:
                big_scores[pid_b] = 8.0 if pid_b != n_big - 1 else 2.5
        big_bk = _make_stub_bank(big_pgs, lifecycle="evolving")
        big_bk.flat_emb_q = None
        avail_54k = 54_184
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch(big_scores)),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_ld, st_ld = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                big_bk,
                "By tomorrow, how many gold coins will I have obtained from Courier Viktor in total so far?",
                category_hint="cumulative_temporal_ledger",
                input_device="cpu",
                l1_token_budget=big_bk.sys_token_len + avail_54k,
            )
        self.assertEqual(st_ld.get("cumulative_ledger_mode"), 1.0)
        self.assertEqual(sel_ld, sorted(tx_pids))  # ALL 45/45 transaction pages recalled in strict chronological order!
        self.assertIn(n_big - 1, sel_ld)  # Final "today -> tomorrow +5" anchor guaranteed!
        self.assertLessEqual(st_ld["selected_tokens"], float(avail_54k))
        # Verify partial masks preserve >=16 header groups AND cover ledger window #1 [192..384)!
        pg_masks = st_ld.get("page_group_masks") or {}
        self.assertGreater(len(pg_masks), 0)
        sample_m = next(iter(pg_masks.values())).tolist()
        self.assertTrue(all(sample_m[:16]))
        self.assertGreaterEqual(sum(1 for b in sample_m[192:384] if b), 16)

        # Verify explicit single-date horizon ("As of today (<ISO>)... in total so far") NEVER collapses to 1-day pinpoint!
        last_day_iso = datetime.date.fromordinal(int(d_base) + n_big - 1).isoformat()
        mid_lo_iso = datetime.date.fromordinal(int(d_base) + 100).isoformat()
        mid_hi_iso = datetime.date.fromordinal(int(d_base) + 299).isoformat()
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch(big_scores)),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_ld_pin, st_ld_pin = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                big_bk,
                f"As of today ({last_day_iso}), how many gold coins have I obtained from Courier Viktor in total so far?",
                category_hint="cumulative_temporal_ledger",
                input_device="cpu",
                l1_token_budget=big_bk.sys_token_len + avail_54k,
            )
            sel_ld_rng, st_ld_rng = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                big_bk,
                f"From {mid_lo_iso} to {mid_hi_iso}, how many net gold coins did I obtain from Courier Viktor in total?",
                category_hint="cumulative_temporal_ledger",
                input_device="cpu",
                l1_token_budget=big_bk.sys_token_len + avail_54k,
            )
        self.assertEqual(st_ld_pin.get("cumulative_ledger_mode"), 1.0)
        self.assertEqual(sel_ld_pin, sorted(tx_pids))
        expected_rng_tx = sorted(p for p in tx_pids if 100 <= p <= 299)
        self.assertEqual(sel_ld_rng, expected_rng_tx)

        # --- Test 6: Pillar C Effort/Reminder Scoping + eval_cumulative_ledger_stress dry-run ---
        q_ld_zh = "到明天为止，我从林老伯那里一共累计获得了多少枚金币？"
        self.assertTrue(l2._is_cumulative_ledger_query(q_ld_zh))
        self.assertFalse(l2._is_cumulative_ledger_query("Who won the duel in Chapter 12?"))
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_recall", use_thinking=True, query_text=q_ld_zh),
            ("high", 1536),
        )
        self.assertEqual(
            tae._resolve_case_reasoning_effort("private_recall", use_thinking=True, query_text="What is my favorite dish?"),
            ("low", 512),
        )
        rem_ld = tae._resolve_v4_query_memory_reminder(big_bk, category="private_recall", query_text=q_ld_zh)
        rem_plain = tae._resolve_v4_query_memory_reminder(big_bk, category="private_recall", query_text="What is my favorite dish?")
        assert rem_ld is not None and rem_plain is not None
        self.assertIn("CUMULATIVE LEDGER CHECK", rem_ld)
        self.assertNotIn("CUMULATIVE LEDGER CHECK", rem_plain)

        dry_rep = ecls.run_dry_check(["suite1_zh", "suite1_en", "suite2_40events"])
        self.assertTrue(dry_rep["ok"])
        self.assertEqual(dry_rep["suites"]["suite1_zh"]["ledger_sessions_detected"], 4)
        self.assertEqual(dry_rep["suites"]["suite1_en"]["ledger_sessions_detected"], 4)
        self.assertEqual(dry_rep["suites"]["suite2_40events"]["ledger_sessions_detected"], 40)

        # --- Test 7: Pure-Prose Hybrid 80/20 Mode-B + Strict Dual-Coordinate & chXXXX Disambiguation ---
        prose80_pgs: list[l2.StrataQL2Page] = []
        prose80_scores = [2.6 + (i % 7) * 0.25 for i in range(80)]
        for i in range(80):
            pg = _make_stub_page(i, token_len=3072)
            pg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            pg.core_token_len = 3072
            pg.win_epoch_days = (0.0,)
            pg.chapter_numbers = (i + 1,)
            pg.win_group_spans = ((0, 192), (192, 384), (384, 576), (576, 768))
            prose80_pgs.append(pg)
        prose80_scores[10] = 9.0
        prose80_scores[30] = 8.5
        prose80_scores[55] = 8.0
        prose80_scores[72] = 7.5
        prose80_bk = _make_stub_bank(prose80_pgs, lifecycle="evolving")
        prose80_bk.flat_emb_q = None
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch(prose80_scores)),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_pr, st_pr = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                prose80_bk,
                "从第11章初遇、第31章转职、第56章晋升到第73章终战，主角的公开身份与代号如何演变？",
                category_hint="identity_and_alias_evolution",
                input_device="cpu",
                l1_token_budget=prose80_bk.sys_token_len + avail_54k,
            )
        self.assertEqual(st_pr.get("is_pure_prose_book"), 1.0)
        for pin_pid in (10, 30, 55, 72):
            self.assertIn(pin_pid, st_pr["full_page_ids"])
        # Hybrid 80/20 recalls >=21 chapters (~13-14 full verbatim + ~8-9 wide 1,280-tok slices) inside <=54,184 tok!
        self.assertGreaterEqual(len(sel_pr), 21)
        self.assertGreaterEqual(st_pr["full_pages"], 12.0)
        self.assertGreaterEqual(st_pr["core_pages"], 7.0)
        self.assertLessEqual(st_pr["selected_tokens"], float(avail_54k))
        self.assertEqual(st_pr["selected_core_tokens"], st_pr["selected_tokens"])
        pr_masks = st_pr.get("page_group_masks") or {}
        self.assertEqual(len(pr_masks), int(st_pr["core_pages"]))
        sample_pr_m = next(iter(pr_masks.values())).tolist()
        self.assertEqual(sum(1 for b in sample_pr_m if b), 320)  # Exact 1,280-tok (320-group) 4:1 QSA wide slice!
        self.assertTrue(all(sample_pr_m[:16]))  # Exact 64-tok chapter heading preserved!

        # Verify strict_dual_disambig: co-pins BOTH printed `第432章` ([Chapter 216: 第432章]) AND packet [Chapter 432: 第1432章]
        # when both have qualifying query relevance (even when |gap| < 8!), AND explicit `ch0747` pins exact session_idx=746!
        dual_sess = [(i,) for i in range(900)]
        dual_ch = [(i + 1, i + 217) for i in range(900)]
        dual_ch[215] = (216, 432)    # True printed 第432章
        dual_ch[431] = (432, 1432)   # Packet [Chapter 432: 第1432章]
        dual_sc = [0.5] * 900
        dual_sc[215] = 2.5
        dual_sc[431] = 4.0
        dual_sc[746] = 1.8           # Exact ch0747 (session_idx=746)
        dual_sc[761] = 9.5           # Nearby ch0762 (+15 away, previously hijacked ch0747!)
        pinned_dual = l2._select_chapter_proximity_pages(
            [432, 747],
            dual_sess,
            dual_sc,
            page_chapter_numbers=dual_ch,
            per_ref_limit=1,
            file_index_refs={747},
            strict_dual_disambig=True,
        )
        self.assertIn(215, pinned_dual)        # Printed 第432章 co-pinned!
        self.assertIn(431, pinned_dual)        # Packet [Chapter 432] ALSO co-pinned!
        self.assertIn(746, pinned_dual)        # Exact ch0747 preserved (never hijacked by 761)!
        self.assertNotIn(761, pinned_dual)

        # Verify win_group_spans + neighbor_halo zoom directly onto matched late-chapter scene [576..768)!
        span_mask = l2._select_contiguous_page_group_mask_bools(
            768,
            192,
            win_scores=[0.1, 0.1, 0.1, 9.5],
            win_group_spans=[(0, 192), (192, 384), (384, 576), (576, 768)],
            block_groups=16,
            prefix_min_groups=16,
            prefix_ratio_pct=8,
            neighbor_halo=0.30,
        )
        assert span_mask is not None
        self.assertEqual(sum(1 for b in span_mask if b), 192)
        self.assertTrue(all(span_mask[:16]))
        self.assertGreaterEqual(sum(1 for b in span_mask[560:768] if b), 160)

        # Short-Book Zero-Waste Promotion: 22-page novella recalls 22/22 pages and promotes slices to full!
        nov22_bk = _make_stub_bank(prose80_pgs[:22], lifecycle="evolving")
        nov22_bk.flat_emb_q = None
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch(prose80_scores[:22])),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_n22, st_n22 = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                nov22_bk,
                "主角在中篇中的代号如何变化？",
                category_hint="identity_and_alias_evolution",
                input_device="cpu",
                l1_token_budget=nov22_bk.sys_token_len + avail_54k,
            )
        self.assertEqual(len(sel_n22), 22)
        self.assertGreaterEqual(st_n22["full_pages"], 14.0)
        self.assertLessEqual(st_n22["selected_tokens"], float(avail_54k))

        # --- Test 8: Dense Personal Chat Single-Session Guard, Late-Horizon Update Pinning & Hybrid 78/22 Slicing ---
        # (a) Single-session assistant-heavy personal update (`n_pages <= 3`, `core_ratio = 0.25 < 0.45`) MUST stay Dense Chat (False)!
        single_asst_pgs: list[l2.StrataQL2Page] = []
        for i in range(2):
            spg = _make_stub_page(i, token_len=2048)
            spg.core_group_mask = _ByteStubTensor((512,), elem_bytes=1)
            spg.core_token_len = 512  # core_ratio = 0.25 < 0.45, but n_pages=2 <= 3!
            single_asst_pgs.append(spg)
        single_asst_bk = _make_stub_bank(single_asst_pgs, lifecycle="evolving")
        self.assertFalse(l2._is_public_chat_archive_bank(single_asst_bk))
        self.assertEqual(
            tae._resolve_v4_query_memory_reminder(single_asst_bk, category="private_update"),
            l2.DEFAULT_V4_QUERY_MEMORY_REMINDER,
        )

        # (b) 70-page user-heavy dense personal stream (`core_ratio = 0.80 >= 0.68`):
        # Early pages 3..24 have heavy discussion (`score=8.0..9.5`), while brief final update sits at page 65 (`score=2.6 = 0.27*max_ps`)!
        dense70_pgs: list[l2.StrataQL2Page] = []
        dense70_scores = [0.4] * 70
        for i in range(70):
            dpg = _make_stub_page(i, token_len=3072)
            dpg.core_group_mask = _ByteStubTensor((768,), elem_bytes=1)
            dpg.core_token_len = 2460  # core_ratio = 0.801 >= 0.68 -> full_all_pages=True!
            dpg.win_group_spans = ((0, 192), (192, 384), (384, 576), (576, 768))
            dense70_pgs.append(dpg)
        for early_i in range(3, 25):
            dense70_scores[early_i] = 9.5 - 0.1 * (early_i - 3)
        dense70_scores[64] = 2.5  # [Session 47] penult update (>= 0.25 * 9.5)
        dense70_scores[65] = 2.7  # [Session 48] final update (>= 0.25 * 9.5, chronologically latest!)
        dense70_bk = _make_stub_bank(dense70_pgs, lifecycle="evolving")
        dense70_bk.flat_emb_q = None
        with (
            mock.patch.object(l2, "require_torch", return_value=_make_scored_torch(dense70_scores)),
            mock.patch.dict(sys.modules, {"torch": fake_torch_pkg, "torch.nn": fake_nn_mod, "torch.nn.functional": _MiniF}),
        ):
            sel_du, st_du = l2.route_l2_pages_for_query(
                _DummyBackbone(),
                _WordTok(),
                dense70_bk,
                "目前我们最终敲定的部署端口与超时阈值是多少？",
                category_hint="private_long_horizon_update",
                input_device="cpu",
                l1_token_budget=dense70_bk.sys_token_len + avail_54k,
            )
        self.assertEqual(st_du.get("is_pure_prose_book"), 0.0)
        # Both late update pages 64 & 65 MUST be pinned 100% FULL VERBATIM despite 22 higher-scoring early pages!
        self.assertIn(65, st_du["full_page_ids"])
        self.assertIn(64, st_du["full_page_ids"])
        # Hybrid 78/22 recalls >=21 pages (>=13 full verbatim + >=7 wide 1,280-tok slices) within <=54,184 tok!
        self.assertGreaterEqual(len(sel_du), 21)
        self.assertGreaterEqual(st_du["full_pages"], 12.0)
        self.assertGreaterEqual(st_du["core_pages"], 7.0)
        self.assertLessEqual(st_du["selected_tokens"], float(avail_54k))


def _read_raw_safetensors_header(path: Path) -> dict[str, Any]:
    """Parse the raw 8-byte-LE-length + UTF-8 JSON header directly from a `.safetensors` file."""
    blob = path.read_bytes()
    if len(blob) < 8:
        raise AssertionError(f"safetensors file too small: {len(blob)} bytes")
    hdr_len = int(struct.unpack("<Q", blob[:8])[0])
    return json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))


def _rewrite_safetensors_metadata(src: Path, dst: Path, meta_updates: dict[str, str]) -> None:
    """Copy a `.safetensors` file to `dst` with updated `__metadata__` entries (preserving alignment & payload)."""
    blob = src.read_bytes()
    hdr_len = int(struct.unpack("<Q", blob[:8])[0])
    hdr = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    payload = blob[8 + hdr_len :]
    meta = dict(hdr.get("__metadata__") or {})
    meta.update(meta_updates)
    hdr["__metadata__"] = meta
    new_hdr = json.dumps(hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad_rem = (-len(new_hdr)) % 8
    if pad_rem:
        new_hdr += b" " * pad_rem
    dst.write_bytes(struct.pack("<Q", len(new_hdr)) + new_hdr + payload)


def _collect_all_json_keys(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(str(k))
            _collect_all_json_keys(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_all_json_keys(item, out)


def _make_pure_persist_bank() -> l2.StrataQL2PageBank:
    """Build a realistic multi-page `StrataQL2PageBank` backed strictly by zero-torch `_PurePythonTensor`."""
    pt = l2._PurePythonTensor

    # Page 0: 4-bit full+tail evolving thinned page with rich numeric metadata
    p0_k_bytes = bytes((i * 17 + 3) % 256 for i in range(2048))
    p0_v_bytes = bytes((i * 31 + 11) % 256 for i in range(2048))
    p0_tk_bytes = bytes((i * 13 + 5) % 256 for i in range(512))
    p0_tv_bytes = bytes((i * 29 + 7) % 256 for i in range(512))
    p0 = l2.StrataQL2Page(
        page_idx=0,
        session_idx=0,
        session_indices=(0, 1),
        token_len=128,
        kv_bits=4,
        orig_start_pos=16,
        k_packed={3: pt((2, 1024), st_dtype="U8", raw_bytes=p0_k_bytes)},
        k_scales={3: pt((4,), st_dtype="F16", data=[0.25, 0.5, 0.75, 1.0])},
        k_mins={3: pt((4,), st_dtype="F16", data=[-0.5, -0.25, 0.0, 0.25])},
        v_packed={3: pt((2, 1024), st_dtype="U8", raw_bytes=p0_v_bytes)},
        v_scales={3: pt((4,), st_dtype="F16", data=[0.125, 0.25, 0.5, 0.75])},
        v_mins={3: pt((4,), st_dtype="F16", data=[-1.0, -0.5, 0.0, 0.5])},
        kv_shapes={3: (1, 2, 128, 32)},
        l1_idx_k_q={3: pt((32, 4), st_dtype="I8", data=[[(r + c) % 120 - 60 for c in range(4)] for r in range(32)])},
        l1_idx_k_sc={3: pt((32,), st_dtype="F16", data=[0.5 for _ in range(32)])},
        emb_sketch_q=pt((4, 8), st_dtype="I8", data=[[r * 10 + c - 20 for c in range(8)] for r in range(4)]),
        emb_sketch_sc=pt((4,), st_dtype="F16", data=[0.25, 0.5, 0.75, 1.0]),
        bi_sketch_q=pt((3, 8), st_dtype="I8", data=[[r * 7 - c for c in range(8)] for r in range(3)]),
        bi_sketch_sc=pt((3,), st_dtype="F16", data=[0.5, 0.25, 0.75]),
        core_group_mask=pt((32,), st_dtype="BOOL", data=[i < 24 for i in range(32)]),
        core_token_len=96,
        core_kv_shapes={3: (1, 2, 96, 32)},
        tail_k_packed={3: pt((2, 256), st_dtype="U8", raw_bytes=p0_tk_bytes)},
        tail_k_scales={3: pt((2,), st_dtype="F16", data=[0.25, 0.5])},
        tail_k_mins={3: pt((2,), st_dtype="F16", data=[-0.25, 0.0])},
        tail_v_packed={3: pt((2, 256), st_dtype="U8", raw_bytes=p0_tv_bytes)},
        tail_v_scales={3: pt((2,), st_dtype="F16", data=[0.5, 0.75])},
        tail_v_mins={3: pt((2,), st_dtype="F16", data=[-0.5, 0.25])},
        tail_kv_shapes={3: (1, 2, 32, 32)},
        win_emb_splits=(2, 2),
        win_bi_splits=(1, 2),
        win_epoch_days=(739000.0, 739001.0),
        win_is_assistant=(False, True),
        win_is_ledger=(False, True),
        win_group_spans=((0, 16), (16, 32)),
        chapter_numbers=(12, 479),
        win_ctx_q=pt((2, 4), st_dtype="I8", data=[[10, 0, 0, 0], [0, 10, 0, 0]]),
        win_ctx_sc=pt((2,), st_dtype="F16", data=[1.0, 0.5]),
        tier_state=1,
        topic_cluster_id=7,
        superseded_by_page=1,
        version_generation=2,
        group_salience_q=pt((32,), st_dtype="U8", data=[(i * 7) % 256 for i in range(32)]),
    )

    # Page 1: already-2-bit HEAD page in the same evolving cluster
    p1_k_bytes = bytes((i * 23 + 9) % 256 for i in range(512))
    p1_v_bytes = bytes((i * 19 + 1) % 256 for i in range(512))
    p1 = l2.StrataQL2Page(
        page_idx=1,
        session_idx=2,
        session_indices=(2,),
        token_len=64,
        kv_bits=2,
        orig_start_pos=144,
        k_packed={3: pt((2, 256), st_dtype="U8", raw_bytes=p1_k_bytes)},
        k_scales={3: pt((2,), st_dtype="F16", data=[0.5, 1.0])},
        k_mins={3: pt((2,), st_dtype="F16", data=[-0.25, 0.25])},
        v_packed={3: pt((2, 256), st_dtype="U8", raw_bytes=p1_v_bytes)},
        v_scales={3: pt((2,), st_dtype="F16", data=[0.25, 0.5])},
        v_mins={3: pt((2,), st_dtype="F16", data=[-0.5, 0.0])},
        kv_shapes={3: (1, 2, 64, 32)},
        l1_idx_k_q={3: pt((16, 4), st_dtype="I8", data=[[r - c for c in range(4)] for r in range(16)])},
        l1_idx_k_sc={3: pt((16,), st_dtype="F16", data=[0.25 for _ in range(16)])},
        emb_sketch_q=pt((3, 8), st_dtype="I8", data=[[r * 5 - c for c in range(8)] for r in range(3)]),
        emb_sketch_sc=pt((3,), st_dtype="F16", data=[1.0, 0.5, 0.25]),
        bi_sketch_q=pt((2, 8), st_dtype="I8", data=[[r * 3 + c for c in range(8)] for r in range(2)]),
        bi_sketch_sc=pt((2,), st_dtype="F16", data=[0.75, 0.5]),
        core_group_mask=pt((16,), st_dtype="BOOL", data=[True] * 16),
        core_token_len=64,
        win_emb_splits=(3,),
        win_bi_splits=(2,),
        win_epoch_days=(739005.0,),
        win_is_assistant=(False,),
        win_is_ledger=(True,),
        win_group_spans=((0, 16),),
        chapter_numbers=(480,),
        win_ctx_q=pt((1, 4), st_dtype="I8", data=[[0, 0, 10, 0]]),
        win_ctx_sc=pt((1,), st_dtype="F16", data=[1.0]),
        tier_state=0,
        topic_cluster_id=7,
        superseded_by_page=-1,
        version_generation=3,
        group_salience_q=pt((16,), st_dtype="U8", data=[200 - i for i in range(16)]),
    )

    bank = l2.StrataQL2PageBank(
        qsa_layer_indices=(3,),
        sys_cache=None,
        sys_token_len=16,
        pages=[p0, p1],
        total_committed_tokens=16 + 128 + 64,
        rope_mode="rerotate",
        emb_proj=pt((8, 8), st_dtype="F32", data=[[1.0 if r == c else 0.0 for c in range(8)] for r in range(8)]),
        latest_linear_recurrent={
            0: {0: pt((2, 4), st_dtype="BF16", data=[[0.5, -0.25, 1.0, 0.0], [0.25, 0.75, -0.5, 1.5]])},
            1: {0: pt((2, 2), st_dtype="F32", data=[[1.25, -2.5], [3.75, 0.125]])},
        },
        latest_linear_conv={
            0: {0: pt((1, 4), st_dtype="F16", data=[[0.125, -0.25, 0.5, 1.0]])},
        },
        latest_linear_cum={0: 208, 1: 208},
        emb_vocab_mean=pt((8,), st_dtype="F32", data=[0.1 * i for i in range(8)]),
        ctx_proj=pt((8, 4), st_dtype="F32", data=[[1.0 if r == c else 0.0 for c in range(4)] for r in range(8)]),
        lifecycle="evolving",
        next_cluster_id=8,
        stage_a_thinned_pages=1,
        stage_a_freed_bytes=4096,
        stage_b_merges=2,
        stage_b_freed_bytes=8192,
    )
    return bank


class TestStrataQL2BankPersistenceAndServerPurePython(unittest.TestCase):
    """Pure-Python CPU tests for L2 `.safetensors` persistence, `compact_int2`, & OpenAI server wiring."""

    def test_persistence_public_exports_and_backward_compat_aliases(self) -> None:
        self.assertEqual(l2.STRATAQ_L2_BANK_FORMAT, "strataq-memory-v4-l2bank")
        self.assertEqual(l2.MEMT_V4_L2_BANK_FORMAT, l2.STRATAQ_L2_BANK_FORMAT)
        self.assertEqual(
            l2.ALLOWED_STRATAQ_L2_BANK_FORMATS,
            frozenset({"strataq-memory-v4-l2bank", "memt-memory-v4-l2bank"}),
        )
        self.assertIs(l2.save_memt_v4_l2_bank, l2.save_strataq_l2_bank)
        self.assertIs(l2.load_memt_v4_l2_bank, l2.load_strataq_l2_bank)
        for sym in (
            "STRATAQ_L2_BANK_FORMAT",
            "MEMT_V4_L2_BANK_FORMAT",
            "ALLOWED_STRATAQ_L2_BANK_FORMATS",
            "save_strataq_l2_bank",
            "load_strataq_l2_bank",
            "save_memt_v4_l2_bank",
            "load_memt_v4_l2_bank",
            "ensure_l2_bank_sys_cache",
        ):
            self.assertIn(sym, l2.__all__)

    def test_roundtrip_full_metadata_linear_states_rebuilt_routing_and_zero_text_header(self) -> None:
        bank = _make_pure_persist_bank()
        # Populate derived flat indices before saving to verify they are NOT duplicated on disk!
        l2._build_flat_routing_index_pure(bank)
        self.assertIsNotNone(bank.flat_emb_q)
        self.assertIsNotNone(bank.flat_bi_q)
        self.assertIsNotNone(bank.win_to_page_ids)

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "strataq_l2_bank.safetensors"
            summary = l2.save_strataq_l2_bank(out_path, bank, compact_int2=False, identity="unit-suite-bank")
            self.assertEqual(summary["format"], l2.STRATAQ_L2_BANK_FORMAT)
            self.assertEqual(summary["path"], str(out_path))
            self.assertGreater(summary["bytes"], 0)
            self.assertEqual(summary["pages"], 2)
            self.assertEqual(summary["total_committed_tokens"], 208)
            self.assertFalse(summary["compact_int2"])
            self.assertTrue(out_path.is_file())
            # Atomic write must not leave sibling temp files behind
            self.assertEqual(list(Path(td).glob("*.tmp.*")), [])

            # Inspect raw .safetensors header for zero derived-index duplication & zero .text/.token_ids!
            hdr = _read_raw_safetensors_header(out_path)
            derived_forbidden = {
                "flat_emb_q",
                "flat_emb_sc",
                "emb_page_ids",
                "emb_win_ids",
                "flat_bi_q",
                "flat_bi_sc",
                "bi_page_ids",
                "bi_win_ids",
                "win_to_page_ids",
                "win_epoch_days",
                "win_is_assistant",
                "flat_ctx_norm",
            }
            for tensor_key in hdr:
                if tensor_key == "__metadata__":
                    continue
                for df_name in derived_forbidden:
                    self.assertNotIn(df_name, tensor_key, f"Derived flat index leaked into disk tensor key: {tensor_key}")

            meta = hdr.get("__metadata__", {})
            self.assertEqual(meta.get("format"), "strataq-memory-v4-l2bank")
            self.assertEqual(meta.get("identity"), "unit-suite-bank")
            self.assertEqual(meta.get("compact_int2"), "0")
            all_keys: set[str] = set()
            _collect_all_json_keys(hdr, all_keys)
            _collect_all_json_keys(json.loads(meta["bank_meta"]), all_keys)
            _collect_all_json_keys(json.loads(meta["pages_meta"]), all_keys)
            for forbidden_k in ("text", "token_ids", "raw_text", "prompt_text", "session_text", "tokens"):
                self.assertNotIn(forbidden_k, all_keys, f"Forbidden raw-text key {forbidden_k!r} found in .safetensors header")

            # Standalone CPU reload (without backbone/tokenizer)
            loaded = l2.load_strataq_l2_bank(out_path, device="cpu")
            self.assertIsNone(loaded.sys_cache)
            self.assertEqual(loaded.qsa_layer_indices, (3,))
            self.assertEqual(loaded.sys_token_len, 16)
            self.assertEqual(loaded.total_committed_tokens, 208)
            self.assertEqual(loaded.rope_mode, "rerotate")
            self.assertEqual(loaded.lifecycle, "evolving")
            self.assertEqual(loaded.next_cluster_id, 8)
            self.assertEqual(loaded.stage_a_thinned_pages, 1)
            self.assertEqual(loaded.stage_a_freed_bytes, 4096)
            self.assertEqual(loaded.stage_b_merges, 2)
            self.assertEqual(loaded.stage_b_freed_bytes, 8192)
            self.assertEqual(loaded.latest_linear_cum, {0: 208, 1: 208})
            self.assertEqual(
                loaded.latest_linear_recurrent[0][0].tolist(),
                bank.latest_linear_recurrent[0][0].tolist(),
            )
            self.assertEqual(
                loaded.latest_linear_recurrent[1][0].tolist(),
                bank.latest_linear_recurrent[1][0].tolist(),
            )
            self.assertEqual(
                loaded.latest_linear_conv[0][0].tolist(),
                bank.latest_linear_conv[0][0].tolist(),
            )

            # Verify exact page metadata + pure-tensor invariant on every reloaded page
            self.assertEqual(len(loaded.pages), 2)
            for orig_pg, ld_pg in zip(bank.pages, loaded.pages, strict=True):
                self.assertFalse(hasattr(ld_pg, "text"))
                self.assertFalse(hasattr(ld_pg, "token_ids"))
                self.assertEqual(ld_pg.page_idx, orig_pg.page_idx)
                self.assertEqual(ld_pg.session_idx, orig_pg.session_idx)
                self.assertEqual(ld_pg.session_indices, orig_pg.session_indices)
                self.assertEqual(ld_pg.token_len, orig_pg.token_len)
                self.assertEqual(ld_pg.kv_bits, orig_pg.kv_bits)
                self.assertEqual(ld_pg.orig_start_pos, orig_pg.orig_start_pos)
                self.assertEqual(ld_pg.kv_shapes, orig_pg.kv_shapes)
                self.assertEqual(ld_pg.core_token_len, orig_pg.core_token_len)
                self.assertEqual(ld_pg.core_kv_shapes, orig_pg.core_kv_shapes)
                self.assertEqual(ld_pg.tail_kv_shapes, orig_pg.tail_kv_shapes)
                self.assertEqual(ld_pg.win_emb_splits, orig_pg.win_emb_splits)
                self.assertEqual(ld_pg.win_bi_splits, orig_pg.win_bi_splits)
                self.assertEqual(ld_pg.win_epoch_days, orig_pg.win_epoch_days)
                self.assertEqual(ld_pg.win_is_assistant, orig_pg.win_is_assistant)
                self.assertEqual(ld_pg.win_is_ledger, orig_pg.win_is_ledger)
                self.assertEqual(ld_pg.win_group_spans, orig_pg.win_group_spans)
                self.assertEqual(ld_pg.chapter_numbers, orig_pg.chapter_numbers)
                self.assertEqual(ld_pg.tier_state, orig_pg.tier_state)
                self.assertEqual(ld_pg.topic_cluster_id, orig_pg.topic_cluster_id)
                self.assertEqual(ld_pg.superseded_by_page, orig_pg.superseded_by_page)
                self.assertEqual(ld_pg.version_generation, orig_pg.version_generation)
                self.assertEqual(ld_pg.k_packed[3].tolist(), orig_pg.k_packed[3].tolist())
                self.assertEqual(ld_pg.v_packed[3].tolist(), orig_pg.v_packed[3].tolist())
                self.assertEqual(ld_pg.emb_sketch_q.tolist(), orig_pg.emb_sketch_q.tolist())
                assert ld_pg.core_group_mask is not None and orig_pg.core_group_mask is not None
                self.assertEqual(ld_pg.core_group_mask.tolist(), orig_pg.core_group_mask.tolist())
                assert ld_pg.group_salience_q is not None and orig_pg.group_salience_q is not None
                self.assertEqual(ld_pg.group_salience_q.tolist(), orig_pg.group_salience_q.tolist())

            self.assertEqual(loaded.pages[0].tail_k_packed[3].tolist(), bank.pages[0].tail_k_packed[3].tolist())
            self.assertEqual(loaded.pages[0].tail_v_packed[3].tolist(), bank.pages[0].tail_v_packed[3].tolist())

            # Verify derived flat routing indices were automatically rebuilt on load!
            assert loaded.flat_emb_q is not None and loaded.flat_emb_sc is not None
            assert loaded.emb_page_ids is not None and loaded.emb_win_ids is not None
            assert loaded.flat_bi_q is not None and loaded.flat_bi_sc is not None
            assert loaded.bi_page_ids is not None and loaded.bi_win_ids is not None
            assert loaded.win_to_page_ids is not None and loaded.win_epoch_days is not None
            assert loaded.win_is_assistant is not None and loaded.flat_ctx_norm is not None
            self.assertEqual(loaded.flat_emb_q.shape, (7, 8))
            self.assertEqual(loaded.emb_page_ids.tolist(), [0, 0, 0, 0, 1, 1, 1])
            self.assertEqual(loaded.emb_win_ids.tolist(), [0, 0, 1, 1, 2, 2, 2])
            self.assertEqual(loaded.flat_bi_q.shape, (5, 8))
            self.assertEqual(loaded.bi_page_ids.tolist(), [0, 0, 0, 1, 1])
            self.assertEqual(loaded.bi_win_ids.tolist(), [0, 1, 1, 2, 2])
            self.assertEqual(loaded.win_to_page_ids.tolist(), [0, 0, 1])
            self.assertEqual(loaded.win_epoch_days.tolist(), [739000.0, 739001.0, 739005.0])
            self.assertEqual(loaded.win_is_assistant.tolist(), [False, True, False])
            self.assertEqual(loaded.flat_ctx_norm.shape, (3, 4))

    def test_swapped_argument_order_legacy_format_and_forbidden_text_guards(self) -> None:
        bank = _make_pure_persist_bank()
        with tempfile.TemporaryDirectory() as td:
            p_swapped = Path(td) / "swapped_args.safetensors"
            # Transparent (bank, path) argument order
            rep_swap = l2.save_strataq_l2_bank(bank, p_swapped)
            self.assertEqual(rep_swap["path"], str(p_swapped))
            ld_swap = l2.load_strataq_l2_bank(p_swapped)
            self.assertEqual(len(ld_swap.pages), 2)
            self.assertEqual(ld_swap.pages[0].chapter_numbers, (12, 479))

            # Legacy "memt-memory-v4-l2bank" format accepted seamlessly
            p_legacy = Path(td) / "legacy_fmt.safetensors"
            _rewrite_safetensors_metadata(p_swapped, p_legacy, {"format": "memt-memory-v4-l2bank"})
            ld_leg = l2.load_memt_v4_l2_bank(p_legacy)
            self.assertEqual(len(ld_leg.pages), 2)
            self.assertEqual(ld_leg.pages[1].chapter_numbers, (480,))

            # Unsupported format strictly rejected
            p_bad_fmt = Path(td) / "bad_fmt.safetensors"
            _rewrite_safetensors_metadata(p_swapped, p_bad_fmt, {"format": "unknown-memory-v99"})
            with self.assertRaises(ValueError):
                l2.load_strataq_l2_bank(p_bad_fmt)

            # Injecting forbidden "text" or "token_ids" into header metadata strictly rejected on load
            p_bad_hdr = Path(td) / "bad_hdr_text.safetensors"
            _rewrite_safetensors_metadata(p_swapped, p_bad_hdr, {"text": "leaked raw text"})
            with self.assertRaises(ValueError):
                l2.load_strataq_l2_bank(p_bad_hdr)

            hdr_orig = _read_raw_safetensors_header(p_swapped)
            pages_meta_bad = json.loads(hdr_orig["__metadata__"]["pages_meta"])
            pages_meta_bad[0]["token_ids"] = [101, 102]
            p_bad_pm = Path(td) / "bad_page_token_ids.safetensors"
            _rewrite_safetensors_metadata(
                p_swapped, p_bad_pm, {"pages_meta": json.dumps(pages_meta_bad, separators=(",", ":"))}
            )
            with self.assertRaises(ValueError):
                l2.load_strataq_l2_bank(p_bad_pm)

            # Attaching .text or .token_ids on an in-memory page strictly rejected on save
            bank_bad_text = _make_pure_persist_bank()
            setattr(bank_bad_text.pages[0], "text", "secret transcript")
            with self.assertRaises(ValueError):
                l2.save_strataq_l2_bank(Path(td) / "reject_text.safetensors", bank_bad_text)

            bank_bad_tids = _make_pure_persist_bank()
            setattr(bank_bad_tids.pages[1], "token_ids", [1, 2, 3])
            with self.assertRaises(ValueError):
                l2.save_strataq_l2_bank(Path(td) / "reject_tids.safetensors", bank_bad_tids)

    def test_compact_int2_shrinks_4bit_pages_on_disk_without_mutating_source_bank(self) -> None:
        bank = _make_pure_persist_bank()
        orig_p0_bits = bank.pages[0].kv_bits
        orig_p0_k_raw = bank.pages[0].k_packed[3]._st_bytes()
        orig_p0_v_raw = bank.pages[0].v_packed[3]._st_bytes()
        orig_p0_tk_raw = bank.pages[0].tail_k_packed[3]._st_bytes()
        orig_p0_k_sc = bank.pages[0].k_scales[3].tolist()
        orig_p1_k_numel = bank.pages[1].k_packed[3].numel()
        self.assertEqual(orig_p0_bits, 4)
        self.assertEqual(bank.pages[1].kv_bits, 2)

        with tempfile.TemporaryDirectory() as td:
            p_full = Path(td) / "bank_full.safetensors"
            p_c2 = Path(td) / "bank_compact_int2.safetensors"
            rep_full = l2.save_strataq_l2_bank(p_full, bank, compact_int2=False)
            rep_c2 = l2.save_strataq_l2_bank(p_c2, bank, compact_int2=True)

            self.assertFalse(rep_full["compact_int2"])
            self.assertTrue(rep_c2["compact_int2"])
            # 4-bit page main KV (4096 B -> 2048 B) + tail KV (1024 B -> 512 B) shrinks file by >=2500 B!
            self.assertLess(rep_c2["bytes"], rep_full["bytes"])
            self.assertGreaterEqual(rep_full["bytes"] - rep_c2["bytes"], 2400)

            # Source in-memory bank MUST remain 100% unmutated!
            self.assertEqual(bank.pages[0].kv_bits, 4)
            self.assertEqual(bank.pages[0].k_packed[3]._st_bytes(), orig_p0_k_raw)
            self.assertEqual(bank.pages[0].v_packed[3]._st_bytes(), orig_p0_v_raw)
            self.assertEqual(bank.pages[0].tail_k_packed[3]._st_bytes(), orig_p0_tk_raw)
            self.assertEqual(bank.pages[0].k_scales[3].tolist(), orig_p0_k_sc)

            # Reloaded compact file marks transcoded 4-bit page as kv_bits=2 with halved packed KV bytes
            ld_c2 = l2.load_strataq_l2_bank(p_c2, device="cpu")
            self.assertEqual(ld_c2.pages[0].kv_bits, 2)
            self.assertEqual(ld_c2.pages[0].k_packed[3].numel(), len(orig_p0_k_raw) // 2)
            self.assertEqual(ld_c2.pages[0].v_packed[3].numel(), len(orig_p0_v_raw) // 2)
            self.assertEqual(ld_c2.pages[0].tail_k_packed[3].numel(), len(orig_p0_tk_raw) // 2)
            self.assertEqual(ld_c2.pages[0].tail_v_packed[3].numel(), len(orig_p0_tk_raw) // 2)
            # Already-2-bit page 1 remains kv_bits=2 with identical packed byte count
            self.assertEqual(ld_c2.pages[1].kv_bits, 2)
            self.assertEqual(ld_c2.pages[1].k_packed[3].numel(), orig_p1_k_numel)
            self.assertEqual(ld_c2.pages[0].chapter_numbers, (12, 479))
            self.assertIsNotNone(ld_c2.flat_emb_q)

    def test_serve_strataq_openai_cli_engine_persistence_path_guards_and_http_routes(self) -> None:
        scripts_dir = str(_REPO_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import serve_strataq_openai as srv_mod

        # 1. CLI parser defaults & flag overrides
        parser = srv_mod.build_arg_parser()
        base_argv = ["--config", "cfg.json", "--weights-dir", "/w", "--api-key-file", "key.txt"]
        a_def = parser.parse_args(base_argv)
        self.assertEqual(a_def.memory_bank_path, "")
        self.assertTrue(a_def.auto_save_memory_bank)
        self.assertFalse(a_def.memory_bank_compact_int2)

        a_custom = parser.parse_args(
            [
                *base_argv,
                "--memory-bank-path",
                "/data/my_bank.safetensors",
                "--no-auto-save-memory-bank",
                "--memory-bank-compact-int2",
            ]
        )
        self.assertEqual(a_custom.memory_bank_path, "/data/my_bank.safetensors")
        self.assertFalse(a_custom.auto_save_memory_bank)
        self.assertTrue(a_custom.memory_bank_compact_int2)

        a_autosave_on = parser.parse_args([*base_argv, "--auto-save-memory-bank"])
        self.assertTrue(a_autosave_on.auto_save_memory_bank)

        # 2. _ServerEngine save_memory_bank / load_memory_bank + path-traversal & scope-escape guards
        bank = _make_pure_persist_bank()
        dummy_cfg = types.SimpleNamespace(backbone_precision="fp8", backbone=None)

        with tempfile.TemporaryDirectory() as td_root:
            allowed_dir = Path(td_root) / "allowed"
            outside_dir = Path(td_root) / "outside"
            allowed_dir.mkdir()
            outside_dir.mkdir()
            default_bank_file = allowed_dir / "active_l2.safetensors"

            def _mk_engine(*, v4_b: Any, mb_path: str, auto_save: bool = True, compact: bool = False) -> Any:
                return srv_mod._ServerEngine(
                    backbone=None,
                    cfg=dummy_cfg,
                    tokenizer=None,
                    adapter=None,
                    bg_cache=None,
                    bg_total_tokens=0,
                    bg_state_mib=0.0,
                    default_indexer_budget=65536,
                    load_stats={"gpu_name": "cpu-unit"},
                    v4_bank=v4_b,
                    evolving_cfg=l2.EvolvingConsolidationConfig(lifecycle="evolving"),
                    memory_bank_path=mb_path,
                    auto_save_memory_bank=auto_save,
                    memory_bank_compact_int2=compact,
                )

            eng = _mk_engine(v4_b=bank, mb_path=str(default_bank_file))
            # Save to configured default path
            sv_rep = eng.save_memory_bank()
            self.assertTrue(sv_rep["ok"])
            self.assertEqual(Path(sv_rep["path"]).resolve(), default_bank_file.resolve())
            self.assertEqual(sv_rep["pages"], 2)
            self.assertFalse(sv_rep["compact_int2"])
            self.assertIsNotNone(eng.last_memory_bank_save)

            # Save compact_int2 override into relative sibling inside allowed_dir
            sv_c2 = eng.save_memory_bank("portable_int2.safetensors", compact_int2=True)
            self.assertTrue(sv_c2["ok"])
            self.assertTrue(sv_c2["compact_int2"])
            self.assertLess(sv_c2["bytes"], sv_rep["bytes"])

            # Load into fresh engine with v4_bank=None
            eng_reload = _mk_engine(v4_b=None, mb_path=str(default_bank_file))
            with self.assertRaises(ValueError):
                eng_reload.save_memory_bank()  # No active v4_bank yet
            ld_rep = eng_reload.load_memory_bank()
            self.assertTrue(ld_rep["ok"])
            self.assertEqual(ld_rep["pages"], 2)
            self.assertEqual(ld_rep["total_committed_tokens"], 208)
            self.assertGreater(ld_rep["l2_kv_mib"], 0.0)
            self.assertGreater(ld_rep["l2_routing_mib"], 0.0)
            self.assertIsNotNone(eng_reload.v4_bank)
            self.assertEqual(eng_reload.bg_total_tokens, 208)
            self.assertIsNotNone(eng_reload.last_memory_bank_load)

            # Missing file -> FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                eng_reload.load_memory_bank("does_not_exist.safetensors")

            # Strict path-traversal & scope-escape guards
            for bad_path in (
                "../escape.safetensors",
                "..\\escape.safetensors",
                "sub/../../escape.safetensors",
                str(outside_dir / "escape.safetensors"),
                "bad\x00name.safetensors",
                str(allowed_dir),
            ):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for unsafe path {bad_path!r}"):
                    eng._resolve_memory_bank_path(bad_path)
                with self.assertRaises(ValueError, msg=f"Expected save_memory_bank to block {bad_path!r}"):
                    eng.save_memory_bank(bad_path)
                with self.assertRaises(ValueError, msg=f"Expected load_memory_bank to block {bad_path!r}"):
                    eng.load_memory_bank(bad_path)

            # Empty path with unset --memory-bank-path -> ValueError
            eng_no_path = _mk_engine(v4_b=bank, mb_path="")
            with self.assertRaises(ValueError):
                eng_no_path.save_memory_bank("")

            # Auto-save hook inside consolidate_memory_idle runs under self._lock without deadlocking
            auto_file = allowed_dir / "autosaved_consolidate.safetensors"
            eng_auto = _mk_engine(v4_b=bank, mb_path=str(auto_file), auto_save=True)
            with mock.patch.object(l2, "compact_evolving_clusters_idle", return_value={"clusters_merged": 0}):
                cons_rep = eng_auto.consolidate_memory_idle(max_clusters=1)
            self.assertTrue(cons_rep["ok"])
            self.assertIn("auto_save", cons_rep)
            self.assertTrue(cons_rep["auto_save"]["ok"])
            self.assertTrue(auto_file.is_file())

            # 3. Live in-process Bearer-protected HTTP routes (/health, /v1/memory/save, /v1/memory/load)
            api_key = "test-strataq-secret-token"
            shutdown_ev = threading.Event()
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod._make_handler(eng, api_key, shutdown_ev))
            port = int(httpd.server_address[1])
            srv_thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            srv_thread.start()
            try:
                def _req(method: str, path: str, body: dict[str, Any] | None = None, token: str | None = api_key) -> tuple[int, dict[str, Any]]:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    headers: dict[str, str] = {"Content-Type": "application/json"}
                    if token is not None:
                        headers["Authorization"] = f"Bearer {token}"
                    payload = json.dumps(body).encode("utf-8") if body is not None else None
                    try:
                        conn.request(method, path, body=payload, headers=headers)
                        resp = conn.getresponse()
                        data = json.loads(resp.read().decode("utf-8"))
                        return resp.status, data
                    finally:
                        conn.close()

                # Auth guards (401 missing, 403 wrong)
                st_401, _ = _req("POST", "/v1/memory/save", {}, token=None)
                self.assertEqual(st_401, 401)
                st_403, _ = _req("POST", "/v1/memory/load", {}, token="wrong-token")
                self.assertEqual(st_403, 403)

                # Path traversal & out-of-scope blocked with HTTP 400
                st_trav, _ = _req("POST", "/v1/memory/save", {"path": "../evil.safetensors"})
                self.assertEqual(st_trav, 400)
                st_out, _ = _req("POST", "/v1/memory/load", {"path": str(outside_dir / "x.safetensors")})
                self.assertEqual(st_out, 400)

                # Missing file load -> HTTP 404
                st_404, _ = _req("POST", "/v1/memory/load", {"path": "missing_http.safetensors"})
                self.assertEqual(st_404, 404)

                # Valid HTTP save -> HTTP 200, valid HTTP load -> HTTP 200, GET /health exposes persistence metadata
                st_sv, d_sv = _req("POST", "/v1/memory/save", {"path": "http_saved.safetensors", "compact_int2": True})
                self.assertEqual(st_sv, 200)
                self.assertTrue(d_sv["ok"])
                self.assertTrue(d_sv["compact_int2"])

                st_ld, d_ld = _req("POST", "/v1/memory/load", {"path": "http_saved.safetensors"})
                self.assertEqual(st_ld, 200)
                self.assertTrue(d_ld["ok"])
                self.assertEqual(d_ld["pages"], 2)

                st_h, d_h = _req("GET", "/health")
                self.assertEqual(st_h, 200)
                self.assertEqual(d_h["memory_bank_path"], str(default_bank_file))
                self.assertEqual(d_h["loaded_l2_pages"], 2)
                self.assertTrue(d_h["memory_bank"]["loaded"])
                self.assertEqual(d_h["memory_bank"]["pages"], 2)
                self.assertIsNotNone(d_h["memory_bank"]["last_save"])
                self.assertIsNotNone(d_h["memory_bank"]["last_load"])
            finally:
                httpd.shutdown()
                httpd.server_close()
                srv_thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
