"""Pure-Python stdlib unit tests for Plan C Dual-Stage Version-Aware Evolving Memory Lifecycle (0 PyTorch)."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest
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
                    "import sys, strataq.memory.qsa_l2_page_bank as m; "
                    "assert 'torch' not in sys.modules; "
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
