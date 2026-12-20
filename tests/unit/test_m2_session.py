"""Pure-Python unit tests for M2 Feature F9: StrataQSession & ReferenceMemorySessionBackend."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from strataq.config import StrataQConfig
from strataq.memory.state import MemoryStatePool, SessionMemoryState
from strataq.session import (
    StrataQSession,
    ReferenceMemorySessionBackend,
    SessionClosedError,
    SessionError,
    SessionLeaseError,
    SessionTransactionError,
)
from strataq.snapshot import SnapshotError, inspect_memory_snapshot
from strataq.tokenizer import Qwen4ChatAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tiny_config() -> StrataQConfig:
    return StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )


def _canonical_35b_config() -> StrataQConfig:
    return StrataQConfig.from_json_file(REPO_ROOT / "configs" / "qwen4_35b_a3b_strataq.json")


# ---------------------------------------------------------------------------
# 1. Core Lifecycle, Genuine Reference Math Signal & Ablation
# ---------------------------------------------------------------------------


def test_session_chat_commit_true_vs_false() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg)

    assert sess.epoch == 0
    assert sess.get_state_stats()["is_empty"] is True
    assert sess.get_state_stats()["resident_bytes"] == 0

    # commit=False leaves memory state and epoch completely untouched.
    r0 = sess.chat("Hello without commit", commit=False)
    assert "memory_read=off" in r0.content
    assert sess.epoch == 0
    assert sess.get_state_stats()["is_empty"] is True
    assert sess.get_state_stats()["resident_bytes"] == 0
    assert len(sess.history) == 0

    # commit=True writes via genuine Stable GDN-2 reference_math and advances epoch.
    r1 = sess.chat("My kitten is named memmy.", commit=True)
    assert r1.content != ""
    assert sess.epoch >= 1
    assert sess.get_state_stats()["is_empty"] is False
    assert sess.get_state_stats()["has_written"] is True
    assert len(sess.history) == 2

    # Subsequent query reads non-zero Stable GDN-2 state.
    r2 = sess.chat("What is my kitten named?", commit=False)
    assert "memory_read=on" in r2.content
    assert "norm=0.000000" not in r2.content
    assert "digest=zero" not in r2.content


def test_session_memory_read_ablation_and_reset() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg)
    sess.ingest("The secret project codename is Orion-42.")

    r_on = sess.chat("What is the codename?", commit=False)
    assert "memory_read=on" in r_on.content

    sess.set_memory_read(False)
    assert sess.memory_read is False
    r_off = sess.chat("What is the codename?", commit=False)
    assert "memory_read=off" in r_off.content
    assert "digest=zero" in r_off.content
    assert r_off.content != r_on.content

    # Re-enabling memory_read restores the exact same readout from unchanged M_t.
    sess.set_memory_read(True)
    r_on_again = sess.chat("What is the codename?", commit=False)
    assert r_on_again.content == r_on.content

    # reset() clears M_t and restores lazy-zero state.
    prev_epoch = sess.epoch
    sess.reset()
    assert sess.epoch == prev_epoch + 1
    assert sess.get_state_stats()["is_empty"] is True
    assert sess.get_state_stats()["resident_bytes"] == 0
    r_post_reset = sess.chat("What is the codename?", commit=False)
    assert "memory_read=off" in r_post_reset.content


def test_session_ingest_multi_chunk_resets_cache_per_chunk() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg)

    before_resets = sess.cache_controller.reset_count
    report = sess.ingest(["Chunk alpha fact one.", "Chunk beta fact two."], chunk_tokens=8)
    assert report["chunks_processed"] >= 4
    assert report["tokens_committed"] > 0
    assert sess.cache_controller.reset_count >= before_resets + report["chunks_processed"] + 1


def test_session_commit_history() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg)
    msgs = [
        {"role": "user", "content": "Remember rule: answer in haiku."},
        {"role": "assistant", "content": "Rule noted cleanly."},
    ]
    res = sess.commit_history(msgs, reasoning_effort="low")
    assert res["messages_committed"] == 2
    assert res["tokens_committed"] > 0
    assert len(sess.history) == 2
    assert sess.get_state_stats()["has_written"] is True


# ---------------------------------------------------------------------------
# 2. Snapshot Persistence Round-Trip (Proves Zero Out-of-Band Cheat Tables!)
# ---------------------------------------------------------------------------


def test_session_snapshot_roundtrip_into_brand_new_session(tmp_path: Path) -> None:
    cfg = _tiny_config()
    snap_path = tmp_path / "memmy.safetensors"

    sess_a = StrataQSession(cfg, session_id="session-a")
    sess_a.ingest("My kitten is named memmy and loves salmon.")
    reply_a = sess_a.chat("Who is my kitten?", commit=False)
    assert "memory_read=on" in reply_a.content

    save_info = sess_a.save_state(snap_path, extra_metadata={"source": "unit-test"})
    assert snap_path.is_file()
    assert save_info["num_tensors"] == len(cfg.strataq.memory_layer_indices)

    inspected = inspect_memory_snapshot(snap_path)
    assert inspected["format"] == "strataq-memory-v1"
    assert inspected["identity"] == sess_a.snapshot_identity
    assert inspected["metadata"]["source"] == "unit-test"

    # Load into a completely fresh StrataQSession with a fresh ReferenceMemorySessionBackend.
    sess_b = StrataQSession(cfg, session_id="session-b")
    load_info = sess_b.load_state(snap_path, strict_identity=True)
    assert load_info["strict_identity"] is True

    # Exact bit-identical readout proves zero hidden side-channel memory!
    reply_b = sess_b.chat("Who is my kitten?", commit=False)
    assert reply_b.content == reply_a.content

    # Different ingested content produces a distinct readout digest.
    sess_c = StrataQSession(cfg, session_id="session-c")
    sess_c.ingest("Completely different fact about astronomy and pulsars.")
    reply_c = sess_c.chat("Who is my kitten?", commit=False)
    assert reply_c.content != reply_a.content


def test_session_load_state_strict_identity_mismatch_rolls_back(tmp_path: Path) -> None:
    cfg = _tiny_config()
    snap_path = tmp_path / "tmpl_a.safetensors"

    adapter_a = Qwen4ChatAdapter.from_config(cfg, chat_template="TEMPLATE_A")
    adapter_b = Qwen4ChatAdapter.from_config(cfg, chat_template="TEMPLATE_B")

    sess_a = StrataQSession(cfg, chat_adapter=adapter_a)
    sess_a.ingest("Important memory A")
    sess_a.save_state(snap_path)

    sess_b = StrataQSession(cfg, chat_adapter=adapter_b)
    assert sess_b.epoch == 0
    assert sess_b.get_state_stats()["resident_bytes"] == 0

    with pytest.raises(SnapshotError):
        sess_b.load_state(snap_path, strict_identity=True)

    # Strict rollback preserved lazy-zero state & epoch == 0.
    assert sess_b.epoch == 0
    assert sess_b.get_state_stats()["resident_bytes"] == 0

    # strict_identity=False permits explicit override when geometry matches.
    sess_b.load_state(snap_path, strict_identity=False)
    assert sess_b.epoch == 1
    assert sess_b.get_state_stats()["has_written"] is True


# ---------------------------------------------------------------------------
# 3. Canonical 40 MiB Qwen4-35B-A3B Fast-Path on CPU DevBox
# ---------------------------------------------------------------------------


def test_canonical_40_mib_session_fast_active_tile_and_lazy_zero() -> None:
    cfg = _canonical_35b_config()
    t0 = time.perf_counter()
    sess = StrataQSession(cfg)

    stats_before = sess.get_state_stats()
    assert stats_before["state_bytes_fp32"] == 41_943_040
    assert stats_before["state_mib_fp32"] == 40.0
    assert stats_before["resident_bytes"] == 0
    assert isinstance(sess._backend, ReferenceMemorySessionBackend)
    assert sess._backend.uses_active_tile is True

    sess.ingest("Canonical 40 MiB memory write test.")
    resp = sess.chat("Recall canonical 40 MiB fact.", commit=False)
    stats_after = sess.get_state_stats()
    elapsed = time.perf_counter() - t0

    assert "memory_read=on" in resp.content
    assert stats_after["state_bytes_fp32"] == 41_943_040
    assert stats_after["has_written"] is True
    assert elapsed < 2.0, f"40 MiB canonical session took too long on DevBox: {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# 4. Lease & Epoch Conflict Semantics, Shared Pool Isolation & Close Guards
# ---------------------------------------------------------------------------


def test_session_lease_and_epoch_enforcement() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg, lease_token="lease-v1")
    sess.validate_lease("lease-v1", expected_epoch=0)

    with pytest.raises(SessionLeaseError):
        sess.validate_lease("wrong-lease")
    with pytest.raises(SessionLeaseError):
        sess.validate_lease("lease-v1", expected_epoch=1)
    with pytest.raises(SessionLeaseError):
        sess.validate_lease("lease-v1", expected_epoch=True)  # type: ignore[arg-type]

    # Mutating call with wrong epoch fails before touching state.
    with pytest.raises(SessionLeaseError):
        sess.ingest("blocked", lease_token="lease-v1", expected_epoch=99)
    assert sess.epoch == 0

    # CAS lease rotation
    new_tok = sess.acquire_lease("lease-v2", expected_lease="lease-v1", expected_epoch=0)
    assert new_tok == "lease-v2"
    with pytest.raises(SessionLeaseError):
        sess.validate_lease("lease-v1")
    sess.validate_lease("lease-v2", expected_epoch=0)


def test_session_close_idempotent_and_shared_pool_safe() -> None:
    cfg = _tiny_config()
    pool = MemoryStatePool(cfg, max_sessions=4)

    s1 = StrataQSession(cfg, state_pool=pool, session_id="s1")
    s2 = StrataQSession(cfg, state_pool=pool, session_id="s2")
    s1.ingest("data for s1")
    s2.ingest("data for s2")

    s1.close()
    assert s1.closed is True
    # Idempotent second close
    s1.close()
    # Post-close telemetry remains safe
    stats_closed = s1.get_state_stats()
    assert stats_closed["closed"] is True
    assert stats_closed["epoch"] == s1.epoch

    # Operations after close raise SessionClosedError
    with pytest.raises(SessionClosedError):
        s1.chat("after close")
    with pytest.raises(SessionClosedError):
        s1.ingest("after close")
    with pytest.raises(SessionClosedError):
        s1.reset()

    # Sibling session s2 in shared pool is completely unaffected!
    assert pool.has("s2") is True
    assert pool.has("s1") is False
    r2 = s2.chat("check s2 still alive", commit=False)
    assert "memory_read=on" in r2.content

    with StrataQSession(cfg, state_pool=pool, session_id="s3") as s3:
        assert not s3.closed
    assert s3.closed is True
    assert pool.has("s3") is False


# ---------------------------------------------------------------------------
# 5. Atomic Transaction Rollback Under Faulty Backends & Re-Entrancy
# ---------------------------------------------------------------------------


class _CrashingOnChunk2Backend:
    def __init__(self) -> None:
        self.calls = 0

    def generate(
        self,
        prompt: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        memory_read: bool = True,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        _ = (prompt, input_ids, session_state, memory_read, max_new_tokens, kwargs)
        return "ok"

    def commit(
        self,
        text: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        chunk_tokens: int | None = None,
        **kwargs: Any,
    ) -> Mapping[int, Any] | None:
        _ = (text, input_ids, chunk_tokens, kwargs)
        self.calls += 1
        # Directly mutate layer 3 on chunk 1, then crash on chunk 2!
        session_state.layer(3).set_value((0, 0, 0, 0), 3.25)
        if self.calls == 2:
            raise RuntimeError("simulated mid-ingest failure on chunk 2")
        return None


def test_atomic_rollback_preserves_lazy_zero_on_mid_ingest_crash() -> None:
    cfg = _tiny_config()
    backend = _CrashingOnChunk2Backend()
    sess = StrataQSession(cfg, backend=backend)

    assert sess.get_state_stats()["resident_bytes"] == 0
    with pytest.raises(SessionTransactionError, match="mid-ingest failure"):
        sess.ingest(["chunk one", "chunk two", "chunk three"])

    # Rolled back to exact pre-transaction state AND preserved lazy-zero resident_bytes == 0!
    assert sess.epoch == 0
    assert sess.get_state_stats()["is_empty"] is True
    assert sess.get_state_stats()["resident_bytes"] == 0
    assert sess.history == ()


class _BadPayloadBackend:
    def __init__(self, payload: Mapping[int, Any]) -> None:
        self._payload = payload

    def generate(
        self,
        prompt: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        memory_read: bool = True,
        max_new_tokens: int = 256,
        **kwargs: Any,
    ) -> str:
        _ = (prompt, input_ids, session_state, memory_read, max_new_tokens, kwargs)
        return "reply"

    def commit(
        self,
        text: str,
        input_ids: Sequence[int],
        session_state: SessionMemoryState,
        *,
        chunk_tokens: int | None = None,
        **kwargs: Any,
    ) -> Mapping[int, Any] | None:
        _ = (text, input_ids, session_state, chunk_tokens, kwargs)
        return self._payload


def test_atomic_rollback_rejects_nan_wrong_shape_and_missing_layer() -> None:
    cfg = _tiny_config()

    # Wrong layer key
    sess_key = StrataQSession(cfg, backend=_BadPayloadBackend({99: b""}))
    with pytest.raises(SessionTransactionError, match="layer key mismatch"):
        sess_key.ingest("test")
    assert sess_key.epoch == 0
    assert sess_key.get_state_stats()["resident_bytes"] == 0

    # Wrong byte length
    sess_len = StrataQSession(cfg, backend=_BadPayloadBackend({3: b"\x00" * 16}))
    with pytest.raises(SessionTransactionError, match="byte length"):
        sess_len.ingest("test")
    assert sess_len.epoch == 0

    # NaN payload (in nested list)
    nan_nested = [[[[float("nan")] * 64 for _ in range(64)] for _ in range(4)]]
    sess_nan = StrataQSession(cfg, backend=_BadPayloadBackend({3: nan_nested}))
    with pytest.raises(SessionTransactionError, match="Non-finite"):
        sess_nan.ingest("test")
    assert sess_nan.epoch == 0
    assert sess_nan.get_state_stats()["resident_bytes"] == 0


def test_reentrant_transaction_blocked() -> None:
    cfg = _tiny_config()
    holder: dict[str, StrataQSession] = {}

    class _ReentrantBackend:
        def generate(
            self,
            prompt: str,
            input_ids: Sequence[int],
            session_state: SessionMemoryState,
            *,
            memory_read: bool = True,
            max_new_tokens: int = 256,
            **kwargs: Any,
        ) -> str:
            _ = (prompt, input_ids, session_state, memory_read, max_new_tokens, kwargs)
            holder["sess"].ingest("re-entrant nested write")
            return "never"

        def commit(
            self,
            text: str,
            input_ids: Sequence[int],
            session_state: SessionMemoryState,
            *,
            chunk_tokens: int | None = None,
            **kwargs: Any,
        ) -> Mapping[int, Any] | None:
            _ = (text, input_ids, session_state, chunk_tokens, kwargs)
            return None

    sess = StrataQSession(cfg, backend=_ReentrantBackend())
    holder["sess"] = sess
    with pytest.raises(SessionTransactionError, match="Re-entrant"):
        sess.chat("trigger reentrancy")
    assert sess.epoch == 0


def test_session_strict_arg_validation() -> None:
    cfg = _tiny_config()
    sess = StrataQSession(cfg)
    with pytest.raises(SessionError):
        sess.set_memory_read(1)  # type: ignore[arg-type]
    with pytest.raises(SessionError):
        sess.chat("hi", commit=1)  # type: ignore[arg-type]
    with pytest.raises(SessionError):
        sess.ingest(123)  # type: ignore[arg-type]
    with pytest.raises(SessionError):
        sess.load_state("x.safetensors", strict_identity=1)  # type: ignore[arg-type]


def test_session_mos_e2_empty_ingest_include_history_and_corrupt_snapshot_rollback(
    tmp_path: Path,
) -> None:
    tiny_dict = _tiny_config().to_dict()
    tiny_dict["strataq"]["num_memory_experts"] = 2
    tiny_dict["strataq"]["head_dim"] = 16
    tiny_dict["backbone"]["head_dim"] = 16
    tiny_dict["backbone"]["hidden_size"] = 64
    tiny_dict["backbone"]["ple_embed_dim"] = 64
    tiny_dict["backbone"]["partial_rotary_factor"] = 1.0
    tiny_dict["backbone"]["mrope_section"] = [3, 3, 2]
    mos_cfg = StrataQConfig.from_dict(tiny_dict)

    sess = StrataQSession(mos_cfg)
    empty_res = sess.ingest("")
    assert empty_res["chunks_processed"] == 0
    assert sess.epoch == 0
    assert sess.get_state_stats()["resident_bytes"] == 0

    sess.ingest("MoS expert memory test fact.")
    r1 = sess.chat("Recall MoS fact.", commit=True, include_history=True)
    assert "memory_read=on" in r1.content
    pre_epoch = sess.epoch

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"not-a-valid-safetensors")
    with pytest.raises(SnapshotError):
        sess.load_state(corrupt)
    assert sess.epoch == pre_epoch
    r2 = sess.chat("Recall MoS fact.", commit=False, include_history=True)
    assert "memory_read=on" in r2.content

