"""Trajectory chunking and EOS-isolated sequence packing for Qwen4 MemT-1.0.

Implements 2048-token MemT chunking and strict EOS (`248046`) + `seq_idx`
trajectory packing so Qwen4's Layer-2 PLE N-gram hashes and GDN linear-attention
recurrent states never leak across trajectory boundaries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

DEFAULT_CHUNK_TOKENS: Final[int] = 2048
DEFAULT_EOS_TOKEN_ID: Final[int] = 248046


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer (not bool), got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _validate_token_list(tokens: Sequence[int], name: str = "token_ids") -> list[int]:
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise ValueError(f"{name} must be a sequence of integers, got {type(tokens).__name__}")
    out: list[int] = []
    for idx, tok in enumerate(tokens):
        out.append(_require_strict_int(tok, f"{name}[{idx}]", min_value=0))
    return out


@dataclass(frozen=True)
class PackedTrajectory:
    """Packed sequence containing one or more EOS-isolated trajectories."""

    token_ids: list[int]
    seq_idx: list[int]
    attention_mask: list[int]
    trajectory_boundaries: tuple[tuple[int, int], ...]
    eos_positions: tuple[int, ...]
    num_trajectories: int
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID

    @property
    def input_ids(self) -> list[int]:
        """Alias for `token_ids` matching Hugging Face trainer convention."""
        return self.token_ids

    def __len__(self) -> int:
        return len(self.token_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "seq_idx": list(self.seq_idx),
            "attention_mask": list(self.attention_mask),
            "trajectory_boundaries": [list(b) for b in self.trajectory_boundaries],
            "eos_positions": list(self.eos_positions),
            "num_trajectories": self.num_trajectories,
            "eos_token_id": self.eos_token_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PackedTrajectory:
        tids = _validate_token_list(data["token_ids"], "token_ids")
        sids = _validate_token_list(data["seq_idx"], "seq_idx")
        mask = _validate_token_list(data.get("attention_mask", [1] * len(tids)), "attention_mask")
        if not (len(tids) == len(sids) == len(mask)):
            raise ValueError("token_ids, seq_idx, and attention_mask must have identical lengths")
        bounds = tuple((int(b[0]), int(b[1])) for b in data.get("trajectory_boundaries", ()))
        eos_pos = tuple(int(p) for p in data.get("eos_positions", ()))
        num_traj = _require_strict_int(
            data.get("num_trajectories", len(bounds)), "num_trajectories", min_value=0
        )
        eos_id = _require_strict_int(
            data.get("eos_token_id", DEFAULT_EOS_TOKEN_ID), "eos_token_id", min_value=0
        )
        return cls(
            token_ids=tids,
            seq_idx=sids,
            attention_mask=mask,
            trajectory_boundaries=bounds,
            eos_positions=eos_pos,
            num_trajectories=num_traj,
            eos_token_id=eos_id,
        )


def chunk_token_sequence(
    token_ids: Sequence[int],
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> list[list[int]]:
    """Split a token ID sequence into contiguous non-overlapping chunks of `chunk_tokens`.

    Preserves exact token ordering and every embedded `eos_token_id`.
    """
    chunk_size = _require_strict_int(chunk_tokens, "chunk_tokens", min_value=1)
    _require_strict_int(eos_token_id, "eos_token_id", min_value=0)
    tokens = _validate_token_list(token_ids, "token_ids")
    if not tokens:
        return []
    return [tokens[i : i + chunk_size] for i in range(0, len(tokens), chunk_size)]


def _finalize_pack(
    token_ids: list[int],
    seq_idx: list[int],
    boundaries: list[tuple[int, int]],
    eos_token_id: int,
) -> PackedTrajectory:
    eos_positions = tuple(i for i, tok in enumerate(token_ids) if tok == eos_token_id)
    return PackedTrajectory(
        token_ids=list(token_ids),
        seq_idx=list(seq_idx),
        attention_mask=[1] * len(token_ids),
        trajectory_boundaries=tuple(boundaries),
        eos_positions=eos_positions,
        num_trajectories=len(boundaries),
        eos_token_id=eos_token_id,
    )


def pack_trajectories(
    trajectories: Sequence[Sequence[int]],
    max_pack_tokens: int = 65536,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> list[PackedTrajectory]:
    """Pack disjoint token trajectories into bounded packs with strict EOS & `seq_idx` isolation.

    Guarantees:
    - Every pack has `0 < len(pack.token_ids) <= max_pack_tokens`.
    - Distinct trajectories inside the same pack NEVER share a `seq_idx` and are ALWAYS
      separated by at least one `eos_token_id` (required by Qwen4 Layer-2 PLE N-gram isolation
      and GDN recurrent state resets).
    - Oversized trajectories (`len(traj) > max_pack_tokens`) are split losslessly across
      consecutive packs without silent truncation or token reordering.
    """
    max_len = _require_strict_int(max_pack_tokens, "max_pack_tokens", min_value=1)
    eos_id = _require_strict_int(eos_token_id, "eos_token_id", min_value=0)

    if isinstance(trajectories, (str, bytes, bytearray)) or not isinstance(trajectories, Sequence):
        raise ValueError(
            f"trajectories must be a sequence of token sequences, got {type(trajectories).__name__}"
        )

    cleaned: list[list[int]] = []
    for idx, traj in enumerate(trajectories):
        toks = _validate_token_list(traj, f"trajectories[{idx}]")
        if toks:
            cleaned.append(toks)

    if not cleaned:
        return []

    packs: list[PackedTrajectory] = []
    cur_tokens: list[int] = []
    cur_seq: list[int] = []
    cur_bounds: list[tuple[int, int]] = []
    next_sid = 0

    def _flush() -> None:
        nonlocal cur_tokens, cur_seq, cur_bounds, next_sid
        if cur_tokens:
            packs.append(_finalize_pack(cur_tokens, cur_seq, cur_bounds, eos_id))
            cur_tokens = []
            cur_seq = []
            cur_bounds = []
            next_sid = 0

    for traj in cleaned:
        # Handle oversized trajectories losslessly across dedicated consecutive packs.
        if len(traj) > max_len:
            _flush()
            for start in range(0, len(traj), max_len):
                segment = traj[start : start + max_len]
                packs.append(
                    _finalize_pack(
                        segment,
                        [0] * len(segment),
                        [(0, len(segment))],
                        eos_id,
                    )
                )
            continue

        if not cur_tokens:
            cur_tokens.extend(traj)
            cur_seq.extend([next_sid] * len(traj))
            cur_bounds.append((0, len(traj)))
            next_sid += 1
            continue

        # Need an explicit EOS separator between previous trajectory and this one unless
        # previous trajectory already ended with eos_id.
        needs_sep = cur_tokens[-1] != eos_id
        needed = len(traj) + (1 if needs_sep else 0)
        if len(cur_tokens) + needed > max_len:
            _flush()
            cur_tokens.extend(traj)
            cur_seq.extend([next_sid] * len(traj))
            cur_bounds.append((0, len(traj)))
            next_sid += 1
            continue

        if needs_sep:
            prev_sid = cur_seq[-1]
            cur_tokens.append(eos_id)
            cur_seq.append(prev_sid)
            # Extend previous boundary to include its terminating EOS separator.
            prev_start, _ = cur_bounds[-1]
            cur_bounds[-1] = (prev_start, len(cur_tokens))

        start_pos = len(cur_tokens)
        cur_tokens.extend(traj)
        cur_seq.extend([next_sid] * len(traj))
        cur_bounds.append((start_pos, len(cur_tokens)))
        next_sid += 1

    _flush()
    return packs


def format_unified_trajectory(
    history_chunks: Sequence[str],
    query: str,
    teacher_response: str,
    *,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> dict[str, Any]:
    """Validate and package a unified `(history_chunks, query, teacher_response)` sample."""
    _require_strict_int(chunk_tokens, "chunk_tokens", min_value=1)
    _require_strict_int(eos_token_id, "eos_token_id", min_value=0)
    if isinstance(history_chunks, (str, bytes)) or not isinstance(history_chunks, Sequence):
        raise ValueError("history_chunks must be a sequence of strings")
    chunks = [str(c) for c in history_chunks if str(c).strip()]
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if not isinstance(teacher_response, str) or not teacher_response.strip():
        raise ValueError("teacher_response must be a non-empty string")
    return {
        "history_chunks": chunks,
        "query": query,
        "teacher_response": teacher_response,
        "chunk_tokens": chunk_tokens,
        "eos_token_id": eos_token_id,
    }
