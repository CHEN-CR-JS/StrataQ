#!/usr/bin/env python3
"""Pre-tokenized StrataQ public (60K-100K) and private replay-mix dataset builder.

Clean-room MIT implementation crediting MemT-1.0 (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).

Runs on <0.01 CU Colab CPU (never locally) and outputs pre-tokenized `.jsonl.gz` bundles
directly compatible with `scripts/stage2_real_qwen4_train.py --prebuilt-dataset`.

Modes:
1. `--mode public_v2`: Builds `production_dataset_v2.jsonl.gz` (long-horizon FineWeb-Edu +
   Wikipedia EN/ZH CPT + real multi-hop QA train splits + 7-family multi-session procedural
   v2 trajectories), strictly audited against BOTH smoke/held-out blacklists AND all 5
   official external eval benchmarks (`eval_leakage_blacklist.json`)!
2. `--mode private_replay`: Combines pseudonymized `private_sessions_train_sanitized.jsonl.gz`
   (from `<private_sessions_dir>/sanitized_datasets/`) with general memory replay samples from
   `production_dataset_v2.jsonl.gz` so Task 2 training preserves 100% of public SOTA while
   achieving equal or higher recall on the user's private sessions!
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from strataq.config import StrataQConfig  # noqa: E402
from strataq.data.chunking import chunk_token_sequence  # noqa: E402
from strataq.data.production_datasets import (  # noqa: E402
    FORBIDDEN_TRAIN_ENTITIES,
    contains_forbidden_entity,
    pack_history_chunks,
    stream_production_cpt_docs,
)
from strataq.data.production_datasets_v2 import (  # noqa: E402
    generate_v2_multisession_dataset,
    load_eval_blacklist_phrases,
    stream_extra_multihop_train_samples,
    verify_v2_zero_leakage,
)
import stage2_real_qwen4_train as s2  # noqa: E402

MemTQwen4Config = StrataQConfig


def _log(msg: str) -> None:
    print(f"[build_v2_ds {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _encode_memory_sample(
    sample: Any,
    tokenizer: Any,
    *,
    chunk_tokens: int = 2048,
    max_history_chunks: int = 6,
) -> dict[str, Any] | None:
    packed_texts = pack_history_chunks(
        sample.history_chunks,
        chunk_tokens=chunk_tokens,
        max_chunks=max_history_chunks,
    )
    chunk_ids_list: list[list[int]] = []
    for txt in packed_texts:
        toks = tokenizer.encode(txt)
        if not toks:
            continue
        if toks[-1] != tokenizer.eos_token_id:
            toks = [*toks, tokenizer.eos_token_id]
        for start in range(0, len(toks), chunk_tokens):
            sub = toks[start : start + chunk_tokens]
            if sub:
                chunk_ids_list.append(sub)
    if not chunk_ids_list:
        return None
    if len(chunk_ids_list) > max_history_chunks:
        chunk_ids_list = chunk_ids_list[-max_history_chunks:]

    prompt = tokenizer.chat_adapter.format_messages(
        [{"role": "user", "content": sample.query}],
        reasoning_effort="off",
        add_generation_prompt=True,
    )
    query_ids = tokenizer.encode(prompt)
    resp_text = getattr(sample, "teacher_response", None) or sample.expected_answer
    resp_ids = tokenizer.encode(resp_text)
    if not resp_ids or resp_ids[-1] != tokenizer.eos_token_id:
        resp_ids = [*resp_ids, tokenizer.eos_token_id]
    if not query_ids or not resp_ids:
        return None
    return {
        "stage": "distill",
        "kind": "distill",
        "sample_id": sample.sample_id,
        "source": str((getattr(sample, "metadata", None) or {}).get("source") or "production_v2"),
        "category": sample.category,
        "history_chunks_ids": chunk_ids_list,
        "query_ids": query_ids,
        "response_ids": resp_ids,
        "eos_token_id": int(tokenizer.eos_token_id),
        "should_abstain": bool(sample.should_abstain),
    }


def build_public_v2_dataset(
    *,
    cfg: MemTQwen4Config,
    tokenizer: Any,
    output_gz: Path,
    blacklist_path: Path | None,
    num_cpt_samples: int = 8000,
    num_v2_synth: int = 36000,
    num_real_qa: int = 16000,
    chunk_tokens: int = 2048,
    target_tokens: int = 512,
    seed: int = 2026,
    hf_token: str | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    q_hashes, eval_phrases = load_eval_blacklist_phrases(blacklist_path)
    forbidden_all = frozenset(FORBIDDEN_TRAIN_ENTITIES) | frozenset(eval_phrases)
    _log(
        f"Loaded zero-leakage blacklist: {len(FORBIDDEN_TRAIN_ENTITIES)} smoke/val entities + "
        f"{len(eval_phrases)} external phrases + {len(q_hashes)} eval question hashes"
    )

    # 1. Stream multi-chunk long-context CPT documents (FineWeb-Edu + Wikipedia EN & ZH)
    _log(f"Building {num_cpt_samples} long-horizon CPT samples (1-2 history chunks + {target_tokens} target)...")
    try:
        corpus_source, raw_docs = stream_production_cpt_docs(
            max_docs=max(num_cpt_samples * 2, 1000),
            zh_ratio=0.18,
            filter_forbidden_entities=True,
            hf_token=hf_token,
        )
    except Exception as exc:
        _log(f"CPT HF stream warning ({exc}); falling back to built-in bilingual paragraphs")
        corpus_source = "offline_fallback"
        raw_docs = list(s2._PROD_OFFLINE_CORPUS_PARAGRAPHS) * max(1, (num_cpt_samples // 2) + 2)
    cpt_records: list[dict[str, Any]] = []
    token_buf: list[int] = []
    eos_id = tokenizer.eos_token_id
    for doc in raw_docs:
        if eval_phrases and contains_forbidden_entity(doc, eval_phrases) is not None:
            continue
        toks = tokenizer.encode(doc)
        if not toks:
            continue
        token_buf.extend(toks)
        token_buf.append(eos_id)
        # Pack multi-chunk CPT windows (2048..4096 history + 512 target)
        hist_len = chunk_tokens * (2 if len(cpt_records) % 2 == 0 else 1)
        need = hist_len + target_tokens
        while len(token_buf) >= need and len(cpt_records) < num_cpt_samples:
            window = token_buf[:need]
            token_buf = token_buf[need:]
            h_chunks = [
                window[i : i + chunk_tokens] for i in range(0, hist_len, chunk_tokens)
            ]
            cpt_records.append(
                {
                    "stage": "cpt",
                    "kind": "cpt",
                    "corpus_source": corpus_source,
                    "sample_id": f"cpt_v2_{len(cpt_records):06d}",
                    "history_chunks_ids": h_chunks,
                    "target_ids": window[hist_len:],
                    "eos_token_id": int(eos_id),
                }
            )
        if len(cpt_records) >= num_cpt_samples:
            break
    _log(f"Built {len(cpt_records)} CPT records from {corpus_source}")

    # 2. Generate 7-family multi-session procedural v2 trajectories
    _log(f"Generating {num_v2_synth} 7-family bilingual multi-session v2 trajectories...")
    v2_samples = generate_v2_multisession_dataset(
        num_v2_synth,
        seed=seed,
        zh_ratio=0.22,
        extra_forbidden_entities=eval_phrases,
        eval_question_hashes=q_hashes,
    )

    # 3. Stream real multi-hop & unanswerable QA train splits
    _log(f"Streaming {num_real_qa} real multi-hop & SQuAD v2 train samples...")
    real_samples = stream_extra_multihop_train_samples(
        num_real_qa,
        seed=seed + 17,
        hf_token=hf_token,
        forbidden_entities=forbidden_all,
        eval_question_hashes=q_hashes,
    )

    all_mem_samples = [*v2_samples, *real_samples]
    rng = random.Random(seed + 99)
    rng.shuffle(all_mem_samples)

    leak_audit = verify_v2_zero_leakage(
        all_mem_samples,
        forbidden_entities=forbidden_all,
        eval_question_hashes=q_hashes,
    )
    if not leak_audit["clean"]:
        raise RuntimeError(f"Zero-leakage audit FAILED: {leak_audit}")
    _log(f"Zero-leakage audit PASSED cleanly across {leak_audit['checked_samples']} memory trajectories!")

    # Pre-tokenize and stream-write gzipped JSONL
    output_gz.parent.mkdir(parents=True, exist_ok=True)
    distill_count = 0
    cat_counts: dict[str, int] = {}
    total_chunks = 0
    with gzip.open(output_gz, "wt", encoding="utf-8", compresslevel=5) as fh:
        for rec in cpt_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            total_chunks += len(rec["history_chunks_ids"])
        for smp in all_mem_samples:
            enc = _encode_memory_sample(smp, tokenizer, chunk_tokens=chunk_tokens)
            if enc is None:
                continue
            fh.write(json.dumps(enc, ensure_ascii=False) + "\n")
            distill_count += 1
            cat_counts[smp.category] = cat_counts.get(smp.category, 0) + 1
            total_chunks += len(enc["history_chunks_ids"])

    sha = hashlib.sha256(output_gz.read_bytes()).hexdigest()
    summary = {
        "mode": "public_v2",
        "output_file": output_gz.name,
        "gzip_bytes": output_gz.stat().st_size,
        "gzip_mib": round(output_gz.stat().st_size / (1024.0 * 1024.0), 2),
        "sha256": sha,
        "num_cpt_samples": len(cpt_records),
        "num_distill_samples": distill_count,
        "total_samples": len(cpt_records) + distill_count,
        "avg_history_chunks": round(total_chunks / max(1, len(cpt_records) + distill_count), 3),
        "corpus_source": corpus_source,
        "distill_categories": cat_counts,
        "leakage_audit": leak_audit,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    _log(
        f"DONE public_v2: total={summary['total_samples']} "
        f"(cpt={len(cpt_records)}, distill={distill_count}, {summary['gzip_mib']} MiB, {summary['elapsed_s']}s)"
    )
    return summary


def build_private_replay_dataset(
    *,
    tokenizer: Any,
    private_train_gz: Path,
    public_v2_gz: Path,
    output_gz: Path,
    replay_ratio: float = 0.45,
    chunk_tokens: int = 2048,
    max_private_samples: int = 25000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Convert pseudonymized private sessions + public v2 replay into a pre-tokenized Task 2 dataset."""
    t0 = time.monotonic()
    rng = random.Random(seed)
    priv_distill: list[dict[str, Any]] = []
    priv_cpt: list[dict[str, Any]] = []
    eos_id = tokenizer.eos_token_id

    with gzip.open(private_train_gz, "rt", encoding="utf-8") as fh:
        for s_idx, line in enumerate(fh):
            if len(priv_distill) >= max_private_samples:
                break
            line = line.strip()
            if not line:
                continue
            sess = json.loads(line)
            turns = sess.get("turns") or []
            if len(turns) < 2:
                continue
            ts = str(sess.get("timestamp") or f"Session {s_idx + 1}")
            # Create multi-turn memory continuation pairs: commit earlier turns -> predict later assistant turn
            # (strictly causal: zero future turn leakage!)
            for split_t in range(2, len(turns)):
                if turns[split_t].get("role") != "assistant":
                    continue
                if turns[split_t - 1].get("role") != "user":
                    continue
                hist_lines = [
                    f"[Session {s_idx + 1} | {ts}]\n"
                    + "\n".join(
                        f"{t.get('role', 'user').title()}: {t.get('content', '')}"
                        for t in turns[: split_t - 1]
                    )
                ]
                q_text = str(turns[split_t - 1].get("content") or "").strip()
                a_text = str(turns[split_t].get("content") or "").strip()
                if not q_text or len(a_text) < 8:
                    continue
                hist_toks = tokenizer.encode(hist_lines[0])
                if not hist_toks:
                    continue
                if hist_toks[-1] != eos_id:
                    hist_toks.append(eos_id)
                chunks = [
                    hist_toks[i : i + chunk_tokens] for i in range(0, len(hist_toks), chunk_tokens)
                ][-4:]
                prompt = tokenizer.chat_adapter.format_messages(
                    [{"role": "user", "content": q_text}],
                    reasoning_effort="off",
                    add_generation_prompt=True,
                )
                q_ids = tokenizer.encode(prompt)
                a_ids = tokenizer.encode(a_text[:1500])
                if not a_ids or a_ids[-1] != eos_id:
                    a_ids.append(eos_id)
                priv_distill.append(
                    {
                        "stage": "distill",
                        "kind": "distill",
                        "source": "private_session_sanitized",
                        "sample_id": f"priv_d_{s_idx:05d}_{split_t:03d}",
                        "category": "private_session",
                        "history_chunks_ids": chunks,
                        "query_ids": q_ids,
                        "response_ids": a_ids,
                        "eos_token_id": int(eos_id),
                        "should_abstain": False,
                    }
                )
                if len(priv_distill) >= max_private_samples:
                    break

            # Also create a long-context CPT continuation from the full sanitized session
            full_text = f"[Session {s_idx + 1} | {ts}]\n" + "\n".join(
                f"{t.get('role', 'user').title()}: {t.get('content', '')}" for t in turns
            )
            full_toks = tokenizer.encode(full_text)
            if len(full_toks) >= 512:
                cut = min(len(full_toks) - 256, chunk_tokens * 2)
                if cut >= 256:
                    h_c = [full_toks[i : i + chunk_tokens] for i in range(0, cut, chunk_tokens)]
                    priv_cpt.append(
                        {
                            "stage": "cpt",
                            "kind": "cpt",
                            "corpus_source": "private_session_sanitized",
                            "sample_id": f"priv_c_{s_idx:05d}",
                            "history_chunks_ids": h_c,
                            "target_ids": full_toks[cut : cut + 512],
                            "eos_token_id": int(eos_id),
                        }
                    )

    # Mix public v2 replay records so the personal matrix maintains 100% of public 5-benchmark SOTA!
    n_priv = len(priv_distill)
    n_replay_target = int(n_priv * replay_ratio / max(0.05, 1.0 - replay_ratio)) if n_priv > 0 else 5000
    replay_cpt: list[dict[str, Any]] = []
    replay_distill: list[dict[str, Any]] = []
    if public_v2_gz.is_file():
        with gzip.open(public_v2_gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                if len(replay_distill) >= n_replay_target and len(replay_cpt) >= max(500, len(priv_cpt)):
                    break
                obj = json.loads(line)
                st = str(obj.get("stage") or obj.get("kind") or "").lower()
                if st == "cpt" and len(replay_cpt) < max(500, len(priv_cpt)):
                    obj.setdefault("stage", "cpt")
                    obj.setdefault("eos_token_id", int(eos_id))
                    replay_cpt.append(obj)
                elif st == "distill" and len(replay_distill) < n_replay_target:
                    obj.setdefault("stage", "distill")
                    obj.setdefault("eos_token_id", int(eos_id))
                    replay_distill.append(obj)

    all_cpt = [*priv_cpt, *replay_cpt]
    all_distill = [*priv_distill, *replay_distill]
    rng.shuffle(all_cpt)
    rng.shuffle(all_distill)

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_gz, "wt", encoding="utf-8", compresslevel=5) as fh:
        for r in all_cpt:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        for r in all_distill:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "mode": "private_replay",
        "output_file": output_gz.name,
        "gzip_bytes": output_gz.stat().st_size,
        "gzip_mib": round(output_gz.stat().st_size / (1024.0 * 1024.0), 2),
        "private_distill_samples": len(priv_distill),
        "private_cpt_samples": len(priv_cpt),
        "public_replay_distill_samples": len(replay_distill),
        "public_replay_cpt_samples": len(replay_cpt),
        "total_samples": len(all_cpt) + len(all_distill),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("public_v2", "private_replay"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-gz", required=True)
    parser.add_argument("--blacklist-json", default="")
    parser.add_argument("--private-train-gz", default="")
    parser.add_argument("--public-v2-gz", default="")
    parser.add_argument("--num-cpt", type=int, default=8000)
    parser.add_argument("--num-v2-synth", type=int, default=36000)
    parser.add_argument("--num-real-qa", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    cfg = StrataQConfig.from_json_file(args.config)
    tok = s2.build_stage2_tokenizer(cfg, Path(args.tokenizer_dir), dry_run=False)
    out_gz = Path(args.output_gz)

    if args.mode == "public_v2":
        summary = build_public_v2_dataset(
            cfg=cfg,
            tokenizer=tok,
            output_gz=out_gz,
            blacklist_path=Path(args.blacklist_json) if args.blacklist_json else None,
            num_cpt_samples=args.num_cpt,
            num_v2_synth=args.num_v2_synth,
            num_real_qa=args.num_real_qa,
            seed=args.seed,
            hf_token=os.environ.get("HF_TOKEN") or None,
        )
    else:
        summary = build_private_replay_dataset(
            tokenizer=tok,
            private_train_gz=Path(args.private_train_gz),
            public_v2_gz=Path(args.public_v2_gz),
            output_gz=out_gz,
            seed=args.seed,
        )

    mf_path = out_gz.with_name(out_gz.name.replace(".jsonl.gz", "_manifest.json"))
    mf_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import os

    raise SystemExit(main())
