"""Unified external memory benchmark loaders & zero-leakage blacklist extractor.

Clean-room MIT implementation, strictly pure Python 3.11+ stdlib at import time.
Normalizes all 5 official benchmarks evaluated by Hindsight, MemOS (OmniMemEval),
OpenViking, and Honcho into a single canonical ``ExternalMemoryCase`` schema:
1. LoCoMo (``snap-research/locomo`` — multi-session single/multi-hop/temporal/open/adversarial)
2. LongMemEval-S (``xiaowu0162/longmemeval-cleaned`` — 500 questions across ~115K-token histories)
3. PersonaMem v2 (``bowen-upenn/PersonaMem-v2`` — dynamic persona & implicit preferences)
4. HaluMem (``IAAR-Shanghai/HaluMem`` — memory extraction, update, hallucination QA)
5. BEAM (``Mohammadta/BEAM`` & ``Mohammadta/BEAM-10M`` — 100K..10M ultra-long memory)

STRICT ZERO-LEAKAGE POLICY: All datasets loaded here are EVAL-ONLY and NEVER enter training.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BENCHMARK_COMPETITOR_BASELINES",
    "BENCHMARK_FILENAME_REGISTRY",
    "EXTERNAL_BENCHMARK_NAMES",
    "ExternalMemoryCase",
    "NOVEL_BENCHMARK_NAMES",
    "SessionBlock",
    "extract_eval_leakage_blacklist",
    "load_beam_parquet_cases",
    "load_external_cases_jsonl",
    "normalize_beam_records",
    "normalize_halumem_records",
    "normalize_locomo_records",
    "normalize_longmemeval_records",
    "normalize_personamem_records",
    "resolve_benchmark_path",
    "save_external_cases_jsonl",
    "stage_all_external_benchmarks",
]

EXTERNAL_BENCHMARK_NAMES: Final[tuple[str, ...]] = (
    "locomo",
    "longmemeval_s",
    "personamem_v2",
    "halumem",
    "beam",
)

NOVEL_BENCHMARK_NAMES: Final[tuple[str, ...]] = (
    "novelbench_user_5books",
    "novelbench_20m_zh_en",
    "novelbench_user_5books_v2",
    "novelbench_20m_zh_en_v2",
)

# Canonical benchmark -> candidate filename order in local/Drive `benchmarks/` directories
BENCHMARK_FILENAME_REGISTRY: Final[dict[str, tuple[str, ...]]] = {
    "locomo": ("locomo_eval.jsonl", "locomo_eval.jsonl.gz"),
    "longmemeval_s": ("longmemeval_s_eval.jsonl", "longmemeval_s_eval.jsonl.gz"),
    "personamem_v2": ("personamem_v2_eval.jsonl", "personamem_v2_eval.jsonl.gz"),
    "halumem": ("halumem_eval.jsonl", "halumem_eval.jsonl.gz"),
    "beam": ("beam_eval.jsonl", "beam_eval.jsonl.gz"),
    "beam_1m": ("beam_1m_eval.jsonl.gz", "beam_1m_eval.jsonl"),
    "beam_10m": ("beam_10m_eval.jsonl.gz", "beam_10m_eval.jsonl"),
    "private_personal": ("private_personal_eval.jsonl", "private_personal_eval.jsonl.gz"),
    "novelbench_user_5books": (
        "novelbench_user_5books_eval.jsonl.gz",
        "novelbench_user_5books_eval.jsonl",
    ),
    "novelbench_20m_zh_en": (
        "novelbench_20m_zh_en_eval.jsonl.gz",
        "novelbench_20m_zh_en_eval.jsonl",
    ),
    "novelbench_user_5books_v2": (
        "novelbench_user_5books_v2_eval.jsonl.gz",
        "novelbench_user_5books_v2_eval.jsonl",
    ),
    "novelbench_20m_zh_en_v2": (
        "novelbench_20m_zh_en_v2_eval.jsonl.gz",
        "novelbench_20m_zh_en_v2_eval.jsonl",
    ),
    "strataq_novelbench_20m": (
        "strataq_novelbench_20m_eval.jsonl.gz",
        "strataq_novelbench_20m_eval.jsonl",
        "novelbench_20m_zh_en_eval.jsonl.gz",
        "novelbench_20m_zh_en_eval.jsonl",
    ),
}

# Published competitor baselines (for transparent comparison tables in reports)
BENCHMARK_COMPETITOR_BASELINES: Final[dict[str, dict[str, float]]] = {
    "locomo": {
        "OpenViking": 82.86,
        "MemOS": 88.83,
        "Honcho": 89.90,
        "Hindsight": 92.00,
        "MemT-1.0-Nano (36B paper)": 57.53,
        "MemT-1.0-Flash (288B paper)": 65.13,
    },
    "longmemeval_s": {
        "Hindsight (20B OSS)": 83.60,
        "Hindsight (120B OSS)": 89.00,
        "MemOS": 89.20,
        "Honcho": 90.40,
        "Honcho (Gemini-3)": 92.60,
        "Hindsight (Gemini-3)": 94.60,
        "MemT-1.0-Nano (36B paper)": 32.60,
        "MemT-1.0-Flash (288B paper)": 37.20,
    },
    "personamem_v2": {
        "MemOS": 40.58,
    },
    "halumem": {
        "MemOS": 80.91,
    },
    "beam": {
        "MemOS (BEAM)": 56.75,
        "Hindsight (BEAM 100K)": 75.00,
        "Hindsight (BEAM 500K)": 71.10,
    },
    "beam_1m": {
        "Hindsight (BEAM 1M)": 73.90,
    },
    "beam_10m": {
        "MemOS (BEAM-10M)": 56.75,
        "Hindsight (BEAM-10M)": 64.10,
    },
}

LOCOMO_RAW_URL: Final[str] = (
    "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
)
_LOCOMO_CATEGORY_MAP: Final[dict[int, str]] = {
    1: "single_hop",
    2: "temporal",
    3: "open_domain",
    4: "multi_hop",
    5: "adversarial",
}


@dataclass(frozen=True)
class SessionBlock:
    """Single timestamped conversational session belonging to a benchmark haystack."""

    session_id: str
    timestamp: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "timestamp": self.timestamp,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SessionBlock:
        return cls(
            session_id=str(d.get("session_id", "")),
            timestamp=str(d.get("timestamp", "")),
            text=str(d.get("text", "")),
        )


@dataclass(frozen=True)
class ExternalMemoryCase:
    """Canonical representation of one eval item across all 5 external memory benchmarks."""

    benchmark: str
    case_id: str
    conversation_id: str
    category: str
    sessions: tuple[SessionBlock, ...]
    query: str
    expected_answer: str
    should_abstain: bool = False
    question_date: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "case_id": self.case_id,
            "conversation_id": self.conversation_id,
            "category": self.category,
            "sessions": [s.to_dict() for s in self.sessions],
            "query": self.query,
            "expected_answer": self.expected_answer,
            "should_abstain": self.should_abstain,
            "question_date": self.question_date,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ExternalMemoryCase:
        return cls(
            benchmark=str(d["benchmark"]),
            case_id=str(d["case_id"]),
            conversation_id=str(d.get("conversation_id", d["case_id"])),
            category=str(d.get("category", "general")),
            sessions=tuple(SessionBlock.from_dict(s) for s in d.get("sessions", ())),
            query=str(d["query"]),
            expected_answer=str(d.get("expected_answer", "")),
            should_abstain=bool(d.get("should_abstain", False)),
            question_date=str(d.get("question_date", "")),
            metadata=dict(d.get("metadata") or {}),
        )


def _turn_time_anchor(turn: Mapping[str, Any]) -> str:
    for k in ("time_anchor", "timestamp", "date", "datetime", "created_at"):
        val = turn.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _format_turn_list(turns: Sequence[Mapping[str, Any]], *, base_timestamp: str = "") -> str:
    lines: list[str] = []
    last_ta = base_timestamp.strip()
    for t in turns:
        role = str(t.get("speaker") or t.get("role") or "User").strip()
        text = str(t.get("text") or t.get("content") or "").strip()
        if not text:
            continue
        ta = _turn_time_anchor(t)
        if ta and ta != last_ta:
            text = f"[Date: {ta}] {text}"
            last_ta = ta
        blip = str(t.get("blip_caption") or "").strip()
        if blip:
            text = f"{text} [Shared image: {blip}]"
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def normalize_locomo_records(raw_data: Sequence[Mapping[str, Any]]) -> list[ExternalMemoryCase]:
    """Normalize canonical ``locomo10.json`` conversations into ``ExternalMemoryCase`` rows."""
    cases: list[ExternalMemoryCase] = []
    for conv_idx, item in enumerate(raw_data):
        conv_id = str(item.get("sample_id") or f"locomo_conv_{conv_idx}")
        conv = item.get("conversation") or {}
        if not isinstance(conv, Mapping):
            continue

        # Collect ordered session_1, session_2, ...
        sess_nums: list[int] = []
        for k in conv:
            m = re.fullmatch(r"session_(\d+)", str(k))
            if m:
                sess_nums.append(int(m.group(1)))
        sess_nums.sort()

        sessions: list[SessionBlock] = []
        for s_num in sess_nums:
            turns = conv.get(f"session_{s_num}")
            if not isinstance(turns, Sequence) or isinstance(turns, (str, bytes)):
                continue
            dt = str(conv.get(f"session_{s_num}_date_time") or f"Session {s_num}").strip()
            body = _format_turn_list(turns)
            if body:
                sessions.append(
                    SessionBlock(
                        session_id=f"{conv_id}_s{s_num}",
                        timestamp=dt,
                        text=f"[Session {s_num} | Date: {dt}]\n{body}",
                    )
                )

        qa_list = item.get("qa") or []
        for q_idx, qa in enumerate(qa_list):
            if not isinstance(qa, Mapping):
                continue
            question = str(qa.get("question") or "").strip()
            if not question:
                continue
            raw_cat = qa.get("category")
            if isinstance(raw_cat, int):
                cat = _LOCOMO_CATEGORY_MAP.get(raw_cat, f"cat_{raw_cat}")
            else:
                cat = str(raw_cat or "general").strip().lower()
            is_adv = cat == "adversarial" or raw_cat == 5
            ans = str(qa.get("answer") if qa.get("answer") is not None else qa.get("adversarial_answer", "")).strip()
            if is_adv and not ans:
                ans = "Not mentioned in the conversation."
            cases.append(
                ExternalMemoryCase(
                    benchmark="locomo",
                    case_id=f"{conv_id}_q{q_idx:04d}",
                    conversation_id=conv_id,
                    category=cat,
                    sessions=tuple(sessions),
                    query=question,
                    expected_answer=ans,
                    should_abstain=is_adv,
                    metadata={
                        "evidence": qa.get("evidence", []),
                        "raw_category": raw_cat,
                        "non_adversarial": not is_adv,
                    },
                )
            )
    return cases


def normalize_longmemeval_records(raw_data: Sequence[Mapping[str, Any]]) -> list[ExternalMemoryCase]:
    """Normalize ``longmemeval_s_cleaned.json`` rows into ``ExternalMemoryCase`` rows."""
    cases: list[ExternalMemoryCase] = []
    for idx, item in enumerate(raw_data):
        qid = str(item.get("question_id") or f"lme_s_{idx:04d}")
        qtype = str(item.get("question_type") or "general").strip()
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        q_date = str(item.get("question_date") or "").strip()
        if not question:
            continue

        haystack_sessions = item.get("haystack_sessions") or []
        haystack_dates = item.get("haystack_dates") or []
        haystack_ids = item.get("haystack_session_ids") or []
        sessions: list[SessionBlock] = []
        for s_idx, sess_turns in enumerate(haystack_sessions):
            if not isinstance(sess_turns, Sequence) or isinstance(sess_turns, (str, bytes)):
                continue
            dt = str(haystack_dates[s_idx]) if s_idx < len(haystack_dates) else f"Session {s_idx + 1}"
            sid = str(haystack_ids[s_idx]) if s_idx < len(haystack_ids) else f"{qid}_s{s_idx}"
            body = _format_turn_list(sess_turns)
            if body:
                sessions.append(
                    SessionBlock(
                        session_id=sid,
                        timestamp=dt,
                        text=f"[Session {s_idx + 1} | Date: {dt}]\n{body}",
                    )
                )

        is_abstain = ("_abs" in qid.lower()) or ("abstain" in qtype.lower()) or ("abstention" in qtype.lower())
        query_with_date = f"[Current Date: {q_date}] {question}" if q_date else question
        cases.append(
            ExternalMemoryCase(
                benchmark="longmemeval_s",
                case_id=qid,
                conversation_id=qid,
                category="abstention" if is_abstain else qtype,
                sessions=tuple(sessions),
                query=query_with_date,
                expected_answer=answer,
                should_abstain=is_abstain,
                question_date=q_date,
                metadata={
                    "raw_question_type": qtype,
                    "answer_session_ids": list(item.get("answer_session_ids") or []),
                },
            )
        )
    return cases


def _extract_sessions_generic(item: Mapping[str, Any], prefix: str) -> tuple[SessionBlock, ...]:
    """Schema-tolerant session extractor for PersonaMem v2, HaluMem, and BEAM HF rows."""
    sessions: list[SessionBlock] = []
    for key in ("sessions", "chat", "chat_history", "dialogue_history", "history", "conversation", "context", "haystack_sessions"):
        val = item.get(key)
        if not val:
            continue
        if isinstance(val, str):
            text = val.strip()
            if text.startswith(("[", "{", '"', "'")):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, str) and parsed.strip().startswith(("[", "{")):
                        try:
                            parsed = json.loads(parsed)
                        except Exception:
                            parsed = ast.literal_eval(parsed)
                    if isinstance(parsed, (list, dict)):
                        val = parsed
                except Exception:
                    try:
                        parsed = ast.literal_eval(text)
                        if isinstance(parsed, (list, dict)):
                            val = parsed
                    except Exception:
                        pass
        if isinstance(val, str):
            text = val.strip()
            if text:
                sessions.append(SessionBlock(session_id=f"{prefix}_s0", timestamp="", text=text))
                break
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            # List of sessions (each a list of turns or dict) OR flat list of turn dicts.
            if val and isinstance(val[0], Mapping) and ("content" in val[0] or "text" in val[0] or "role" in val[0]):
                body = _format_turn_list(val)
                if body:
                    sessions.append(SessionBlock(session_id=f"{prefix}_s0", timestamp="", text=body))
                    break
            active_ta = ""
            for s_idx, sub in enumerate(val):
                if isinstance(sub, str) and sub.strip():
                    sessions.append(SessionBlock(session_id=f"{prefix}_s{s_idx}", timestamp=f"Session {s_idx+1}", text=sub.strip()))
                elif isinstance(sub, Mapping):
                    # BEAM-10M nested plan schema: {"plan-1": [{"batch_number": 1, "turns": [[{role, content, time_anchor}, ...]]}], "plan-2": None, ...}
                    plan_keys = [
                        pk for pk, pv in sub.items()
                        if str(pk).startswith("plan-") and isinstance(pv, Sequence) and not isinstance(pv, (str, bytes)) and len(pv) > 0
                    ]
                    if plan_keys:
                        def _plan_sort_key(pk: str) -> tuple[int, str]:
                            m = re.search(r"(\d+)", str(pk))
                            return (int(m.group(1)) if m else 999999, str(pk))

                        for pk in sorted(plan_keys, key=_plan_sort_key):
                            batches = sub[pk]
                            for b_idx, batch in enumerate(batches):
                                if not isinstance(batch, Mapping):
                                    continue
                                raw_turns = batch.get("turns") or batch.get("messages") or []
                                b_num = batch.get("batch_number", b_idx + 1)
                                batch_ta = str(batch.get("time_anchor") or "").strip()
                                if batch_ta:
                                    active_ta = batch_ta

                                # BEAM / BEAM-10M attaches each batch's time_anchor to sub-session 0 turn 0,
                                # while subsequent sub-sessions in that batch inherit active_ta until the next anchor!
                                has_sub_sessions = any(
                                    isinstance(it, Sequence) and not isinstance(it, (str, bytes, Mapping))
                                    for it in raw_turns
                                )
                                if has_sub_sessions:
                                    for sub_i, item_t in enumerate(raw_turns):
                                        sub_turns = (
                                            [st for st in item_t if isinstance(st, Mapping)]
                                            if (isinstance(item_t, Sequence) and not isinstance(item_t, (str, bytes, Mapping)))
                                            else ([item_t] if isinstance(item_t, Mapping) else [])
                                        )
                                        if not sub_turns:
                                            continue
                                        sub_anchor = next((_turn_time_anchor(st) for st in sub_turns if _turn_time_anchor(st)), "")
                                        if sub_anchor:
                                            active_ta = sub_anchor
                                        dt = str(sub_anchor or batch_ta or active_ta or f"{pk} Batch {b_num}.{sub_i + 1}").strip()
                                        body = _format_turn_list(sub_turns, base_timestamp=dt)
                                        if not body:
                                            continue
                                        sess_num = len(sessions) + 1
                                        sessions.append(
                                            SessionBlock(
                                                session_id=f"{prefix}_{pk}_b{b_num}_s{sub_i + 1}",
                                                timestamp=dt,
                                                text=f"[Session {sess_num} | Date: {dt}]\n{body}",
                                            )
                                        )
                                else:
                                    flat_turns = [it for it in raw_turns if isinstance(it, Mapping)]
                                    turn_anchor = next((_turn_time_anchor(st) for st in flat_turns if _turn_time_anchor(st)), "")
                                    if turn_anchor:
                                        active_ta = turn_anchor
                                    dt = str(batch_ta or turn_anchor or active_ta or f"{pk} Batch {b_num}").strip()
                                    body = _format_turn_list(flat_turns, base_timestamp=dt)
                                    if not body:
                                        continue
                                    sess_num = len(sessions) + 1
                                    sessions.append(
                                        SessionBlock(
                                            session_id=f"{prefix}_{pk}_b{b_num}",
                                            timestamp=dt,
                                            text=f"[Session {sess_num} | Date: {dt}]\n{body}",
                                        )
                                    )
                        continue
                    dt = str(
                        sub.get("timestamp")
                        or sub.get("start_time")
                        or sub.get("date")
                        or sub.get("time")
                        or sub.get("time_anchor")
                        or sub.get("created_at")
                        or f"Session {s_idx+1}"
                    )
                    if isinstance(sub.get("messages"), Sequence):
                        body = _format_turn_list(sub["messages"], base_timestamp=dt)
                    elif isinstance(sub.get("turns"), Sequence):
                        raw_t = sub["turns"]
                        if raw_t and isinstance(raw_t[0], Sequence) and not isinstance(raw_t[0], (str, bytes, Mapping)):
                            for g_idx, grp in enumerate(raw_t):
                                if not isinstance(grp, Sequence) or isinstance(grp, (str, bytes)):
                                    continue
                                grp_t = [t_m for t_m in grp if isinstance(t_m, Mapping)]
                                if not grp_t:
                                    continue
                                grp_ta = next((_turn_time_anchor(st) for st in grp_t if _turn_time_anchor(st)), "")
                                g_dt = str(grp_ta or dt).strip()
                                g_body = _format_turn_list(grp_t, base_timestamp=g_dt)
                                if g_body:
                                    sess_num = len(sessions) + 1
                                    sessions.append(
                                        SessionBlock(
                                            session_id=f"{prefix}_s{s_idx}_g{g_idx + 1}",
                                            timestamp=g_dt,
                                            text=f"[Session {sess_num} | Date: {g_dt}]\n{g_body}",
                                        )
                                    )
                            continue
                        else:
                            body = _format_turn_list(raw_t, base_timestamp=dt)
                    elif isinstance(sub.get("dialogue"), Sequence):
                        body = _format_turn_list(sub["dialogue"], base_timestamp=dt)
                    else:
                        body = str(sub.get("text") or sub.get("content") or "").strip()
                    if body:
                        sessions.append(
                            SessionBlock(
                                session_id=str(sub.get("session_id") or f"{prefix}_s{s_idx}"),
                                timestamp=dt,
                                text=f"[Session {s_idx + 1} | {dt}]\n{body}",
                            )
                        )
                elif isinstance(sub, Sequence) and not isinstance(sub, (str, bytes)):
                    sub_m = [t_m for t_m in sub if isinstance(t_m, Mapping)]
                    sub_ta = next((_turn_time_anchor(st) for st in sub_m if _turn_time_anchor(st)), "")
                    s_dt = sub_ta or f"Session {s_idx + 1}"
                    body = _format_turn_list(sub, base_timestamp=s_dt)
                    if body:
                        hdr = f"[Session {len(sessions) + 1} | Date: {sub_ta}]" if sub_ta else f"[Session {s_idx + 1}]"
                        sessions.append(
                            SessionBlock(
                                session_id=f"{prefix}_s{s_idx}",
                                timestamp=s_dt,
                                text=f"{hdr}\n{body}",
                            )
                        )
            if sessions:
                break
    return tuple(sessions)


def normalize_personamem_records(
    raw_data: Sequence[Mapping[str, Any]],
    *,
    history_resolver: Any | None = None,
) -> list[ExternalMemoryCase]:
    """Normalize PersonaMem v2 / PersonaMem HF records (supporting chat_history_32k_link)."""
    cases: list[ExternalMemoryCase] = []
    for idx, item in enumerate(raw_data):
        cid = str(item.get("question_id") or item.get("id") or f"pm2_{idx:04d}")
        conv_id = str(item.get("persona_id") or item.get("user_id") or item.get("conversation_id") or cid)
        cat = str(
            item.get("pref_type")
            or item.get("question_type")
            or item.get("category")
            or item.get("topic_query")
            or item.get("topic")
            or "persona_preference"
        )
        query = str(
            item.get("user_query")
            or item.get("user_question_or_message")
            or item.get("question")
            or item.get("query")
            or ""
        ).strip()
        ans = str(
            item.get("correct_answer")
            or item.get("answer")
            or item.get("gold_answer")
            or item.get("expected_answer")
            or ""
        ).strip()
        if not query:
            continue

        sessions = _extract_sessions_generic(item, conv_id)
        link = str(item.get("chat_history_32k_link") or item.get("chat_history_128k_link") or "").strip()
        if not sessions and link and callable(history_resolver):
            resolved = history_resolver(link)
            if resolved:
                sessions = _extract_sessions_generic({"sessions": resolved}, conv_id)
        if not sessions:
            snippet = item.get("related_conversation_snippet")
            if snippet:
                sessions = _extract_sessions_generic({"sessions": snippet}, conv_id)
        if not sessions:
            continue
        cases.append(
            ExternalMemoryCase(
                benchmark="personamem_v2",
                case_id=cid,
                conversation_id=f"{conv_id}_{link}" if link else conv_id,
                category=cat,
                sessions=sessions,
                query=query,
                expected_answer=ans,
                should_abstain=False,
                metadata={
                    "incorrect_answers": item.get("incorrect_answers"),
                    "all_options": item.get("all_options"),
                    "updated": item.get("updated"),
                    "chat_history_link": link,
                },
            )
        )
    return cases


def normalize_halumem_records(raw_data: Sequence[Mapping[str, Any]]) -> list[ExternalMemoryCase]:
    """Normalize HaluMem HF records (supports both top-level and session-nested questions)."""
    cases: list[ExternalMemoryCase] = []
    for idx, item in enumerate(raw_data):
        conv_id = str(item.get("uuid") or item.get("user_id") or item.get("id") or f"halumem_{idx:04d}")
        raw_sessions = item.get("sessions")
        sessions = _extract_sessions_generic(item, conv_id)
        if not sessions:
            continue

        # Pattern A: Session-nested questions (canonical IAAR-Shanghai/HaluMem-Medium.jsonl!)
        # Each session i has `dialogue` and optional `questions` evaluated against sessions[0..i].
        if isinstance(raw_sessions, Sequence) and not isinstance(raw_sessions, (str, bytes)):
            found_nested = False
            cumulative_sessions: list[SessionBlock] = []
            for s_idx, sess_obj in enumerate(raw_sessions):
                if s_idx < len(sessions):
                    cumulative_sessions.append(sessions[s_idx])
                if not isinstance(sess_obj, Mapping):
                    continue
                s_qs = sess_obj.get("questions") or sess_obj.get("qa_pairs") or sess_obj.get("qa")
                if not isinstance(s_qs, Sequence) or isinstance(s_qs, (str, bytes)):
                    continue
                for q_idx, qa in enumerate(s_qs):
                    if not isinstance(qa, Mapping):
                        continue
                    q = str(qa.get("question") or qa.get("query") or "").strip()
                    a = str(qa.get("answer") or qa.get("gold_answer") or "").strip()
                    if not q:
                        continue
                    found_nested = True
                    qtype = str(qa.get("question_type") or qa.get("type") or qa.get("category") or "halumem_qa")
                    is_abs = bool(
                        qa.get("is_unanswerable")
                        or qa.get("should_abstain")
                        or "abstain" in qtype.lower()
                        or "boundary" in qtype.lower()
                        or "false" in qtype.lower()
                        or "unanswer" in qtype.lower()
                        or a.lower().startswith("unknown")
                    )
                    cases.append(
                        ExternalMemoryCase(
                            benchmark="halumem",
                            case_id=f"{conv_id}_s{s_idx:02d}_q{q_idx:03d}",
                            conversation_id=f"{conv_id}_upto_s{s_idx:02d}",
                            category=qtype,
                            sessions=tuple(cumulative_sessions),
                            query=q,
                            expected_answer=a,
                            should_abstain=is_abs,
                            metadata={"raw_type": qtype, "session_index": s_idx},
                        )
                    )
            if found_nested:
                continue

        # Pattern B: Top-level questions / qa_pairs
        qa_entries = item.get("questions") or item.get("qa_pairs") or item.get("qa")
        if isinstance(qa_entries, Sequence) and not isinstance(qa_entries, (str, bytes)):
            for q_idx, qa in enumerate(qa_entries):
                if not isinstance(qa, Mapping):
                    continue
                q = str(qa.get("question") or qa.get("query") or "").strip()
                a = str(qa.get("answer") or qa.get("gold_answer") or "").strip()
                if not q:
                    continue
                qtype = str(qa.get("question_type") or qa.get("type") or qa.get("category") or "halumem_qa")
                is_abs = bool(qa.get("is_unanswerable") or qa.get("should_abstain") or "abstain" in qtype.lower() or "false" in qtype.lower())
                cases.append(
                    ExternalMemoryCase(
                        benchmark="halumem",
                        case_id=f"{conv_id}_q{q_idx:04d}",
                        conversation_id=conv_id,
                        category=qtype,
                        sessions=sessions,
                        query=q,
                        expected_answer=a,
                        should_abstain=is_abs,
                        metadata={"raw_type": qtype},
                    )
                )
        else:
            q = str(item.get("question") or item.get("query") or "").strip()
            a = str(item.get("answer") or item.get("gold_answer") or "").strip()
            if q:
                qtype = str(item.get("question_type") or item.get("category") or "halumem_qa")
                is_abs = bool(item.get("is_unanswerable") or item.get("should_abstain") or "abstain" in qtype.lower())
                cases.append(
                    ExternalMemoryCase(
                        benchmark="halumem",
                        case_id=f"{conv_id}_q0000",
                        conversation_id=conv_id,
                        category=qtype,
                        sessions=sessions,
                        query=q,
                        expected_answer=a,
                        should_abstain=is_abs,
                        metadata={"raw_type": qtype},
                    )
                )
    return cases


def _extract_beam_expected(qa: Mapping[str, Any]) -> str:
    """Extract ground-truth answer or grading rubric across all 10 BEAM ability schemas."""
    for key in ("ideal_response", "answer", "expected_answer", "gold_answer", "ground_truth", "reference", "target"):
        val = qa.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and val:
            joined = " ; ".join(str(x).strip() for x in val if str(x).strip())
            if joined:
                return joined
    parts: list[str] = []
    for key in (
        "rubric",
        "rubric_points",
        "criteria",
        "key_points",
        "expected_behavior",
        "resolution",
        "summary",
        "points",
        "facts",
        "constraints",
        "instructions",
        "preferences",
    ):
        val = qa.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
        elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and val:
            parts.append(" | ".join(str(x).strip() for x in val if str(x).strip()))
        elif isinstance(val, Mapping) and val:
            parts.append(json.dumps(val, ensure_ascii=False))
    if parts:
        return " || ".join(parts)
    skip = {
        "question",
        "query",
        "id",
        "question_id",
        "ability",
        "category",
        "chat_id",
        "turn_id",
        "source_chat_ids",
        "source_turns",
    }
    extra = [f"{k}: {v}" for k, v in qa.items() if k not in skip and v not in (None, "", [], {})]
    return " | ".join(extra)


def normalize_beam_records(
    raw_data: Sequence[Mapping[str, Any]],
    *,
    tier_name: str = "beam",
) -> list[ExternalMemoryCase]:
    """Normalize Mohammadta/BEAM or BEAM-10M records into ``ExternalMemoryCase`` rows."""
    cases: list[ExternalMemoryCase] = []
    for idx, item in enumerate(raw_data):
        conv_id = str(item.get("conversation_id") or item.get("id") or f"{tier_name}_{idx:04d}")
        sessions = _extract_sessions_generic(item, conv_id)
        if not sessions:
            continue
        qa_entries = item.get("probing_questions") or item.get("questions") or item.get("qa")
        if isinstance(qa_entries, str):
            raw_qa = qa_entries.strip()
            if raw_qa.startswith(("[", "{", '"', "'")):
                try:
                    parsed_qa = json.loads(raw_qa)
                    if isinstance(parsed_qa, str):
                        try:
                            parsed_qa = json.loads(parsed_qa)
                        except Exception:
                            parsed_qa = ast.literal_eval(parsed_qa)
                    qa_entries = parsed_qa
                except Exception:
                    try:
                        qa_entries = ast.literal_eval(raw_qa)
                    except Exception:
                        pass
        if isinstance(qa_entries, Mapping):
            # BEAM often groups probing_questions by ability category: {"abstention": [...], ...}
            for ability, qlist in qa_entries.items():
                if not isinstance(qlist, Sequence) or isinstance(qlist, (str, bytes)):
                    continue
                for q_idx, qa in enumerate(qlist):
                    if not isinstance(qa, Mapping):
                        continue
                    q = str(qa.get("question") or qa.get("query") or "").strip()
                    a = _extract_beam_expected(qa)
                    if not q:
                        continue
                    ab_low = str(ability).lower()
                    cases.append(
                        ExternalMemoryCase(
                            benchmark="beam",
                            case_id=f"{conv_id}_{ab_low}_{q_idx:03d}",
                            conversation_id=conv_id,
                            category=str(ability),
                            sessions=sessions,
                            query=q,
                            expected_answer=a,
                            should_abstain=("abstain" in ab_low or "abstention" in ab_low),
                            metadata={"tier": tier_name, "rubric": qa.get("rubric")},
                        )
                    )
        elif isinstance(qa_entries, Sequence) and not isinstance(qa_entries, (str, bytes)):
            for q_idx, qa in enumerate(qa_entries):
                if not isinstance(qa, Mapping):
                    continue
                q = str(qa.get("question") or qa.get("query") or "").strip()
                a = _extract_beam_expected(qa)
                if not q:
                    continue
                cat = str(qa.get("category") or qa.get("ability") or "beam_qa")
                cases.append(
                    ExternalMemoryCase(
                        benchmark="beam",
                        case_id=f"{conv_id}_q{q_idx:04d}",
                        conversation_id=conv_id,
                        category=cat,
                        sessions=sessions,
                        query=q,
                        expected_answer=a,
                        should_abstain=("abstain" in cat.lower() or "abstention" in cat.lower()),
                        metadata={"tier": tier_name},
                    )
                )
        else:
            q = str(item.get("question") or item.get("query") or "").strip()
            a = str(item.get("ideal_response") or item.get("answer") or "").strip()
            if q:
                cat = str(item.get("category") or item.get("ability") or "beam_qa")
                cases.append(
                    ExternalMemoryCase(
                        benchmark="beam",
                        case_id=f"{conv_id}_q0000",
                        conversation_id=conv_id,
                        category=cat,
                        sessions=sessions,
                        query=q,
                        expected_answer=a,
                        should_abstain=("abstain" in cat.lower() or "abstention" in cat.lower()),
                        metadata={"tier": tier_name},
                    )
                )
    return cases


def save_external_cases_jsonl(cases: Sequence[ExternalMemoryCase], path: str | Path) -> int:
    """Write normalized ``ExternalMemoryCase`` records to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
    return len(cases)


def load_beam_parquet_cases(
    parquet_paths: Sequence[str | Path],
    *,
    tier_name: str = "beam_10M",
    benchmark_name: str = "beam_10m",
) -> list[ExternalMemoryCase]:
    """Zero-duplication loader for Mohammadta/BEAM-10M Parquet shards (shares session tuple across QAs)."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    cases: list[ExternalMemoryCase] = []
    for pp in sorted(Path(p) for p in parquet_paths):
        tbl = pq.read_table(pp)
        rows = tbl.to_pylist()
        norm = normalize_beam_records(rows, tier_name=tier_name)
        for c in norm:
            cases.append(
                ExternalMemoryCase(
                    benchmark=benchmark_name,
                    case_id=c.case_id,
                    conversation_id=c.conversation_id,
                    category=c.category,
                    sessions=c.sessions,
                    query=c.query,
                    expected_answer=c.expected_answer,
                    should_abstain=c.should_abstain,
                    question_date=c.question_date,
                    metadata=c.metadata,
                )
            )
    return cases


def resolve_benchmark_path(bench_dir: str | Path, bench_name: str) -> Path | list[Path] | None:
    """Resolve a benchmark name (including NovelBench `.jsonl.gz` files and BEAM parquet shards)."""
    bdir = Path(bench_dir)
    key = str(bench_name).strip()
    if not key:
        return None
    candidates: list[str] = list(BENCHMARK_FILENAME_REGISTRY.get(key, ()))
    for fallback in (f"{key}_eval.jsonl", f"{key}_eval.jsonl.gz", f"{key}.jsonl.gz", f"{key}.jsonl"):
        if fallback not in candidates:
            candidates.append(fallback)
    for fname in candidates:
        cand = bdir / fname
        if cand.is_file():
            return cand
    pq_matches = sorted(bdir.glob(f"{key}*.parquet"))
    if pq_matches:
        return pq_matches
    return None


def load_external_cases_jsonl(path: str | Path, *, limit: int | None = None) -> list[ExternalMemoryCase]:
    """Load normalized ``ExternalMemoryCase`` records from ``.jsonl`` or ``.jsonl.gz``.

    Supports zero-duplication multi-case files (e.g. ``novelbench_user_5books_eval.jsonl.gz``)
    where full-book ``sessions`` are serialized once on the primary row of each ``conversation_id``
    and omitted (``sessions: []``) on subsequent rows: caches the first non-empty immutable
    ``tuple[SessionBlock, ...]`` per ``conversation_id`` and shares that exact tuple reference
    across all empty-``sessions`` rows (zero extra RAM, safe under arbitrary stratified slicing).
    """
    import gzip

    in_path = Path(path)
    out: list[ExternalMemoryCase] = []
    sessions_by_conv: dict[str, tuple[SessionBlock, ...]] = {}
    pending_refs: list[tuple[int, str]] = []
    opener = gzip.open if in_path.name.endswith(".gz") else open
    with opener(in_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            case = ExternalMemoryCase.from_dict(json.loads(s))
            if case.sessions:
                if case.conversation_id not in sessions_by_conv:
                    sessions_by_conv[case.conversation_id] = case.sessions
                out.append(case)
            else:
                ref_id = str(case.metadata.get("sessions_shared_with_conversation_id") or case.conversation_id)
                shared = sessions_by_conv.get(ref_id)
                if shared is not None:
                    out.append(
                        ExternalMemoryCase(
                            benchmark=case.benchmark,
                            case_id=case.case_id,
                            conversation_id=case.conversation_id,
                            category=case.category,
                            sessions=shared,
                            query=case.query,
                            expected_answer=case.expected_answer,
                            should_abstain=case.should_abstain,
                            question_date=case.question_date,
                            metadata=case.metadata,
                        )
                    )
                else:
                    pending_refs.append((len(out), ref_id))
                    out.append(case)
            if limit is not None and len(out) >= limit:
                break
    for idx, ref_id in pending_refs:
        shared = sessions_by_conv.get(ref_id)
        if shared is not None:
            case = out[idx]
            out[idx] = ExternalMemoryCase(
                benchmark=case.benchmark,
                case_id=case.case_id,
                conversation_id=case.conversation_id,
                category=case.category,
                sessions=shared,
                query=case.query,
                expected_answer=case.expected_answer,
                should_abstain=case.should_abstain,
                question_date=case.question_date,
                metadata=case.metadata,
            )
    return out


def extract_eval_leakage_blacklist(cases: Iterable[ExternalMemoryCase]) -> dict[str, Any]:
    """Extract normalized question hashes & distinctive proper-noun fingerprints for zero-leakage checks."""
    q_hashes: set[str] = set()
    proper_nouns: set[str] = set()
    by_bench: dict[str, int] = {}

    # Multi-word capitalized phrases or distinctive alphanumeric tokens from eval queries/answers
    cap_phrase_re = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")
    for c in cases:
        by_bench[c.benchmark] = by_bench.get(c.benchmark, 0) + 1
        norm_q = re.sub(r"\s+", " ", c.query.strip().lower())
        q_hashes.add(hashlib.sha256(norm_q.encode("utf-8")).hexdigest()[:16])
        for blob in (c.query, c.expected_answer):
            for match in cap_phrase_re.findall(blob):
                if len(match) >= 6:
                    proper_nouns.add(match)

    return {
        "total_eval_cases": sum(by_bench.values()),
        "by_benchmark": by_bench,
        "question_sha256_prefixes": sorted(q_hashes),
        "distinctive_phrases": sorted(proper_nouns)[:5000],
    }


def stage_all_external_benchmarks(
    output_dir: str | Path,
    *,
    hf_token: str | None = None,
    log_fn: Any = None,
) -> dict[str, Any]:
    """Download and normalize all 5 external benchmarks strictly as EVAL-ONLY JSONL files.

    Designed to run on a ``< 0.01 CU`` Colab CPU runtime (never on the local Windows PC).
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    log = log_fn or (lambda m: print(f"[bench_stage] {m}", flush=True))

    manifest: dict[str, Any] = {"benchmarks": {}, "errors": {}}
    all_cases: list[ExternalMemoryCase] = []

    def _record(name: str, cases: list[ExternalMemoryCase], source: str) -> None:
        if not cases:
            manifest["errors"][name] = f"0 cases normalized from {source}"
            return
        fp = out_root / f"{name}_eval.jsonl"
        n = save_external_cases_jsonl(cases, fp)
        cats: dict[str, int] = {}
        convs: set[str] = set()
        for c in cases:
            cats[c.category] = cats.get(c.category, 0) + 1
            convs.add(c.conversation_id)
        manifest["benchmarks"][name] = {
            "file": fp.name,
            "source": source,
            "num_cases": n,
            "num_conversations": len(convs),
            "bytes": fp.stat().st_size,
            "categories": cats,
        }
        all_cases.extend(cases)
        log(f"Staged {name}: {n} cases across {len(convs)} conversations ({fp.stat().st_size / 1e6:.2f} MB)")

    # 1. LoCoMo (canonical snap-research/locomo GitHub JSON)
    try:
        log("Fetching LoCoMo (snap-research/locomo locomo10.json)...")
        req = urllib.request.Request(LOCOMO_RAW_URL, headers={"User-Agent": "strataq-eval/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw_locomo = json.loads(resp.read().decode("utf-8"))
        _record("locomo", normalize_locomo_records(raw_locomo), LOCOMO_RAW_URL)
    except Exception as exc:
        manifest["errors"]["locomo"] = f"{type(exc).__name__}: {exc}"
        log(f"LoCoMo fetch failed: {exc}")

    # 2. LongMemEval-S (xiaowu0162/longmemeval-cleaned HF repo)
    try:
        log("Fetching LongMemEval-S (xiaowu0162/longmemeval-cleaned)...")
        hf_hub = importlib.import_module("huggingface_hub")
        local_lme = hf_hub.hf_hub_download(
            repo_id="xiaowu0162/longmemeval-cleaned",
            filename="longmemeval_s_cleaned.json",
            repo_type="dataset",
            token=hf_token or None,
        )
        raw_lme = json.loads(Path(local_lme).read_text(encoding="utf-8"))
        _record("longmemeval_s", normalize_longmemeval_records(raw_lme), "xiaowu0162/longmemeval-cleaned")
    except Exception as exc:
        manifest["errors"]["longmemeval_s"] = f"{type(exc).__name__}: {exc}"
        log(f"LongMemEval-S fetch failed: {exc}")

    # 3. PersonaMem v2 (bowen-upenn/PersonaMem-v2 with cached chat_history_32k_link resolution)
    datasets_mod = importlib.import_module("datasets")
    hf_hub = importlib.import_module("huggingface_hub")
    try:
        log("Fetching PersonaMem-v2 (bowen-upenn/PersonaMem-v2)...")
        ds_pm = datasets_mod.load_dataset("bowen-upenn/PersonaMem-v2", token=hf_token or None)
        split_name = "benchmark_text" if "benchmark_text" in ds_pm else ("test" if "test" in ds_pm else next(iter(ds_pm.keys())))
        rows = [dict(r) for r in ds_pm[split_name]]
        # Resolve up to 500 representative test rows with full 32K chat history JSONL files (cached by link!)
        link_cache: dict[str, Any] = {}

        def _resolve_pm_link(rel_link: str) -> Any:
            if rel_link in link_cache:
                return link_cache[rel_link]
            try:
                lp = Path(
                    hf_hub.hf_hub_download(
                        repo_id="bowen-upenn/PersonaMem-v2",
                        filename=rel_link.lstrip("/"),
                        repo_type="dataset",
                        token=hf_token or None,
                    )
                )
                txt = lp.read_text(encoding="utf-8", errors="replace")
                val = json.loads(txt) if rel_link.endswith(".json") else [json.loads(l) for l in txt.splitlines() if l.strip()]
                link_cache[rel_link] = val
                return val
            except Exception:
                link_cache[rel_link] = None
                return None

        cases = normalize_personamem_records(rows[:600], history_resolver=_resolve_pm_link)
        _record("personamem_v2", cases, f"bowen-upenn/PersonaMem-v2:{split_name}")
    except Exception as exc:
        manifest["errors"]["personamem_v2"] = f"{type(exc).__name__}: {exc}"
        log(f"PersonaMem-v2 failed: {exc}")

    # 4. HaluMem (IAAR-Shanghai/HaluMem — Medium JSONL with session-nested questions)
    try:
        log("Fetching HaluMem (IAAR-Shanghai/HaluMem)...")
        files = hf_hub.list_repo_files("IAAR-Shanghai/HaluMem", repo_type="dataset", token=hf_token or None)
        json_files = [f for f in files if f.endswith((".json", ".jsonl")) and "medium" in f.lower()] or [
            f for f in files if f.endswith((".json", ".jsonl"))
        ]
        halu_rows: list[dict[str, Any]] = []
        for jf in json_files[:1]:
            lp = Path(
                hf_hub.hf_hub_download(
                    repo_id="IAAR-Shanghai/HaluMem",
                    filename=jf,
                    repo_type="dataset",
                    token=hf_token or None,
                )
            )
            if jf.endswith(".jsonl"):
                for line in lp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        halu_rows.append(json.loads(line))
            else:
                loaded = json.loads(lp.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    halu_rows.extend(loaded)
                elif isinstance(loaded, dict):
                    halu_rows.append(loaded)
        cases = normalize_halumem_records(halu_rows)
        _record("halumem", cases, f"IAAR-Shanghai/HaluMem:{json_files[:1]}")
    except Exception as exc:
        manifest["errors"]["halumem"] = f"{type(exc).__name__}: {exc}"
        log(f"HaluMem fetch failed: {exc}")

    # 5. BEAM (Mohammadta/BEAM — Parquet splits 100K & 500K via datasets.load_dataset!)
    try:
        log("Fetching BEAM (Mohammadta/BEAM Parquet splits 100K & 500K)...")
        beam_cases: list[ExternalMemoryCase] = []
        for split_name in ("100K", "500K"):
            try:
                ds_b = datasets_mod.load_dataset("Mohammadta/BEAM", split=split_name, token=hf_token or None)
                rows_b = [dict(r) for r in ds_b]
                norm_b = normalize_beam_records(rows_b, tier_name=f"beam_{split_name}")
                beam_cases.extend(norm_b)
                if not norm_b and rows_b:
                    manifest["errors"][f"beam_{split_name}_schema"] = f"keys={list(rows_b[0].keys())}"
            except Exception as exc_s:
                manifest["errors"][f"beam_{split_name}"] = f"{type(exc_s).__name__}: {exc_s}"
        _record("beam", beam_cases, "Mohammadta/BEAM:100K+500K")
    except Exception as exc:
        manifest["errors"]["beam"] = f"{type(exc).__name__}: {exc}"
        log(f"BEAM fetch failed: {exc}")

    blacklist = extract_eval_leakage_blacklist(all_cases)
    (out_root / "eval_leakage_blacklist.json").write_text(
        json.dumps(blacklist, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest["leakage_blacklist_summary"] = {
        "total_eval_cases": blacklist["total_eval_cases"],
        "question_hashes": len(blacklist["question_sha256_prefixes"]),
        "distinctive_phrases": len(blacklist["distinctive_phrases"]),
    }
    (out_root / "benchmarks_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
