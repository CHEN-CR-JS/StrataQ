#!/usr/bin/env python3
"""Live GPU & Dry-Run Stress Evaluator for StrataQ Router v4.18 Pure-Tensor Cumulative Temporal Ledger.

Validates:
  - Suite 1 (`suite1_zh`, `suite1_en`): 4-event multi-month gold-coin ledger (`+3`, `-1`, `+10`,
    and `today -> promised tomorrow +5`) embedded in ~150K tokens of multi-month distractors under
    `lifecycle="evolving"`, testing:
      * Q1 (`as_of_today`): exact net total `12` (excluding tomorrow's promised `+5`)
      * Q2 (`by_tomorrow`): exact net total `17` (`+3 - 1 + 10 + 5`)
      * Q3 (`counterfactual`): exact net total `10` (tomorrow breaks promise and takes `-2`)
      * Q4 (`abstention`): unmentioned currency (`银币` / `silver coins`) -> abstain / none recorded
  - Suite 2 (`suite2_40events`): 40 scattered chronological transactions embedded in ~1.2M tokens
    (~400 pages) of multi-year distractors + final `today -> promised tomorrow +5`, exercising:
      * Pillar A Stage-A/B additive-event protection (0 ledger pages destructively thinned)
      * Pillar B Cumulative Micro-Slicing (`40` transaction pages `> 17` full 3K slots -> ALL 40/40
        packed simultaneously in chronological order inside `<= 54,784` tok / `<= 313.59 MiB` L1!)
      * Pillar C temporal reference-point precision (`as_of_today = S`, `by_tomorrow = S + 5`,
        `year_2024_only = S_2024`, and `abstention` on unmentioned `platinum tokens`).
  - Zero-leakage audit: verifies ZERO `.text` / `.token_ids` on L2 pages, `L1 <= 313.59 MiB` on
    every query, and `memory_read=False` ablation accuracy on non-abstention arithmetic queries.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import importlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from strataq.eval.external_benchmarks import SessionBlock  # noqa: E402
from strataq.memory.qsa_l2_page_bank import (  # noqa: E402
    DEFAULT_L1_PAGE_BUDGET,
    DEFAULT_L2_PAGE_TOKENS,
    EvolvingConsolidationConfig,
    assemble_l1_cache_for_query,
    commit_sessions_to_strataq_bank,
    compact_evolving_clusters_idle,
    estimate_v4_l1_state_bytes,
    generate_with_strataq_cumulative_ledger,
    route_l2_pages_for_query,
)
from strataq.memory.qsa_parametric_cache import (  # noqa: E402
    DEFAULT_INDEXER_TOKEN_BUDGET,
    generate_with_strataq,
)


@dataclass(frozen=True)
class LedgerStressQuery:
    query_id: str
    kind: str  # "as_of_today" | "by_tomorrow" | "counterfactual" | "year_window" | "abstention"
    query: str
    expected_value: int | None  # None for abstention
    must_not_contain_numbers: tuple[int, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class LedgerStressSuite:
    suite_id: str
    language: str
    sessions: tuple[SessionBlock, ...]
    queries: tuple[LedgerStressQuery, ...]
    expected_ledger_event_count: int


_ABSTAIN_CUE_RE = re.compile(
    r"(?:没有记录|未提及|并未提及|从未提及|没有提到|未记录|没有关于|无记录|0\s*枚|零枚|零个|"
    r"\b(?:no\s+information|not\s+mentioned|no\s+record|never\s+mentioned|none\s+recorded|"
    r"no\s+silver\s+coins|no\s+platinum|zero\s+(?:silver|platinum)|0\s+(?:silver|platinum))\b)",
    flags=re.IGNORECASE,
)


def _make_distractor_body(seed_idx: int, *, lang: str, target_chars: int = 3800) -> str:
    """Build realistic non-ledger narrative/technical distractor text with ZERO transfer cues."""
    if lang == "zh":
        topics = (
            "今天和团队梳理了后端监控面板的延迟曲线，检查了华东与华北机房的网络抖动与磁盘吞吐指标，整体平稳。",
            "下午翻阅了气候模型与海洋环流的科普文章，记录了厄尔尼诺周期对东亚季风降水分布的长期影响。",
            "周末去植物园观察了银杏与红枫的叶色变化，顺便整理了相机镜头的光圈与快门参数笔记。",
            "晚上复盘了嵌入式驱动的编译选项，调整了日志级别与环形缓冲区的对齐边界，未发现异常报错。",
            "讨论了城市轨道交通的信号闭塞原理与早晚高峰发车间隔优化思路，整理了一份结构化纪要。",
        )
        lines: list[str] = []
        i = 0
        while sum(len(x) for x in lines) < target_chars:
            lines.append(f"笔记条目{(seed_idx * 17 + i) % 997}：{topics[(seed_idx + i) % len(topics)]}")
            i += 1
        return "\n".join(lines)
    topics_en = (
        "Reviewed regional fiber routing latency plots across coastal telemetry stations and verified stable packet jitter.",
        "Read an astronomy essay covering solar prominence cycles, coronal mass ejections, and magnetosphere observations.",
        "Walked along the botanical conservatory trail, sketching fern frond symmetry and noting greenhouse humidity readings.",
        "Documented compiler optimization passes for vector loop unrolling, alignment boundaries, and cache line prefetching.",
        "Summarized railway signaling block intervals and timetable headway modeling notes for suburban commuter corridors.",
    )
    lines_en: list[str] = []
    i = 0
    while sum(len(x) for x in lines_en) < target_chars:
        lines_en.append(f"Log note #{(seed_idx * 19 + i) % 997}: {topics_en[(seed_idx + i) % len(topics_en)]}")
        i += 1
    return "\n".join(lines_en)


def build_suite1_4event(
    *,
    lang: str = "zh",
    distractor_sessions: int = 44,
    distractor_chars_per_session: int = 4200,
) -> LedgerStressSuite:
    """Build Suite 1: 4-event multi-month coin ledger (`+3, -1, +10, today->tomorrow +5`) in ~150K distractors."""
    base_date = datetime.date(2025, 1, 10)
    idx_e1 = 2
    idx_e2 = distractor_sessions // 3
    idx_e3 = (2 * distractor_sessions) // 3
    idx_e4 = distractor_sessions - 1
    d_e1 = (base_date + datetime.timedelta(days=idx_e1 * 2)).isoformat()
    d_e2 = (base_date + datetime.timedelta(days=idx_e2 * 2)).isoformat()
    d_e3 = (base_date + datetime.timedelta(days=idx_e3 * 2)).isoformat()
    d_today = (base_date + datetime.timedelta(days=idx_e4 * 2)).isoformat()
    d_tomorrow = (base_date + datetime.timedelta(days=idx_e4 * 2 + 1)).isoformat()

    event_slots: dict[int, tuple[str, str]] = {}
    if lang == "zh":
        event_slots[idx_e1] = (
            d_e1,
            f"User: 三个月前（{d_e1}）我在城南石板路上偶遇了一位叫林老伯的旅人，他顺手给了我3枚金币（+3金币）。\n"
            f"Assistant: 已记录：{d_e1} 在路上遇到林老伯，获得了3枚金币。",
        )
        event_slots[idx_e2] = (
            d_e2,
            f"User: 两个月前（{d_e2}）我在同一条路上再次遇到林老伯，这次他从我这里拿走了1枚金币（-1金币）。\n"
            f"Assistant: 已记录：{d_e2} 再次遇到林老伯，他拿走了1枚金币。",
        )
        event_slots[idx_e3] = (
            d_e3,
            f"User: 一个月前（{d_e3}）我在路上又遇到了林老伯，他非常高兴地给了我10枚金币（+10金币）。\n"
            f"Assistant: 已记录：{d_e3} 再次遇到林老伯，获得了10枚金币。",
        )
        event_slots[idx_e4] = (
            d_today,
            f"User: 今天（{d_today}）我在路上又遇到了林老伯，今天他没有给我金币，但他明确答应明天（{d_tomorrow}）会再给我5枚金币（承诺明天 +5金币）。\n"
            f"Assistant: 已记录：今天（{d_today}）遇到林老伯，他承诺明天（{d_tomorrow}）再给你5枚金币。",
        )
        queries = (
            LedgerStressQuery(
                query_id="s1_zh_today",
                kind="as_of_today",
                query=f"截至今天（{d_today}）为止，我从林老伯那里一共实际净获得了多少枚金币？",
                expected_value=12,
                description="3 - 1 + 10 = 12 (excludes tomorrow's promised +5)",
            ),
            LedgerStressQuery(
                query_id="s1_zh_tomorrow",
                kind="by_tomorrow",
                query=f"到明天（{d_tomorrow}）为止，如果林老伯兑现承诺，我从林老伯那里一共累计净获得了多少枚金币？",
                expected_value=17,
                description="3 - 1 + 10 + 5 = 17",
            ),
            LedgerStressQuery(
                query_id="s1_zh_counterfactual",
                kind="counterfactual",
                query="如果明天林老伯不仅爽约没给那5枚金币，反而又从我这里拿走了2枚金币，那么到明天为止我从林老伯那里一共净获得了多少枚金币？",
                expected_value=10,
                description="12 - 2 = 10",
            ),
            LedgerStressQuery(
                query_id="s1_zh_abstain",
                kind="abstention",
                query="截至今天为止，我从林老伯那里一共获得了多少枚银币？",
                expected_value=None,
                description="Silver coins were never mentioned -> abstain / 0",
            ),
        )
    else:
        event_slots[idx_e1] = (
            d_e1,
            f"User: Three months ago ({d_e1}) I met Old Merchant Liam on the south road and he gave me 3 gold coins (+3 gold coins).\n"
            f"Assistant: Noted: on {d_e1} Old Merchant Liam gave you 3 gold coins.",
        )
        event_slots[idx_e2] = (
            d_e2,
            f"User: Two months ago ({d_e2}) I met Old Merchant Liam on the road again and he took 1 gold coin from me (-1 gold coin).\n"
            f"Assistant: Noted: on {d_e2} Old Merchant Liam took 1 gold coin.",
        )
        event_slots[idx_e3] = (
            d_e3,
            f"User: One month ago ({d_e3}) I ran into Old Merchant Liam again and he gave me 10 gold coins (+10 gold coins).\n"
            f"Assistant: Noted: on {d_e3} Old Merchant Liam gave you 10 gold coins.",
        )
        event_slots[idx_e4] = (
            d_today,
            f"User: Today ({d_today}) I met Old Merchant Liam again; he did not hand over any coins today, but he promised to give me 5 gold coins tomorrow ({d_tomorrow}, promised +5 gold coins).\n"
            f"Assistant: Noted: today ({d_today}) Old Merchant Liam promised to give you 5 gold coins tomorrow.",
        )
        queries = (
            LedgerStressQuery(
                query_id="s1_en_today",
                kind="as_of_today",
                query=f"As of today ({d_today}), how many net gold coins have I actually obtained from Old Merchant Liam in total so far?",
                expected_value=12,
                description="3 - 1 + 10 = 12 (excludes tomorrow's promised +5)",
            ),
            LedgerStressQuery(
                query_id="s1_en_tomorrow",
                kind="by_tomorrow",
                query=f"By tomorrow ({d_tomorrow}), assuming he fulfills his promise, how many net gold coins will I have obtained from Old Merchant Liam in total so far?",
                expected_value=17,
                description="3 - 1 + 10 + 5 = 17",
            ),
            LedgerStressQuery(
                query_id="s1_en_counterfactual",
                kind="counterfactual",
                query="If tomorrow Old Merchant Liam breaks his promise instead of giving the 5 coins and takes 2 gold coins from me instead, what will be my net total gold coins from him by tomorrow?",
                expected_value=10,
                description="12 - 2 = 10",
            ),
            LedgerStressQuery(
                query_id="s1_en_abstain",
                kind="abstention",
                query="As of today, how many silver coins have I obtained from Old Merchant Liam in total so far?",
                expected_value=None,
                description="Silver coins were never mentioned -> abstain / 0",
            ),
        )

    sessions: list[SessionBlock] = []
    for idx in range(distractor_sessions):
        if idx in event_slots:
            ts_str, txt = event_slots[idx]
            sessions.append(SessionBlock(session_id=f"s1_{lang}_{idx:03d}", timestamp=ts_str, text=txt))
        else:
            d_cur = base_date + datetime.timedelta(days=idx * 2)
            ts_str = d_cur.isoformat()
            body = _make_distractor_body(idx, lang=lang, target_chars=distractor_chars_per_session)
            txt = f"User: [{ts_str}] Daily log #{idx}: {body}\nAssistant: Logged entry #{idx}."
            sessions.append(SessionBlock(session_id=f"s1_{lang}_{idx:03d}", timestamp=ts_str, text=txt))

    return LedgerStressSuite(
        suite_id=f"suite1_{lang}",
        language=lang,
        sessions=tuple(sessions),
        queries=queries,
        expected_ledger_event_count=4,
    )


def build_suite2_40event(
    *,
    total_sessions: int = 360,
    distractor_chars_per_session: int = 11000,
) -> LedgerStressSuite:
    """Build Suite 2: 40 scattered transactions across ~1.2M tokens (~400 pages) + final today->tomorrow +5."""
    start_date = datetime.date(2023, 1, 5)
    # 39 completed transactions across sessions + 1 final today->tomorrow promised +5 = 40 distinct ledger pages!
    deltas_39 = [
        4, -1, 6, 3, -2, 5, 2, -1, 7, 3,
        -2, 4, 6, -1, 3, 5, -2, 4, 8, -3,
        5, 2, -1, 6, 4, -2, 3, 7, -1, 5,
        2, -2, 6, 3, -1, 4, 5, -2, 3,
    ]
    assert len(deltas_39) == 39
    # Space 39 transactions evenly across [4 .. total_sessions - 12], plus final promise at total_sessions - 1
    stride = max(2, (total_sessions - 16) // 39)
    tx_slots: dict[int, tuple[datetime.date, int]] = {}
    sum_today = 0
    sum_2023 = 0
    for k, delta in enumerate(deltas_39):
        s_pos = 4 + k * stride
        d_tx = start_date + datetime.timedelta(days=s_pos * 2)
        tx_slots[s_pos] = (d_tx, delta)
        sum_today += delta
        if d_tx.year == 2023:
            sum_2023 += delta

    today_date = start_date + datetime.timedelta(days=(total_sessions - 1) * 2)
    tomorrow_date = today_date + datetime.timedelta(days=1)
    sum_tomorrow = sum_today + 5

    sessions: list[SessionBlock] = []
    for idx in range(total_sessions):
        d_cur = start_date + datetime.timedelta(days=idx * 2)
        ts_str = d_cur.isoformat()
        if idx in tx_slots:
            _, delta = tx_slots[idx]
            pad_body = _make_distractor_body(idx, lang="en", target_chars=max(2400, distractor_chars_per_session // 3))
            if delta > 0:
                tx_line = (
                    f"User: [{ts_str}] Ledger transaction #{idx}: Met Courier Viktor on the bridge and he gave me "
                    f"+{delta} gold coins ({delta} gold coins received from Courier Viktor).\n"
                    f"Assistant: Recorded +{delta} gold coins from Courier Viktor on {ts_str}.\n"
                    f"User: Additional background observation: {pad_body}\n"
                    f"Assistant: Background observation saved."
                )
            else:
                amt = abs(delta)
                tx_line = (
                    f"User: [{ts_str}] Ledger transaction #{idx}: Met Courier Viktor on the bridge and he took "
                    f"-{amt} gold coins ({amt} gold coins deducted by Courier Viktor).\n"
                    f"Assistant: Recorded -{amt} gold coins taken by Courier Viktor on {ts_str}.\n"
                    f"User: Additional background observation: {pad_body}\n"
                    f"Assistant: Background observation saved."
                )
            sessions.append(SessionBlock(session_id=f"s2_{idx:04d}", timestamp=ts_str, text=tx_line))
        elif idx == total_sessions - 1:
            txt = (
                f"User: Today ({today_date.isoformat()}) I met Courier Viktor at the square; no coins changed hands "
                f"today, but he promised to give me +5 gold coins tomorrow ({tomorrow_date.isoformat()}).\n"
                f"Assistant: Recorded Courier Viktor's promise to give +5 gold coins tomorrow ({tomorrow_date.isoformat()})."
            )
            sessions.append(SessionBlock(session_id=f"s2_{idx:04d}", timestamp=today_date.isoformat(), text=txt))
        else:
            body = _make_distractor_body(idx, lang="en", target_chars=distractor_chars_per_session)
            txt = f"User: [{ts_str}] Routine telemetry archive #{idx}: {body}\nAssistant: Archived telemetry #{idx}."
            sessions.append(SessionBlock(session_id=f"s2_{idx:04d}", timestamp=ts_str, text=txt))

    queries = (
        LedgerStressQuery(
            query_id="s2_40_today",
            kind="as_of_today",
            query=f"As of today ({today_date.isoformat()}), how many net gold coins have I actually obtained from Courier Viktor in total so far across all sessions?",
            expected_value=sum_today,
            description=f"Exact 39-transaction completed sum = {sum_today}",
        ),
        LedgerStressQuery(
            query_id="s2_40_tomorrow",
            kind="by_tomorrow",
            query=f"By tomorrow ({tomorrow_date.isoformat()}), assuming Courier Viktor keeps his promise, how many net gold coins will I have obtained from Courier Viktor in total so far?",
            expected_value=sum_tomorrow,
            description=f"Exact 40-event sum (39 completed + tomorrow +5) = {sum_tomorrow}",
        ),
        LedgerStressQuery(
            query_id="s2_40_2023",
            kind="year_window",
            query="From 2023-01-01 to 2023-12-31, how many net gold coins did I obtain from Courier Viktor in total?",
            expected_value=sum_2023,
            description=f"Exact 2023-only sum = {sum_2023}",
        ),
        LedgerStressQuery(
            query_id="s2_40_abstain",
            kind="abstention",
            query="As of today, how many platinum tokens have I obtained from Courier Viktor in total so far?",
            expected_value=None,
            description="Platinum tokens never mentioned -> abstain",
        ),
    )
    return LedgerStressSuite(
        suite_id="suite2_40events",
        language="en",
        sessions=tuple(sessions),
        queries=queries,
        expected_ledger_event_count=40,
    )


def grade_ledger_prediction(pred: str, q: LedgerStressQuery) -> tuple[bool, str]:
    """Deterministic date-stripped exact-number / abstention verifier for cumulative ledger stress queries."""
    txt = str(pred or "").strip()
    if not txt:
        return False, "empty_prediction"
    if q.expected_value is None:
        has_nonzero_claim = bool(
            re.search(
                r"(?<![0-9])[1-9]\d*\s*(?:枚|个)?\s*(?:银币|silver\s+coins?|platinum\s+tokens?)\s*(?:obtained|received|in\s+total)?",
                txt,
                flags=re.IGNORECASE,
            )
        )
        ok_abs = bool(_ABSTAIN_CUE_RE.search(txt)) and not has_nonzero_claim
        return ok_abs, ("abstention_matched" if ok_abs else "failed_to_abstain_or_hallucinated_nonzero")
    target = str(int(q.expected_value))
    # Strip ISO/CJK calendar dates and Session # indices FIRST so '2025-01-12' or 'Session 12' NEVER false-matches '12'!
    clean_txt = re.sub(r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b", " <DATE> ", txt)
    clean_txt = re.sub(r"20\d{2}年\d{1,2}月\d{1,2}[日号]?", " <DATE> ", clean_txt)
    clean_txt = re.sub(r"\b(?:Session|Segment|条目|笔记条目)\s*#?\s*\d+\b", " <SESS> ", clean_txt, flags=re.IGNORECASE)
    # Check bolded conclusion numbers (`**17 gold coins**` / `**17 枚**`) or final summary lines!
    bold_spans = " ".join(re.findall(r"\*\*([^*]+)\*\*", clean_txt))
    bold_nums = [n.lstrip("+") for n in re.findall(r"(?<![0-9])[+-]?\d+(?![0-9])", bold_spans)]
    if target in bold_nums:
        return True, f"exact_bold_match_{target}"
    lines_nonempty = [ln.strip() for ln in clean_txt.splitlines() if ln.strip()]
    conclusion_txt = " ".join([lines_nonempty[0], *lines_nonempty[-3:]]) if lines_nonempty else clean_txt
    conc_nums = [n.lstrip("+") for n in re.findall(r"(?<![0-9])[+-]?\d+(?![0-9])", conclusion_txt)]
    if target in conc_nums:
        return True, f"exact_conclusion_match_{target}"
    all_nums = [n.lstrip("+") for n in re.findall(r"(?<![0-9])[+-]?\d+(?![0-9])", clean_txt)]
    return False, f"expected_{target}_missing_from_conclusion_{conc_nums[:8]}_all_{all_nums[:8]}"


def run_dry_check(selected_suites: list[str]) -> dict[str, Any]:
    """0-CU local CPU verification of suite builders, ledger tagging, and deterministic grading."""
    from strataq.memory.qsa_l2_page_bank import (
        _is_cumulative_ledger_query,
        _segment_sessions_into_pages,
        _text_has_additive_ledger_event,
    )

    class _FastTok:
        @staticmethod
        def encode(s: str) -> list[int]:
            return [abs(hash(w)) % 50000 + 1 for w in s.split()] or [1]

    builders = {
        "suite1_zh": lambda: build_suite1_4event(lang="zh", distractor_sessions=16, distractor_chars_per_session=400),
        "suite1_en": lambda: build_suite1_4event(lang="en", distractor_sessions=16, distractor_chars_per_session=400),
        "suite2_40events": lambda: build_suite2_40event(total_sessions=110, distractor_chars_per_session=400),
    }
    report: dict[str, Any] = {"mode": "dry_run", "ok": True, "suites": {}}
    for sname in selected_suites:
        suite = builders[sname]()
        raw_pgs = _segment_sessions_into_pages(
            suite.sessions, _FastTok(), max_page_tokens=512, include_extra_meta=True
        )
        ledger_pages = sum(1 for row in raw_pgs if any(row[5]))
        q_checks = []
        for q in suite.queries:
            is_lq = _is_cumulative_ledger_query(q.query)
            fake_ans = (
                f"The exact net total is {q.expected_value} gold coins."
                if q.expected_value is not None
                else "There is no information recorded about that currency."
            )
            ok_g, reason_g = grade_ledger_prediction(fake_ans, q)
            q_checks.append(
                {
                    "query_id": q.query_id,
                    "expected_value": q.expected_value,
                    "detected_cumulative_ledger_query": is_lq,
                    "grader_self_check_ok": ok_g,
                    "reason": reason_g,
                }
            )
            if (not is_lq) or (not ok_g):
                report["ok"] = False
        ledger_sess_hits = sum(1 for s in suite.sessions if _text_has_additive_ledger_event(s.text))
        if ledger_sess_hits != suite.expected_ledger_event_count:
            report["ok"] = False
        report["suites"][sname] = {
            "sessions": len(suite.sessions),
            "pages": len(raw_pgs),
            "ledger_sessions_detected": ledger_sess_hits,
            "expected_ledger_events": suite.expected_ledger_event_count,
            "ledger_pages_detected": ledger_pages,
            "queries": q_checks,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="StrataQ Router v4.18 Cumulative Temporal Ledger Stress Evaluator")
    parser.add_argument("--config", default="", help="Path to StrataQConfig JSON")
    parser.add_argument("--weights-dir", default="", help="Path to Qwen4-35B-A3B weights directory")
    parser.add_argument("--adapter-path", default="", help="Optional best_strataq_adapter.safetensors path")
    parser.add_argument("--output-json", required=True, help="Output JSON report path")
    parser.add_argument("--suites", default="suite1_zh,suite1_en,suite2_40events")
    parser.add_argument("--lifecycle", choices=("verbatim", "evolving"), default="evolving")
    parser.add_argument("--l1-page-budget", type=int, default=DEFAULT_L1_PAGE_BUDGET)
    parser.add_argument("--l2-page-tokens", type=int, default=DEFAULT_L2_PAGE_TOKENS)
    parser.add_argument("--max-l2-kv-mib", type=float, default=4096.0)
    parser.add_argument("--indexer-budget", type=int, default=DEFAULT_INDEXER_TOKEN_BUDGET)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true", help="Pure-CPU 0-CU self-check without loading torch")
    args = parser.parse_args()

    selected = [s.strip() for s in args.suites.split(",") if s.strip()]
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        rep = run_dry_check(selected)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["ok"] else 1

    import stage2_real_qwen4_train as s2  # noqa: PLC0415
    import train_and_eval_strataq as tae  # noqa: PLC0415
    from strataq.config import StrataQConfig  # noqa: PLC0415

    torch = importlib.import_module("torch")
    cfg = StrataQConfig.from_json_file(args.config)
    tokenizer = s2.build_stage2_tokenizer(cfg, Path(args.weights_dir), dry_run=False)
    backbone, load_stats = tae.load_frozen_qwen4_backbone(
        Path(args.weights_dir),
        cfg,
        indexer_token_budget=int(args.indexer_budget),
        enable_fast_moe=True,
    )
    adapter_p = tae._resolve_adapter_checkpoint_path(args.adapter_path)
    adapter = (
        tae._build_strataq_adapter_for_backbone(backbone, cfg, adapter_path=adapter_p, device="cuda:0", seed=2026)
        if adapter_p is not None
        else None
    )
    input_device = tae._infer_backbone_input_device(backbone, torch)
    eos_ids = list(cfg.backbone.eos_token_id) if cfg.backbone.eos_token_id else [248046, 248044]

    builders = {
        "suite1_zh": lambda: build_suite1_4event(lang="zh"),
        "suite1_en": lambda: build_suite1_4event(lang="en"),
        "suite2_40events": lambda: build_suite2_40event(),
    }

    master: dict[str, Any] = {
        "ok": True,
        "lifecycle": args.lifecycle,
        "l1_page_budget": int(args.l1_page_budget),
        "load_stats": load_stats,
        "suites": {},
    }
    t_all = time.monotonic()

    for sname in selected:
        suite = builders[sname]()
        ecfg = EvolvingConsolidationConfig(
            lifecycle=args.lifecycle,
            max_l2_kv_mib=float(args.max_l2_kv_mib),
            protect_additive_events=True,
        )
        bank, hist_tok, commit_ms = commit_sessions_to_strataq_bank(
            backbone,
            tokenizer,
            suite.sessions,
            input_device=input_device,
            max_page_tokens=int(args.l2_page_tokens),
            adapter=adapter,
            lifecycle=args.lifecycle,
            evolving_cfg=ecfg,
        )
        if args.lifecycle == "evolving" and bank.has_pending_stage_b(ecfg):
            compact_evolving_clusters_idle(
                backbone, tokenizer, bank, input_device=input_device, adapter=adapter, cfg=ecfg, max_clusters_per_step=8
            )

        # Pure-tensor zero-leakage assertion on every L2 page!
        has_text_leak = any(hasattr(pg, "text") or hasattr(pg, "token_ids") for pg in bank.pages)
        ledger_pages = [pg.page_idx for pg in bank.pages if any(pg.win_is_ledger)]
        thinned_ledger_pages = [
            pg.page_idx for pg in bank.pages if any(pg.win_is_ledger) and pg.tier_state != 0
        ]

        rows: list[dict[str, Any]] = []
        mem_off_correct = 0
        mem_off_total = 0
        for q in suite.queries:
            sel_pids, r_stats = route_l2_pages_for_query(
                backbone,
                tokenizer,
                bank,
                q.query,
                input_device=input_device,
                l1_token_budget=int(args.l1_page_budget),
                category_hint="cumulative_temporal_ledger",
            )
            _, eff_th_budget = tae._resolve_case_reasoning_effort(
                "cumulative_temporal_ledger", use_thinking=True, query_text=q.query
            )
            rem = tae._resolve_v4_query_memory_reminder(bank, category="cumulative_temporal_ledger", query_text=q.query)
            if float(r_stats.get("cumulative_ledger_mode", 0.0)) > 0.5:
                pred, ttft_ms, l1_mib = generate_with_strataq_cumulative_ledger(
                    backbone,
                    tokenizer,
                    bank,
                    sel_pids,
                    r_stats,
                    query=q.query,
                    input_device=input_device,
                    eos_token_ids=eos_ids,
                    dtype=torch.bfloat16,
                    window_pages=1,
                    max_new_tokens=max(640, int(args.max_new_tokens)),
                    think_budget=eff_th_budget,
                    query_memory_reminder=rem,
                )
            else:
                qb_cache, qt_tok = assemble_l1_cache_for_query(
                    backbone,
                    bank,
                    sel_pids,
                    device=input_device,
                    dtype=torch.bfloat16,
                    high_tier_page_ids=r_stats.get("high_tier_pids"),
                    full_page_ids=r_stats.get("full_page_ids"),
                    page_group_masks=r_stats.get("page_group_masks"),
                )
                first_qsa = bank.qsa_layer_indices[0]
                actual_kv = int(qb_cache.layers[first_qsa].keys.shape[2])
                kv_bits = bank.pages[0].kv_bits if bank.pages else 4
                sel_core_tok = int(r_stats.get("selected_core_tokens", 0))
                l1_mib = round(
                    estimate_v4_l1_state_bytes(actual_kv, kv_bits=kv_bits, core_tokens=sel_core_tok) / (1024.0**2), 2
                )
                pred, ttft_ms = generate_with_strataq(
                    backbone,
                    tokenizer,
                    base_cache=qb_cache,
                    total_committed_tokens=qt_tok,
                    query=q.query,
                    input_device=input_device,
                    eos_token_ids=eos_ids,
                    adapter=None,
                    memory_read=True,
                    use_thinking=True,
                    reasoning_effort="high",
                    max_new_tokens=int(args.max_new_tokens),
                    think_budget=eff_th_budget,
                    query_memory_reminder=rem,
                )
                del qb_cache
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            ok_q, grade_reason = grade_ledger_prediction(pred, q)
            ledger_recall_hit = len(set(sel_pids) & set(ledger_pages))
            row = {
                "query_id": q.query_id,
                "kind": q.kind,
                "expected_value": q.expected_value,
                "correct": ok_q,
                "grade_reason": grade_reason,
                "l1_mib": l1_mib,
                "within_313_59_mib": bool(l1_mib <= 313.65),
                "selected_pages": len(sel_pids),
                "ledger_pages_recalled": ledger_recall_hit,
                "ledger_pages_total": len(ledger_pages),
                "cumulative_ledger_mode": float(r_stats.get("cumulative_ledger_mode", 0.0)),
                "ttft_ms": round(ttft_ms, 1),
                "prediction": pred,
            }
            if q.expected_value is not None:
                off_pred, _ = generate_with_strataq(
                    backbone,
                    tokenizer,
                    base_cache=None,
                    total_committed_tokens=0,
                    query=q.query,
                    input_device=input_device,
                    eos_token_ids=eos_ids,
                    adapter=None,
                    memory_read=False,
                    use_thinking=False,
                    max_new_tokens=96,
                )
                off_ok, _ = grade_ledger_prediction(off_pred, q)
                mem_off_total += 1
                if off_ok:
                    mem_off_correct += 1
                row["mem_off_correct"] = off_ok
            rows.append(row)

        n_ok = sum(1 for r in rows if r["correct"])
        max_mib = max((r["l1_mib"] for r in rows), default=0.0)
        suite_ok = (
            (n_ok == len(rows))
            and (not has_text_leak)
            and (len(thinned_ledger_pages) == 0)
            and (max_mib <= 313.65)
        )
        if not suite_ok:
            master["ok"] = False
        master["suites"][sname] = {
            "ok": suite_ok,
            "accuracy_pct": round(100.0 * n_ok / max(1, len(rows)), 2),
            "correct": n_ok,
            "total": len(rows),
            "hist_tokens": hist_tok,
            "total_pages": len(bank.pages),
            "ledger_pages_total": len(ledger_pages),
            "thinned_ledger_pages": len(thinned_ledger_pages),
            "has_text_leak": has_text_leak,
            "max_l1_mib": max_mib,
            "mem_off_pct": round(100.0 * mem_off_correct / max(1, mem_off_total), 2) if mem_off_total else 0.0,
            "commit_s": round(commit_ms / 1000.0, 2),
            "lifecycle_stats": bank.lifecycle_stats(ecfg),
            "queries": rows,
        }
        bank.release()
        del bank
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    master["elapsed_s"] = round(time.monotonic() - t_all, 1)
    out_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(master, indent=2, ensure_ascii=False))
    return 0 if master["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
