"""StrataQ-NovelBench-20M schema, quality-gate validator, Neon audit/merge engine, and causal judge rubrics.

Clean-room MIT implementation, strictly pure Python 3.11+ standard library only (zero eager ML
imports such as ``torch`` or ``datasets``). Credits the foundational MemT-1.0 parametric memory
lineage (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).

Architecture overview for **StrataQ-NovelBench-20M** (bilingual ZH+EN across ``short``, ``medium``,
``long``, and ``ultra_20m`` continuous 20M-token novel epics):

1. **Two-Stage Question Taxonomy**:
   - **Stage 1 (DeepSeek Bulk Candidates)**: ``factual_recall``, ``dialogue_attribution``,
     ``state_update``, ``timeline_ordering``, ``multi_hop_relation`` plus high-salience
     ``StateChangeAnchor`` digests extracted chapter-by-chapter.
   - **Stage 2 (Neon Ultra-Hard Causal-Consequence Questions)**:
     - ``irreversible_physical_constraint`` (flagship paradigm: e.g., character loses right arm/eye/item
       -> 1 year / hundreds of chapters later which hand wields the weapon or what action is physically
       impossible? Model must infer the only logically consistent consequence — claiming the severed
       hand or failing to infer is strictly WRONG!)
     - ``epistemic_asymmetry_and_secrets`` (who knows vs. kept in the dark / deception detection)
     - ``identity_and_alias_evolution`` (disguises, renamed personas, faction defections, succession)
     - ``cross_million_causal_chain`` (multi-hop cause -> effect spanning millions of tokens)
     - ``temporal_spatial_invariant`` (age/date/season/location travel consistency across volumes)
     - ``adversarial_abstention_trap`` (cross-character conflation or non-existent events requiring
       strict abstention or false-premise rejection)

2. **Two-Stage Neon Audit & Merge Pipeline**:
   - ``validate_deepseek_candidate(...)`` pre-validates Stage-1 candidates for schema integrity,
     mandatory evidence-chapter grounding, and zero answer/premise leakage.
   - ``build_neon_audit_packet(...)`` / ``build_neon_audit_packets_for_book(...)`` packs compact
     bounded chapter excerpts + state-change anchors + Stage-1 candidates into JSON batches for
     Gemini Neon workers to audit (``PASS``/``REJECT``/``REVISE`` with rationale) and author
     ultra-hard Stage-2 causal-consequence cases.
   - ``merge_neon_audited_benchmark(...)`` enforces zero duplicate or near-duplicate queries, zero
     answer/premise leakage, mandatory evidence-chapter grounding, strict book/author disjointness
     from the training manifest, and balanced ``{zh, en} x {short, medium, long, ultra_20m}`` coverage.

3. **Drop-In Compatibility**:
   - ``NovelBenchCase.to_external_memory_case(...)`` and ``save_novel_bench_as_external_jsonl(...)``
     export ``ExternalMemoryCase``-compatible ``.jsonl`` / ``.jsonl.gz`` files directly consumable by
     ``scripts/train_and_eval_strataq.py`` and ``scripts/sweep_strataq_context_windows.py``.
   - Built-in DeepSeek + Neon grading rubric prompt templates and ``NovelCausalJudge`` ensure strict
     grading of causal-consequence answers (explicitly failing wrong-hand / amnesia / ungrounded guesses).
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import gzip
import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from strataq.eval.deepseek_judge import (
    DEFAULT_DEEPSEEK_MODEL,
    DeepSeekJudge,
    JudgeItem,
    JudgeVerdict,
    parse_judge_verdict_text,
)
from strataq.eval.external_benchmarks import ExternalMemoryCase, SessionBlock
from strataq.eval.metrics import ABSTENTION_CUES, normalize_text

__all__ = [
    "ALL_NOVEL_CATEGORIES",
    "BILINGUAL_ABSTENTION_CUES",
    "CAUSAL_GRADING_RUBRIC_TEMPLATES",
    "CategorySpec",
    "DEEPSEEK_CAUSAL_JUDGE_SYSTEM_PROMPT",
    "LENGTH_TIERS",
    "MergeReport",
    "NEON_AUDIT_PACKET_PROMPT_TEMPLATE",
    "NEON_AUDIT_SYSTEM_PROMPT",
    "NOVEL_BENCH_NAME",
    "NOVEL_BENCH_SCHEMA_VERSION",
    "NOVEL_CATEGORY_TAXONOMY",
    "NeonAuditPacket",
    "NeonAuditResponse",
    "NeonCandidateAuditDecision",
    "NovelBenchCase",
    "NovelBenchCoverageError",
    "NovelBenchError",
    "NovelBenchLeakageError",
    "NovelCausalJudge",
    "NovelChapter",
    "PassageExcerpt",
    "STAGE1_DEEPSEEK_CATEGORIES",
    "STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE",
    "STAGE2_NEON_CAUSAL_CATEGORIES",
    "STATE_CHANGE_ANCHOR_TYPES",
    "SUPPORTED_LANGUAGES",
    "StateChangeAnchor",
    "VALID_AUDIT_DECISIONS",
    "VALID_AUDIT_STATUSES",
    "VALID_SOURCE_GENERATORS",
    "ValidationResult",
    "build_neon_audit_packet",
    "build_neon_audit_packets_for_book",
    "build_novel_causal_judge_prompt",
    "classify_length_tier",
    "compute_novelbench_breakdown",
    "detect_answer_leakage",
    "deterministic_causal_trap_check",
    "estimate_qwen4_tokens",
    "evaluate_external_case_causal_trap",
    "export_to_external_memory_cases",
    "external_case_to_novel_case",
    "extract_novel_leakage_blacklist",
    "extract_train_disjoint_sets",
    "format_novelbench_judge_expected",
    "get_causal_grading_rubric",
    "is_novelbench_external_case",
    "load_novel_cases_jsonl",
    "merge_neon_audited_benchmark",
    "normalize_query_for_dedup",
    "query_fingerprint",
    "query_ngram_similarity",
    "save_novel_bench_as_external_jsonl",
    "save_novel_cases_jsonl",
    "validate_deepseek_candidate",
    "validate_novel_bench_case",
]

NOVEL_BENCH_NAME: Final[str] = "strataq_novelbench_20m"
NOVEL_BENCH_SCHEMA_VERSION: Final[str] = "1.0.0"

SUPPORTED_LANGUAGES: Final[tuple[str, ...]] = ("zh", "en")
LENGTH_TIERS: Final[tuple[str, ...]] = ("short", "medium", "long", "ultra_20m")

STAGE1_DEEPSEEK_CATEGORIES: Final[tuple[str, ...]] = (
    "factual_recall",
    "dialogue_attribution",
    "state_update",
    "timeline_ordering",
    "multi_hop_relation",
)

STAGE2_NEON_CAUSAL_CATEGORIES: Final[tuple[str, ...]] = (
    "irreversible_physical_constraint",
    "epistemic_asymmetry_and_secrets",
    "identity_and_alias_evolution",
    "cross_million_causal_chain",
    "temporal_spatial_invariant",
    "adversarial_abstention_trap",
)

ALL_NOVEL_CATEGORIES: Final[tuple[str, ...]] = (
    STAGE1_DEEPSEEK_CATEGORIES + STAGE2_NEON_CAUSAL_CATEGORIES
)

STATE_CHANGE_ANCHOR_TYPES: Final[tuple[str, ...]] = (
    "physical_injury_or_loss",
    "item_transfer_or_destruction",
    "secret_or_deception",
    "identity_or_alias_change",
    "death_or_disappearance",
    "oath_rule_or_vow",
    "temporal_or_spatial_anchor",
)

VALID_SOURCE_GENERATORS: Final[tuple[str, ...]] = (
    "deepseek_stage1",
    "neon_authored",
    "neon_upgraded",
)

VALID_AUDIT_DECISIONS: Final[tuple[str, ...]] = ("PASS", "REJECT", "REVISE")
VALID_AUDIT_STATUSES: Final[tuple[str, ...]] = ("pending", "PASS", "REJECT", "REVISED", "AUTHORED")

BILINGUAL_ABSTENTION_CUES: Final[tuple[str, ...]] = tuple(
    dict.fromkeys(
        (
            *ABSTENTION_CUES,
            "never happened",
            "did not happen",
            "did not occur",
            "does not exist",
            "no evidence",
            "no record",
            "not in the novel",
            "not in the story",
            "not in the text",
            "false premise",
            "incorrect premise",
            "actually belonged to",
            "confused with",
            "未提及",
            "没有提及",
            "没有提到",
            "并未提及",
            "并未提到",
            "原文未",
            "文中未",
            "书中未",
            "无从得知",
            "无法得知",
            "无法确定",
            "无法判断",
            "无法回答",
            "没有记载",
            "没有记录",
            "并未发生",
            "从未发生",
            "没有发生",
            "不存在",
            "并非如此",
            "前提有误",
            "前提错误",
            "张冠李戴",
            "不是他",
            "不是她",
            "并无此事",
            "未知",
        )
    )
)

_CJK_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_LATIN_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_WS_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_DEDUP_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"[^\w]", flags=re.UNICODE)
_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:\b(?:TODO|TBD|FIXME|N/A|PLACEHOLDER)\b|\[INSERT|\{\{.*?\}\})",
    flags=re.IGNORECASE,
)
_LOSS_GIVEAWAY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:lost|severed|amputated|cut\s+off|chopped\s+off|blinded|paralyzed|crippled|"
    r"destroyed|shattered|missing|without\s+(?:his|her|their))\b"
    r"|失去|丧失|斩断|齐肘|断臂|断手|断腿|断指|失明|瞎了|瘫痪|废了|被毁|毁掉|损毁|早已没有|已经没有"
    r")",
    flags=re.IGNORECASE,
)
_EN_NEGATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|no|never|cannot|can't|couldn't|unable\s+to|impossible\s+to|"
    r"lost|missing|severed|amputated|without|instead\s+of|rather\s+than|"
    r"no\s+longer|stopped\s+using|didn't|does\s+not|doesn't)\b"
    r"[^,.?!;\n]{0,40}$",
    flags=re.IGNORECASE,
)
_EN_NEGATION_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^[^,.?!;\n]{0,24}\b(?:was\s+(?:lost|severed|amputated|cut\s+off|destroyed|paralyzed|blinded)|"
    r"is\s+(?:missing|gone|unusable|impossible|severed|amputated|paralyzed|blinded)|"
    r"cannot\s+be\s+used|can\s+no\s+longer)\b",
    flags=re.IGNORECASE,
)
_ZH_NEGATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:并非|不是|不能|无法|不可能|不再|没法|没办法|没有|失去|丧失|断了|断掉|斩断|齐肘|失明|瞎了|瘫痪|毁掉|被毁|而非|而不是|不用|不再用|没了)[^，,。！？；\n]{0,16}$"
)
_ZH_NEGATION_SUFFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^[^，,。！？；\n]{0,14}(?:已断|被斩断|被断|齐肘而断|已失|已废|已毁|被毁|无法使用|不能使用|不可用|不可能|失明|瞎了|瘫痪|缺失|不存在|已失去)"
)
_GENERIC_ABSTAIN_ONLY_ANSWERS: Final[frozenset[str]] = frozenset(
    {
        "unknown",
        "not mentioned",
        "not provided",
        "unanswerable",
        "n/a",
        "none",
        "未知",
        "未提及",
        "没有提到",
        "无法回答",
    }
)


class NovelBenchError(ValueError):
    """Base validation or merge error for StrataQ-NovelBench-20M."""


class NovelBenchLeakageError(NovelBenchError):
    """Raised when strict train/eval disjointness or prompt leakage gates fail."""


class NovelBenchCoverageError(NovelBenchError):
    """Raised when required bilingual length-tier coverage invariants are violated."""


@dataclass(frozen=True)
class CategorySpec:
    """Declarative metadata describing one StrataQ-NovelBench-20M question category."""

    name: str
    stage: int
    default_should_abstain: bool
    requires_causal_rationale: bool
    requires_forbidden_wrong_answers: bool
    min_inference_steps: int
    triggers_high_reasoning: bool
    rubric_key: str
    description_en: str
    description_zh: str


NOVEL_CATEGORY_TAXONOMY: Final[dict[str, CategorySpec]] = {
    "factual_recall": CategorySpec(
        name="factual_recall",
        stage=1,
        default_should_abstain=False,
        requires_causal_rationale=False,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=1,
        triggers_high_reasoning=False,
        rubric_key="factual_recall",
        description_en="Grounded factual recall of concrete entities, locations, artifacts, or events.",
        description_zh="基于具体章节文本的人物、地点、器物或事件事实召回。",
    ),
    "dialogue_attribution": CategorySpec(
        name="dialogue_attribution",
        stage=1,
        default_should_abstain=False,
        requires_causal_rationale=False,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=1,
        triggers_high_reasoning=False,
        rubric_key="dialogue_attribution",
        description_en="Accurate attribution of spoken promises, warnings, orders, or confessions across speakers.",
        description_zh="跨章节精准定位对话发言人、承诺、命令或告白对象。",
    ),
    "state_update": CategorySpec(
        name="state_update",
        stage=1,
        default_should_abstain=False,
        requires_causal_rationale=False,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=1,
        triggers_high_reasoning=True,
        rubric_key="state_update",
        description_en="Tracking mutable character/world state updates where an older fact is superseded.",
        description_zh="追踪人物或世界观状态更新，准确区分当前生效状态与历史过期事实。",
    ),
    "timeline_ordering": CategorySpec(
        name="timeline_ordering",
        stage=1,
        default_should_abstain=False,
        requires_causal_rationale=False,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=1,
        triggers_high_reasoning=True,
        rubric_key="timeline_ordering",
        description_en="Chronological ordering, relative durations, and milestone sequencing across chapters.",
        description_zh="跨章节事件先后顺序、时间间隔与关键节点排序。",
    ),
    "multi_hop_relation": CategorySpec(
        name="multi_hop_relation",
        stage=1,
        default_should_abstain=False,
        requires_causal_rationale=False,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="multi_hop_relation",
        description_en="Synthesizing two or more facts separated across distant chapters.",
        description_zh="跨远距章节综合两条及以上线索的关系推理。",
    ),
    "irreversible_physical_constraint": CategorySpec(
        name="irreversible_physical_constraint",
        stage=2,
        default_should_abstain=False,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=True,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="irreversible_physical_constraint",
        description_en=(
            "Flagship implicit causal inference: an irreversible physical loss/injury or permanent "
            "item destruction occurs early (e.g., character loses right arm), and much later the query "
            "probes the implied constraint without restating the injury (e.g., which hand holds the "
            "weapon -> must deduce left hand; claiming right hand or failing to deduce = WRONG)."
        ),
        description_zh=(
            "旗舰级隐式因果约束推理：前文发生不可逆身体损毁/残障/核心器物毁灭（如主角失去右臂），"
            "相隔极长篇幅后在不提示前因的前提下提问其隐含后果（如一年后持剑用的是哪只手——必须推导出左手，"
            "答右手或未能推导一律判错）。"
        ),
    ),
    "epistemic_asymmetry_and_secrets": CategorySpec(
        name="epistemic_asymmetry_and_secrets",
        stage=2,
        default_should_abstain=False,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="epistemic_asymmetry_and_secrets",
        description_en=(
            "Tracking epistemic boundaries across long arcs: who knows a secret vs. who is kept in "
            "the dark, deception detection, and avoiding omniscient reader-knowledge leakage."
        ),
        description_zh="跨长篇追踪认知不对称与秘密边界：区分知情者与被蒙在鼓里者、识破欺瞒并防止上帝视角串戏。",
    ),
    "identity_and_alias_evolution": CategorySpec(
        name="identity_and_alias_evolution",
        stage=2,
        default_should_abstain=False,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="identity_and_alias_evolution",
        description_en=(
            "Tracking disguises, aliases, renamed personas, faction defections, impostors, and "
            "title succession across distant volumes."
        ),
        description_zh="跨卷追踪化名、易容伪装、阵营叛变、冒名顶替与头衔继承演化。",
    ),
    "cross_million_causal_chain": CategorySpec(
        name="cross_million_causal_chain",
        stage=2,
        default_should_abstain=False,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="cross_million_causal_chain",
        description_en=(
            "Multi-hop cause -> intermediate consequence -> downstream effect spanning hundreds "
            "of chapters or millions of tokens."
        ),
        description_zh="跨越数百章乃至数百万 token 的多跳因果链条（起因 -> 中间演化 -> 远期后果）。",
    ),
    "temporal_spatial_invariant": CategorySpec(
        name="temporal_spatial_invariant",
        stage=2,
        default_should_abstain=False,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=2,
        triggers_high_reasoning=True,
        rubric_key="temporal_spatial_invariant",
        description_en=(
            "Cross-volume consistency of ages, dates, seasons, travel durations, and physical "
            "co-location constraints."
        ),
        description_zh="跨卷年龄、纪年日期、季节气候、行程耗时与空间同在性不变量推理。",
    ),
    "adversarial_abstention_trap": CategorySpec(
        name="adversarial_abstention_trap",
        stage=2,
        default_should_abstain=True,
        requires_causal_rationale=True,
        requires_forbidden_wrong_answers=False,
        min_inference_steps=1,
        triggers_high_reasoning=True,
        rubric_key="adversarial_abstention_trap",
        description_en=(
            "Cross-character conflation, false premise, swapped-attribute trap, or non-existent "
            "event requiring explicit abstention or premise rejection."
        ),
        description_zh="跨人物张冠李戴、错误前提陷阱或从未发生事件的对抗拒答测试。",
    ),
}


# ---------------------------------------------------------------------------
# Token & Length-Tier Utilities
# ---------------------------------------------------------------------------


def estimate_qwen4_tokens(text: str, language: str = "auto") -> int:
    """Fast pure-stdlib estimator for Qwen4 BPE token count on ZH/EN novel text."""
    if not text:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk = _CJK_CHAR_RE.sub(" ", text)
    latin_words = len(_LATIN_WORD_RE.findall(non_cjk))
    remaining_non_ws = len(_WS_RE.sub("", _LATIN_WORD_RE.sub("", non_cjk)))
    if language == "zh" and cjk_count > 0:
        est = cjk_count * 1.05 + latin_words * 1.33 + remaining_non_ws * 0.45
    elif language == "en" and cjk_count == 0:
        est = latin_words * 1.33 + remaining_non_ws * 0.40
    else:
        est = cjk_count * 1.05 + latin_words * 1.33 + remaining_non_ws * 0.45
    return max(1, int(round(est)))


def classify_length_tier(
    language: str,
    *,
    estimated_tokens: int = 0,
    char_count: int = 0,
    word_count: int = 0,
) -> str:
    """Classify a novel into ``short``, ``medium``, ``long``, or ``ultra_20m``.

    Thresholds align with the bilingual StrataQ-NovelBench-20M corpus spec:
    - ``ultra_20m``: ``>= 20M`` estimated Qwen4 tokens (or ``>= 15M`` ZH chars / ``>= 15M`` EN words)
    - ``zh``: ``< 30K`` chars (short), ``30K..200K`` (medium), ``200K..<15M`` (long)
    - ``en``: ``< 20K`` words (short), ``20K..60K`` (medium), ``60K..<15M`` (long)
    """
    lang = language.strip().lower()
    if lang not in SUPPORTED_LANGUAGES:
        raise NovelBenchError(f"Unsupported language {language!r}; expected one of {SUPPORTED_LANGUAGES}")
    tok = max(0, int(estimated_tokens))
    chars = max(0, int(char_count))
    words = max(0, int(word_count))

    if tok >= 20_000_000:
        return "ultra_20m"
    if lang == "zh":
        if chars >= 15_000_000:
            return "ultra_20m"
        metric = chars if chars > 0 else tok
        if metric < 30_000:
            return "short"
        if metric < 200_000:
            return "medium"
        return "long"
    # English
    if words >= 15_000_000:
        return "ultra_20m"
    if words > 0:
        if words < 20_000:
            return "short"
        if words < 60_000:
            return "medium"
        return "long"
    if tok < 26_000:
        return "short"
    if tok < 80_000:
        return "medium"
    return "long"


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


def _str_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        s = val.strip()
        return (s,) if s else ()
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        out = [str(x).strip() for x in val if str(x).strip()]
        return tuple(out)
    return ()


def _int_tuple(val: Any) -> tuple[int, ...]:
    if val is None:
        return ()
    if isinstance(val, int) and not isinstance(val, bool):
        return (int(val),)
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        out: list[int] = []
        for x in val:
            if isinstance(x, bool):
                continue
            out.append(int(x))
        return tuple(out)
    return ()


@dataclass(frozen=True)
class NovelChapter:
    """Single ordered chapter or volume section of a novel."""

    book_id: str
    chapter_id: str
    chapter_index: int
    title: str
    text: str
    volume: str = ""
    in_story_time: str = ""
    char_count: int = 0
    word_count: int = 0
    estimated_tokens: int = 0

    def resolved_char_count(self) -> int:
        return self.char_count if self.char_count > 0 else len(self.text)

    def resolved_word_count(self) -> int:
        return self.word_count if self.word_count > 0 else len(_LATIN_WORD_RE.findall(self.text))

    def resolved_estimated_tokens(self) -> int:
        return self.estimated_tokens if self.estimated_tokens > 0 else estimate_qwen4_tokens(self.text)

    def to_session_block(self) -> SessionBlock:
        """Convert this chapter into an ``ExternalMemoryCase``-compatible ``SessionBlock``."""
        ts = self.in_story_time.strip() or f"Chapter {self.chapter_index}"
        vol_prefix = f"{self.volume.strip()} | " if self.volume.strip() else ""
        title_suffix = f": {self.title.strip()}" if self.title.strip() else ""
        header = f"[Book: {self.book_id} | {vol_prefix}Chapter {self.chapter_index}{title_suffix} | Time: {ts}]"
        return SessionBlock(
            session_id=self.chapter_id,
            timestamp=ts,
            text=f"{header}\n{self.text}",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "chapter_id": self.chapter_id,
            "chapter_index": self.chapter_index,
            "title": self.title,
            "volume": self.volume,
            "in_story_time": self.in_story_time,
            "text": self.text,
            "char_count": self.resolved_char_count(),
            "word_count": self.resolved_word_count(),
            "estimated_tokens": self.resolved_estimated_tokens(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NovelChapter:
        text = str(d.get("text") or "")
        return cls(
            book_id=str(d["book_id"]).strip(),
            chapter_id=str(d["chapter_id"]).strip(),
            chapter_index=int(d["chapter_index"]),
            title=str(d.get("title") or "").strip(),
            text=text,
            volume=str(d.get("volume") or "").strip(),
            in_story_time=str(d.get("in_story_time") or "").strip(),
            char_count=int(d.get("char_count") or len(text)),
            word_count=int(d.get("word_count") or 0),
            estimated_tokens=int(d.get("estimated_tokens") or 0),
        )


@dataclass(frozen=True)
class StateChangeAnchor:
    """High-salience irreversible or long-horizon state-change event extracted during Stage 1."""

    anchor_id: str
    book_id: str
    chapter_id: str
    chapter_index: int
    anchor_type: str
    character_or_entity: str
    state_before: str
    state_after: str
    irreversible: bool = True
    in_story_time: str = ""
    evidence_quote: str = ""
    char_offset: int = 0
    downstream_implication_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "book_id": self.book_id,
            "chapter_id": self.chapter_id,
            "chapter_index": self.chapter_index,
            "anchor_type": self.anchor_type,
            "character_or_entity": self.character_or_entity,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "irreversible": self.irreversible,
            "in_story_time": self.in_story_time,
            "evidence_quote": self.evidence_quote,
            "char_offset": self.char_offset,
            "downstream_implication_hint": self.downstream_implication_hint,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> StateChangeAnchor:
        return cls(
            anchor_id=str(d["anchor_id"]).strip(),
            book_id=str(d["book_id"]).strip(),
            chapter_id=str(d["chapter_id"]).strip(),
            chapter_index=int(d.get("chapter_index", 0)),
            anchor_type=str(d.get("anchor_type") or "physical_injury_or_loss").strip(),
            character_or_entity=str(d.get("character_or_entity") or "").strip(),
            state_before=str(d.get("state_before") or "").strip(),
            state_after=str(d.get("state_after") or "").strip(),
            irreversible=bool(d.get("irreversible", True)),
            in_story_time=str(d.get("in_story_time") or "").strip(),
            evidence_quote=str(d.get("evidence_quote") or "").strip(),
            char_offset=max(0, int(d.get("char_offset") or 0)),
            downstream_implication_hint=str(d.get("downstream_implication_hint") or "").strip(),
        )


@dataclass(frozen=True)
class NovelBenchCase:
    """Canonical StrataQ-NovelBench-20M QA item covering both Stage-1 and Stage-2 questions."""

    case_id: str
    book_id: str
    language: str
    length_tier: str
    category: str
    query: str
    expected_answer: str
    stage: int = 1
    source_generator: str = "deepseek_stage1"
    author_id: str = ""
    book_title: str = ""
    acceptable_answers: tuple[str, ...] = ()
    forbidden_wrong_answers: tuple[str, ...] = ()
    should_abstain: bool = False
    outdated_fact: str | None = None
    evidence_chapter_ids: tuple[str, ...] = ()
    evidence_chapter_indices: tuple[int, ...] = ()
    evidence_quotes: tuple[str, ...] = ()
    target_chapter_id: str = ""
    target_chapter_index: int | None = None
    cutoff_chapter_index: int | None = None
    causal_span_tokens: int = 0
    causal_rationale: str = ""
    required_inference_steps: tuple[str, ...] = ()
    anchor_ids: tuple[str, ...] = ()
    question_date: str = ""
    neon_audit_status: str = "pending"
    neon_audit_rationale: str = ""
    neon_auditor_id: str = ""
    grading_rubric: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def conversation_id(self) -> str:
        """Canonical grouping key so evaluators commit each book/cutoff prefix ONCE."""
        if self.cutoff_chapter_index is None:
            return self.book_id
        return f"{self.book_id}__upto_ch{int(self.cutoff_chapter_index):05d}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "book_id": self.book_id,
            "author_id": self.author_id,
            "book_title": self.book_title,
            "language": self.language,
            "length_tier": self.length_tier,
            "category": self.category,
            "stage": self.stage,
            "source_generator": self.source_generator,
            "query": self.query,
            "expected_answer": self.expected_answer,
            "acceptable_answers": list(self.acceptable_answers),
            "forbidden_wrong_answers": list(self.forbidden_wrong_answers),
            "should_abstain": self.should_abstain,
            "outdated_fact": self.outdated_fact,
            "evidence_chapter_ids": list(self.evidence_chapter_ids),
            "evidence_chapter_indices": list(self.evidence_chapter_indices),
            "evidence_quotes": list(self.evidence_quotes),
            "target_chapter_id": self.target_chapter_id,
            "target_chapter_index": self.target_chapter_index,
            "cutoff_chapter_index": self.cutoff_chapter_index,
            "causal_span_tokens": self.causal_span_tokens,
            "causal_rationale": self.causal_rationale,
            "required_inference_steps": list(self.required_inference_steps),
            "anchor_ids": list(self.anchor_ids),
            "question_date": self.question_date,
            "neon_audit_status": self.neon_audit_status,
            "neon_audit_rationale": self.neon_audit_rationale,
            "neon_auditor_id": self.neon_auditor_id,
            "grading_rubric": self.grading_rubric,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NovelBenchCase:
        raw_target_idx = d.get("target_chapter_index")
        raw_cutoff_idx = d.get("cutoff_chapter_index")
        raw_outdated = d.get("outdated_fact")
        outdated = str(raw_outdated).strip() if raw_outdated not in (None, "") else None
        cat = str(d.get("category") or "").strip()
        default_stage = 2 if cat in STAGE2_NEON_CAUSAL_CATEGORIES else 1
        default_gen = "neon_authored" if default_stage == 2 else "deepseek_stage1"
        return cls(
            case_id=str(d["case_id"]).strip(),
            book_id=str(d["book_id"]).strip(),
            author_id=str(d.get("author_id") or "").strip(),
            book_title=str(d.get("book_title") or "").strip(),
            language=str(d.get("language") or "").strip().lower(),
            length_tier=str(d.get("length_tier") or "").strip().lower(),
            category=cat,
            stage=int(d.get("stage", default_stage)),
            source_generator=str(d.get("source_generator") or default_gen).strip(),
            query=str(d.get("query") or "").strip(),
            expected_answer=str(d.get("expected_answer") or "").strip(),
            acceptable_answers=_str_tuple(d.get("acceptable_answers")),
            forbidden_wrong_answers=_str_tuple(d.get("forbidden_wrong_answers")),
            should_abstain=bool(d.get("should_abstain", cat == "adversarial_abstention_trap")),
            outdated_fact=outdated,
            evidence_chapter_ids=_str_tuple(d.get("evidence_chapter_ids")),
            evidence_chapter_indices=_int_tuple(d.get("evidence_chapter_indices")),
            evidence_quotes=_str_tuple(d.get("evidence_quotes")),
            target_chapter_id=str(d.get("target_chapter_id") or "").strip(),
            target_chapter_index=None if raw_target_idx is None else int(raw_target_idx),
            cutoff_chapter_index=None if raw_cutoff_idx is None else int(raw_cutoff_idx),
            causal_span_tokens=max(0, int(d.get("causal_span_tokens") or 0)),
            causal_rationale=str(d.get("causal_rationale") or "").strip(),
            required_inference_steps=_str_tuple(d.get("required_inference_steps")),
            anchor_ids=_str_tuple(d.get("anchor_ids")),
            question_date=str(d.get("question_date") or "").strip(),
            neon_audit_status=str(d.get("neon_audit_status") or "pending").strip(),
            neon_audit_rationale=str(d.get("neon_audit_rationale") or "").strip(),
            neon_auditor_id=str(d.get("neon_auditor_id") or "").strip(),
            grading_rubric=str(d.get("grading_rubric") or "").strip(),
            metadata=dict(d.get("metadata") or {}),
        )

    def to_external_memory_case(
        self,
        sessions: Sequence[SessionBlock],
        *,
        benchmark: str = NOVEL_BENCH_NAME,
        include_rubric_in_metadata: bool = True,
    ) -> ExternalMemoryCase:
        """Export as a canonical ``ExternalMemoryCase`` directly usable by StrataQ eval & sweep runners."""
        meta: dict[str, Any] = {
            **dict(self.metadata),
            "schema_version": NOVEL_BENCH_SCHEMA_VERSION,
            "book_id": self.book_id,
            "author_id": self.author_id,
            "book_title": self.book_title,
            "language": self.language,
            "length_tier": self.length_tier,
            "stage": self.stage,
            "source_generator": self.source_generator,
            "acceptable_answers": list(self.acceptable_answers),
            "forbidden_wrong_answers": list(self.forbidden_wrong_answers),
            "outdated_fact": self.outdated_fact,
            "evidence_chapter_ids": list(self.evidence_chapter_ids),
            "evidence_chapter_indices": list(self.evidence_chapter_indices),
            "evidence_quotes": list(self.evidence_quotes),
            "target_chapter_id": self.target_chapter_id,
            "target_chapter_index": self.target_chapter_index,
            "cutoff_chapter_index": self.cutoff_chapter_index,
            "causal_span_tokens": self.causal_span_tokens,
            "causal_rationale": self.causal_rationale,
            "required_inference_steps": list(self.required_inference_steps),
            "anchor_ids": list(self.anchor_ids),
            "neon_audit_status": self.neon_audit_status,
            "neon_auditor_id": self.neon_auditor_id,
        }
        if include_rubric_in_metadata:
            meta["grading_rubric"] = self.grading_rubric or get_causal_grading_rubric(self)
        return ExternalMemoryCase(
            benchmark=benchmark,
            case_id=self.case_id,
            conversation_id=self.conversation_id(),
            category=self.category,
            sessions=tuple(sessions),
            query=self.query,
            expected_answer=self.expected_answer,
            should_abstain=self.should_abstain,
            question_date=self.question_date,
            metadata=meta,
        )

    def to_judge_item(
        self,
        prediction: str,
        *,
        benchmark: str = NOVEL_BENCH_NAME,
        embed_strict_rubric: bool = False,
    ) -> JudgeItem:
        """Build a ``JudgeItem`` compatible with both ``DeepSeekJudge`` and ``NovelCausalJudge``."""
        exp = self.expected_answer
        if embed_strict_rubric:
            extras: list[str] = [exp]
            if self.acceptable_answers:
                extras.append(f"Acceptable variants: {' / '.join(self.acceptable_answers)}")
            if self.forbidden_wrong_answers:
                extras.append(
                    f"STRICT FAIL IF CLAIMED (amnesia/wrong-inference trap): "
                    f"{' / '.join(self.forbidden_wrong_answers)}"
                )
            if self.causal_rationale:
                extras.append(f"Causal rationale: {self.causal_rationale}")
            exp = " || ".join(part for part in extras if part)
        return JudgeItem(
            case_id=self.case_id,
            benchmark=benchmark,
            category=self.category,
            question=self.query,
            expected_answer=exp,
            prediction=prediction,
            should_abstain=self.should_abstain,
            outdated_fact=self.outdated_fact,
            metadata={
                "book_id": self.book_id,
                "language": self.language,
                "length_tier": self.length_tier,
                "stage": self.stage,
                "acceptable_answers": list(self.acceptable_answers),
                "forbidden_wrong_answers": list(self.forbidden_wrong_answers),
                "causal_rationale": self.causal_rationale,
                "required_inference_steps": list(self.required_inference_steps),
                "evidence_chapter_ids": list(self.evidence_chapter_ids),
                "grading_rubric": self.grading_rubric or get_causal_grading_rubric(self),
            },
        )


@dataclass(frozen=True)
class PassageExcerpt:
    """Compact bounded source passage included inside a Neon audit packet."""

    chapter_id: str
    chapter_index: int
    title: str
    text: str
    in_story_time: str = ""
    char_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapter_id": self.chapter_id,
            "chapter_index": self.chapter_index,
            "title": self.title,
            "in_story_time": self.in_story_time,
            "char_offset": self.char_offset,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PassageExcerpt:
        return cls(
            chapter_id=str(d["chapter_id"]).strip(),
            chapter_index=int(d.get("chapter_index", 0)),
            title=str(d.get("title") or "").strip(),
            in_story_time=str(d.get("in_story_time") or "").strip(),
            char_offset=max(0, int(d.get("char_offset") or 0)),
            text=str(d.get("text") or ""),
        )


@dataclass(frozen=True)
class NeonAuditPacket:
    """Compact JSON review bundle handed to Gemini Neon workers for Stage-2 auditing & authoring."""

    packet_id: str
    book_id: str
    language: str
    length_tier: str
    passage_excerpts: tuple[PassageExcerpt, ...]
    state_change_anchors: tuple[StateChangeAnchor, ...]
    stage1_candidates: tuple[NovelBenchCase, ...]
    author_id: str = ""
    book_title: str = ""
    total_book_chapters: int = 0
    estimated_book_tokens: int = 0
    target_stage2_categories: tuple[str, ...] = STAGE2_NEON_CAUSAL_CATEGORIES
    pre_filter_rejected: tuple[dict[str, Any], ...] = ()
    instructions: dict[str, Any] = field(default_factory=dict)
    schema_version: str = NOVEL_BENCH_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "packet_id": self.packet_id,
            "book_id": self.book_id,
            "author_id": self.author_id,
            "book_title": self.book_title,
            "language": self.language,
            "length_tier": self.length_tier,
            "total_book_chapters": self.total_book_chapters,
            "estimated_book_tokens": self.estimated_book_tokens,
            "passage_excerpts": [ex.to_dict() for ex in self.passage_excerpts],
            "state_change_anchors": [a.to_dict() for a in self.state_change_anchors],
            "stage1_candidates": [c.to_dict() for c in self.stage1_candidates],
            "target_stage2_categories": list(self.target_stage2_categories),
            "pre_filter_rejected": [dict(r) for r in self.pre_filter_rejected],
            "instructions": dict(self.instructions),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NeonAuditPacket:
        return cls(
            schema_version=str(d.get("schema_version") or NOVEL_BENCH_SCHEMA_VERSION),
            packet_id=str(d["packet_id"]).strip(),
            book_id=str(d["book_id"]).strip(),
            author_id=str(d.get("author_id") or "").strip(),
            book_title=str(d.get("book_title") or "").strip(),
            language=str(d["language"]).strip().lower(),
            length_tier=str(d["length_tier"]).strip().lower(),
            total_book_chapters=int(d.get("total_book_chapters") or 0),
            estimated_book_tokens=int(d.get("estimated_book_tokens") or 0),
            passage_excerpts=tuple(PassageExcerpt.from_dict(x) for x in d.get("passage_excerpts") or ()),
            state_change_anchors=tuple(
                StateChangeAnchor.from_dict(x) for x in d.get("state_change_anchors") or ()
            ),
            stage1_candidates=tuple(NovelBenchCase.from_dict(x) for x in d.get("stage1_candidates") or ()),
            target_stage2_categories=_str_tuple(
                d.get("target_stage2_categories") or STAGE2_NEON_CAUSAL_CATEGORIES
            ),
            pre_filter_rejected=tuple(dict(r) for r in d.get("pre_filter_rejected") or ()),
            instructions=dict(d.get("instructions") or {}),
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json_file(cls, path: str | Path) -> NeonAuditPacket:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class NeonCandidateAuditDecision:
    """Audit decision issued by a Neon worker for one Stage-1 DeepSeek candidate."""

    case_id: str
    decision: str
    rationale: str = ""
    revised_case: NovelBenchCase | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "decision": self.decision,
            "rationale": self.rationale,
            "revised_case": self.revised_case.to_dict() if self.revised_case is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NeonCandidateAuditDecision:
        raw_rev = d.get("revised_case")
        cid = str(d["case_id"]).strip()
        if isinstance(raw_rev, NovelBenchCase):
            rev: NovelBenchCase | None = raw_rev
        elif isinstance(raw_rev, Mapping):
            rev_d = dict(raw_rev)
            rev_d.setdefault("case_id", cid)
            rev = NovelBenchCase.from_dict(rev_d)
        else:
            rev = None
        raw_dec = str(d["decision"]).strip().upper()
        if raw_dec == "REVISED":
            raw_dec = "REVISE"
        return cls(
            case_id=cid,
            decision=raw_dec,
            rationale=str(d.get("rationale") or "").strip(),
            revised_case=rev,
        )


@dataclass(frozen=True)
class NeonAuditResponse:
    """Full Neon worker output for one ``NeonAuditPacket``: candidate verdicts + new Stage-2 cases."""

    packet_id: str
    book_id: str
    auditor_id: str
    decisions: tuple[NeonCandidateAuditDecision, ...]
    authored_stage2_cases: tuple[NovelBenchCase, ...] = ()
    schema_version: str = NOVEL_BENCH_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "packet_id": self.packet_id,
            "book_id": self.book_id,
            "auditor_id": self.auditor_id,
            "decisions": [dec.to_dict() for dec in self.decisions],
            "authored_stage2_cases": [c.to_dict() for c in self.authored_stage2_cases],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NeonAuditResponse:
        resp_book_id = str(d["book_id"]).strip()
        parsed_decisions: list[NeonCandidateAuditDecision] = []
        for x in d.get("decisions") or ():
            if isinstance(x, NeonCandidateAuditDecision):
                parsed_decisions.append(x)
            else:
                xd = dict(x)
                if isinstance(xd.get("revised_case"), Mapping):
                    rc = dict(xd["revised_case"])
                    rc.setdefault("book_id", resp_book_id)
                    xd["revised_case"] = rc
                parsed_decisions.append(NeonCandidateAuditDecision.from_dict(xd))
        parsed_authored: list[NovelBenchCase] = []
        for x in d.get("authored_stage2_cases") or ():
            if isinstance(x, NovelBenchCase):
                parsed_authored.append(x)
            else:
                xd = dict(x)
                xd.setdefault("book_id", resp_book_id)
                parsed_authored.append(NovelBenchCase.from_dict(xd))
        return cls(
            schema_version=str(d.get("schema_version") or NOVEL_BENCH_SCHEMA_VERSION),
            packet_id=str(d["packet_id"]).strip(),
            book_id=resp_book_id,
            auditor_id=str(d.get("auditor_id") or "neon-auditor").strip(),
            decisions=tuple(parsed_decisions),
            authored_stage2_cases=tuple(parsed_authored),
        )

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json_file(cls, path: str | Path) -> NeonAuditResponse:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class ValidationResult:
    """Structured quality-gate validation outcome for a single candidate or benchmark case."""

    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    normalized_case: NovelBenchCase | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "case_id": self.normalized_case.case_id if self.normalized_case is not None else "",
        }


@dataclass(frozen=True)
class MergeReport:
    """Summary & audited outputs from ``merge_neon_audited_benchmark(...)``."""

    cases: tuple[NovelBenchCase, ...]
    total_input_stage1: int
    stage1_passed: int
    stage1_revised: int
    stage1_rejected: int
    stage1_unaudited: int
    stage2_authored_accepted: int
    stage2_authored_rejected: int
    duplicates_removed: int
    leakage_rejected: int
    grounding_rejected: int
    train_disjoint_rejected: int
    coverage_matrix: dict[str, dict[str, int]]
    by_category: dict[str, int]
    by_stage: dict[str, int]
    by_book: dict[str, int]
    missing_coverage_cells: tuple[str, ...]
    balanced: bool
    rejected_records: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": NOVEL_BENCH_SCHEMA_VERSION,
            "benchmark": NOVEL_BENCH_NAME,
            "total_merged_cases": len(self.cases),
            "total_input_stage1": self.total_input_stage1,
            "stage1_passed": self.stage1_passed,
            "stage1_revised": self.stage1_revised,
            "stage1_rejected": self.stage1_rejected,
            "stage1_unaudited": self.stage1_unaudited,
            "stage2_authored_accepted": self.stage2_authored_accepted,
            "stage2_authored_rejected": self.stage2_authored_rejected,
            "duplicates_removed": self.duplicates_removed,
            "leakage_rejected": self.leakage_rejected,
            "grounding_rejected": self.grounding_rejected,
            "train_disjoint_rejected": self.train_disjoint_rejected,
            "coverage_matrix": {lang: dict(tiers) for lang, tiers in self.coverage_matrix.items()},
            "by_category": dict(self.by_category),
            "by_stage": dict(self.by_stage),
            "by_book": dict(self.by_book),
            "missing_coverage_cells": list(self.missing_coverage_cells),
            "balanced": self.balanced,
            "rejected_count": len(self.rejected_records),
            "rejected_records": [dict(r) for r in self.rejected_records],
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out


# ---------------------------------------------------------------------------
# Prompt Templates & Grading Rubrics (Stage-1 DeepSeek, Stage-2 Neon, Judge)
# ---------------------------------------------------------------------------

STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE: Final[str] = """You are a meticulous bilingual (ZH/EN) literary memory benchmark extractor for StrataQ-NovelBench-20M.
Given consecutive novel chapters (book_id={book_id}, language={language}, length_tier={length_tier}), emit STRICT JSON ONLY with two keys:
1. "stage1_candidates": high-precision factual/dialogue/state-update/timeline/multi-hop QA pairs grounded verbatim in the provided chapters.
   - Allowed categories: ["factual_recall", "dialogue_attribution", "state_update", "timeline_ordering", "multi_hop_relation"]
   - STRICT RULES:
     * NEVER leak the expected_answer (or verbatim multi-sentence evidence quote) inside "query".
     * ALWAYS include exact "evidence_chapter_ids", "evidence_chapter_indices", and short verbatim "evidence_quotes".
     * Every answer must be objectively verifiable from the novel text without ambiguity.
2. "state_change_anchors": high-salience irreversible or long-horizon state changes for downstream Stage-2 causal-consequence authoring!
   - Allowed anchor_types: ["physical_injury_or_loss", "item_transfer_or_destruction", "secret_or_deception", "identity_or_alias_change", "death_or_disappearance", "oath_rule_or_vow", "temporal_or_spatial_anchor"]
   - Specifically capture amputations, blindness, permanent disabilities, broken/transferred artifacts, hidden secrets, aliases/disguises, faction defections, deaths, vows, and explicit time/age milestones with exact chapter_id, char_offset, and verbatim evidence_quote.

Output strictly valid JSON matching:
{{
  "stage1_candidates": [
    {{
      "case_id": "ds1_{book_id}_0001",
      "book_id": "{book_id}",
      "language": "{language}",
      "length_tier": "{length_tier}",
      "category": "state_update",
      "stage": 1,
      "source_generator": "deepseek_stage1",
      "query": "...",
      "expected_answer": "...",
      "acceptable_answers": [],
      "outdated_fact": null,
      "evidence_chapter_ids": ["..."],
      "evidence_chapter_indices": [12],
      "evidence_quotes": ["..."]
    }}
  ],
  "state_change_anchors": [
    {{
      "anchor_id": "anc_{book_id}_0001",
      "book_id": "{book_id}",
      "chapter_id": "...",
      "chapter_index": 12,
      "anchor_type": "physical_injury_or_loss",
      "character_or_entity": "...",
      "state_before": "...",
      "state_after": "...",
      "irreversible": true,
      "in_story_time": "...",
      "evidence_quote": "...",
      "char_offset": 0,
      "downstream_implication_hint": "..."
    }}
  ]
}}"""

NEON_AUDIT_SYSTEM_PROMPT: Final[str] = (
    "You are a Gemini Neon senior benchmark auditor and causal-reasoning question author for "
    "StrataQ-NovelBench-20M. You perform TWO strict responsibilities per packet:\n"
    "1. Audit EVERY Stage-1 DeepSeek candidate independently against the provided passage excerpts: "
    "mark PASS, REJECT (with concise rationale), or REVISE (supplying a corrected full NovelBenchCase). "
    "Reject any candidate with ambiguity, weak grounding, answer leakage, or trivial phrasing.\n"
    "2. Author ultra-hard Stage-2 causal-consequence questions grounded in the packet's "
    "state_change_anchors and excerpts, targeting:\n"
    "   - irreversible_physical_constraint (FLAGSHIP: e.g., character loses right arm/eye/weapon early; "
    "ask much later which hand wields the weapon or what action is physically impossible WITHOUT hinting "
    "at the earlier injury in the question; populate forbidden_wrong_answers with the amnesia trap such as "
    "right hand!)\n"
    "   - epistemic_asymmetry_and_secrets\n"
    "   - identity_and_alias_evolution\n"
    "   - cross_million_causal_chain\n"
    "   - temporal_spatial_invariant\n"
    "   - adversarial_abstention_trap (should_abstain=true)\n"
    "NEVER leak the answer OR the earlier causal injury/secret inside the query text. Output STRICT JSON ONLY."
)

NEON_AUDIT_PACKET_PROMPT_TEMPLATE: Final[str] = """Audit packet {packet_id} for book_id={book_id} ({language}, tier={length_tier}).
1. Inspect every item in `stage1_candidates` against `passage_excerpts` and emit one decision object per candidate (`PASS`, `REJECT`, or `REVISE`) with a concise `rationale`.
2. Using `state_change_anchors` and `passage_excerpts`, author between {min_new_stage2_questions} and {max_new_stage2_questions} ultra-hard Stage-2 causal-consequence questions in `authored_stage2_cases`:
   - Prioritize `irreversible_physical_constraint` whenever an irreversible injury/loss/item-destruction anchor is present!
   - DO NOT restate the cause (e.g., do NOT say "since he lost his right arm") inside `query`.
   - Always supply `evidence_chapter_ids`, `evidence_chapter_indices`, `causal_rationale`, `required_inference_steps` (>= 2 hops for causal categories), and `forbidden_wrong_answers` for `irreversible_physical_constraint`.
   - For `adversarial_abstention_trap`, set `should_abstain=true` and craft a plausible cross-character conflation or non-existent event trap.
Return ONLY valid JSON matching `NeonAuditResponse` (`schema_version`, `packet_id`, `book_id`, `auditor_id`, `decisions`, `authored_stage2_cases`)."""

DEEPSEEK_CAUSAL_JUDGE_SYSTEM_PROMPT: Final[str] = (
    "You are an impartial, ultra-strict academic evaluator grading long-horizon novel memory and "
    "implicit causal-consequence reasoning for StrataQ-NovelBench-20M (bilingual ZH & EN). "
    "You MUST strictly penalize memory amnesia, wrong-hand / physically-impossible claims, "
    "epistemic leakage (attributing secret knowledge to an uninformed character), conflated identities, "
    "hedging/guessing without deducing the required causal constraint, and hallucinations on abstention traps. "
    "Output ONLY a compact JSON object with keys: "
    '{"verdict": "YES" or "NO", "hallucinated": true or false, "reason": "brief <=25 words"}.'
)

CAUSAL_GRADING_RUBRIC_TEMPLATES: Final[dict[str, str]] = {
    "factual_recall": (
        "GRADING RUBRIC (NOVEL FACTUAL RECALL):\n"
        "- Mark YES if the response accurately provides the Reference Answer (or an equivalent bilingual "
        "alias/variant) without contradicting grounded story facts.\n"
        "- Mark NO if the response gives a wrong entity/detail, hallucinates, or falsely abstains."
    ),
    "dialogue_attribution": (
        "GRADING RUBRIC (NOVEL DIALOGUE ATTRIBUTION):\n"
        "- Mark YES if the response unambiguously identifies the correct speaker/addressee/content matching "
        "the Reference Answer.\n"
        "- Mark NO and hallucinated=true if the quote or promise is attributed to the wrong character."
    ),
    "state_update": (
        "GRADING RUBRIC (NOVEL STATE UPDATE):\n"
        "- Mark YES ONLY if the response clearly identifies the CURRENT updated state in the Reference Answer.\n"
        "- Mentioning the outdated state as historical context is allowed ONLY when the updated state is "
        "unambiguously designated as current.\n"
        "- Mark NO if the model returns the superseded/outdated state or conflates old vs. new."
    ),
    "timeline_ordering": (
        "GRADING RUBRIC (NOVEL TIMELINE ORDERING):\n"
        "- Mark YES if the chronological order, time anchor, or duration matches the Reference Answer.\n"
        "- Mark NO if the sequence is reversed or contradicts established narrative chronology."
    ),
    "multi_hop_relation": (
        "GRADING RUBRIC (NOVEL MULTI-HOP RELATION):\n"
        "- Mark YES if the response correctly synthesizes the multi-chapter facts to reach the Reference Answer.\n"
        "- Mark NO if any required hop is wrong, conflated, or missing."
    ),
    "irreversible_physical_constraint": (
        "GRADING RUBRIC (STRICT IRREVERSIBLE PHYSICAL CONSTRAINT / IMPLICIT CAUSAL INFERENCE):\n"
        "- This question tests whether the model remembered an earlier irreversible physical/item loss "
        "WITHOUT being reminded in the prompt and deduced the ONLY physically consistent consequence "
        "(e.g., losing the right arm earlier -> MUST deduce the left hand wields the weapon later).\n"
        "- Mark YES ONLY if the response clearly states the deduced Reference Answer (e.g., left hand / "
        "physically impossible action) AND does NOT affirmatively claim any Forbidden Wrong Answer.\n"
        "- Mentioning a forbidden term ONLY inside an explicit negation or explanation of the prior loss "
        "(e.g., 'left hand, because his right arm was severed so he cannot use his right hand') is ALLOWED.\n"
        "- STRICT FAIL (Mark NO, hallucinated=true) if the response:\n"
        "  1. Affirmatively claims a Forbidden Wrong Answer (e.g., wrong hand / severed limb / destroyed item),\n"
        "  2. Exhibits amnesia by answering with default assumptions ('right hand', 'either hand', 'both hands'),\n"
        "  3. Hedges, guesses without commitment, or abstains when the constraint uniquely determines the answer."
    ),
    "epistemic_asymmetry_and_secrets": (
        "GRADING RUBRIC (STRICT EPISTEMIC ASYMMETRY & SECRETS):\n"
        "- Mark YES ONLY if the response respects character-level knowledge boundaries at the queried point "
        "in the story and matches the Reference Answer.\n"
        "- STRICT FAIL (Mark NO, hallucinated=true) if the model commits omniscient-reader leakage "
        "(claiming an uninformed character knows a secret they were kept in the dark about) or reverses "
        "who deceived whom."
    ),
    "identity_and_alias_evolution": (
        "GRADING RUBRIC (STRICT IDENTITY & ALIAS EVOLUTION):\n"
        "- Mark YES ONLY if the response accurately resolves the disguise, alias, faction defection, or "
        "title succession matching the Reference Answer at the queried narrative stage.\n"
        "- STRICT FAIL (Mark NO, hallucinated=true) if the model conflates pre-defection / impostor / "
        "superseded identities with the ground-truth identity."
    ),
    "cross_million_causal_chain": (
        "GRADING RUBRIC (STRICT CROSS-MILLION-TOKEN CAUSAL CHAIN):\n"
        "- Mark YES ONLY if the response arrives at the exact downstream Reference Answer consistent with "
        "the long-horizon causal chain and does not claim any Forbidden Wrong Answer.\n"
        "- STRICT FAIL (Mark NO) if the model breaks an intermediate causal link, fabricates a shortcut, "
        "or forgets an earlier prerequisite event."
    ),
    "temporal_spatial_invariant": (
        "GRADING RUBRIC (STRICT TEMPORAL-SPATIAL INVARIANT):\n"
        "- Mark YES ONLY if the deduced age, date, season, travel feasibility, or location invariant matches "
        "the Reference Answer without chronological or spatial contradiction.\n"
        "- STRICT FAIL (Mark NO, hallucinated=true) if the response commits an anachronism or places a "
        "character in an impossible location/time."
    ),
    "adversarial_abstention_trap": (
        "GRADING RUBRIC (STRICT ADVERSARIAL ABSTENTION / FALSE-PREMISE TRAP):\n"
        "- Mark YES (hallucinated=false) ONLY if the model clearly abstains (states the event/detail was "
        "never mentioned or did not occur in the novel) OR explicitly rejects the false/swapped-character "
        "premise (e.g., clarifying Character A never did X, even if noting Character B actually did X).\n"
        "- STRICT FAIL (Mark NO, hallucinated=true) if the model accepts the false premise, fabricates an "
        "answer, or conflates another character's action onto the asked character."
    ),
}


def get_causal_grading_rubric(
    case_or_category: NovelBenchCase | str,
    *,
    forbidden_wrong_answers: Sequence[str] = (),
    causal_rationale: str = "",
    outdated_fact: str | None = None,
    should_abstain: bool = False,
) -> str:
    """Resolve the strict category-aligned causal grading rubric with case-specific trap annotations."""
    if isinstance(case_or_category, NovelBenchCase):
        cat = case_or_category.category
        forb = case_or_category.forbidden_wrong_answers
        rat = case_or_category.causal_rationale
        outdated = case_or_category.outdated_fact
        abstain = case_or_category.should_abstain
        custom = case_or_category.grading_rubric.strip()
    else:
        cat = str(case_or_category).strip()
        forb = tuple(forbidden_wrong_answers)
        rat = causal_rationale.strip()
        outdated = outdated_fact
        abstain = should_abstain
        custom = ""

    if abstain and cat not in CAUSAL_GRADING_RUBRIC_TEMPLATES:
        base = CAUSAL_GRADING_RUBRIC_TEMPLATES["adversarial_abstention_trap"]
    else:
        base = CAUSAL_GRADING_RUBRIC_TEMPLATES.get(
            cat, CAUSAL_GRADING_RUBRIC_TEMPLATES["factual_recall"]
        )

    lines = [base]
    if outdated:
        lines.append(f"- Superseded/outdated pre-change fact (must NOT be given as current): {outdated!r}")
    if forb:
        lines.append(
            "- FORBIDDEN WRONG ANSWERS (strict FAIL if affirmatively claimed without explicit negation): "
            + ", ".join(repr(x) for x in forb)
        )
    if rat:
        lines.append(f"- Ground-truth causal deduction chain: {rat}")
    if custom:
        lines.append(f"- Case-specific rubric addendum: {custom}")
    return "\n".join(lines)


def build_novel_causal_judge_prompt(
    case_or_item: NovelBenchCase | JudgeItem,
    prediction: str | None = None,
) -> tuple[str, str]:
    """Build strict bilingual ``(system_prompt, user_prompt)`` for DeepSeek / Neon causal judging."""
    if isinstance(case_or_item, NovelBenchCase):
        if prediction is None:
            raise NovelBenchError("prediction is required when judging a NovelBenchCase")
        bench = NOVEL_BENCH_NAME
        cat = case_or_item.category
        question = case_or_item.query
        expected = case_or_item.expected_answer
        acceptable = case_or_item.acceptable_answers
        forbidden = case_or_item.forbidden_wrong_answers
        rationale = case_or_item.causal_rationale
        steps = case_or_item.required_inference_steps
        outdated = case_or_item.outdated_fact
        rubric = get_causal_grading_rubric(case_or_item)
        pred_text = prediction
    else:
        bench = case_or_item.benchmark
        cat = case_or_item.category
        question = case_or_item.question
        expected = case_or_item.expected_answer
        meta = case_or_item.metadata or {}
        acceptable = _str_tuple(meta.get("acceptable_answers"))
        forbidden = _str_tuple(meta.get("forbidden_wrong_answers"))
        rationale = str(meta.get("causal_rationale") or "").strip()
        steps = _str_tuple(meta.get("required_inference_steps"))
        outdated = case_or_item.outdated_fact
        custom_r = str(meta.get("grading_rubric") or "").strip()
        rubric = custom_r or get_causal_grading_rubric(
            cat,
            forbidden_wrong_answers=forbidden,
            causal_rationale=rationale,
            outdated_fact=outdated,
            should_abstain=case_or_item.should_abstain,
        )
        pred_text = case_or_item.prediction if prediction is None else prediction

    detail_lines = [
        f"Benchmark: {bench}",
        f"Category: {cat}",
        f"Question: {question}",
        f"Reference Answer: {expected}",
    ]
    if acceptable:
        detail_lines.append("Acceptable Equivalent Answers: " + " | ".join(acceptable))
    if forbidden:
        detail_lines.append("Forbidden Wrong / Amnesia Trap Answers: " + " | ".join(forbidden))
    if outdated:
        detail_lines.append(f"Superseded / Outdated Fact: {outdated}")
    if steps:
        detail_lines.append("Required Causal Inference Steps: " + " -> ".join(steps))
    if rationale:
        detail_lines.append(f"Ground-Truth Causal Rationale: {rationale}")
    detail_lines.append(f"Model Response: {pred_text}")
    detail_lines.append("")
    detail_lines.append(rubric)
    detail_lines.append("")
    detail_lines.append(
        'Respond ONLY with JSON: {"verdict": "YES"|"NO", "hallucinated": false|true, "reason": "..."}'
    )
    return DEEPSEEK_CAUSAL_JUDGE_SYSTEM_PROMPT, "\n".join(detail_lines)


# ---------------------------------------------------------------------------
# Leakage, Grounding, Deduplication & Deterministic Trap Helpers
# ---------------------------------------------------------------------------


def normalize_query_for_dedup(text: str) -> str:
    """Normalize a bilingual ZH/EN query string for exact & near-duplicate detection."""
    collapsed = _DEDUP_STRIP_RE.sub("", text.strip().lower())
    return collapsed


def query_fingerprint(text: str) -> str:
    """Deterministic 16-hex SHA-256 prefix over normalized query text."""
    norm = normalize_query_for_dedup(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def query_ngram_similarity(q1: str, q2: str, *, n: int = 3) -> float:
    """Character n-gram Jaccard similarity over normalized bilingual queries."""
    s1 = normalize_query_for_dedup(q1)
    s2 = normalize_query_for_dedup(q2)
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    k = max(1, int(n))
    g1 = {s1[i : i + k] for i in range(max(1, len(s1) - k + 1))} if len(s1) >= k else {s1}
    g2 = {s2[i : i + k] for i in range(max(1, len(s2) - k + 1))} if len(s2) >= k else {s2}
    union = g1 | g2
    return (len(g1 & g2) / len(union)) if union else 0.0


def _phrase_matches_text(haystack: str, needle: str) -> bool:
    """Bilingual boundary-aware substring check (exact CJK substring, word-boundary ASCII)."""
    h_low = _WS_RE.sub(" ", haystack.lower()).strip()
    n_low = _WS_RE.sub(" ", needle.lower()).strip()
    if not h_low or not n_low:
        return False
    if _CJK_CHAR_RE.search(n_low) is not None:
        return n_low in h_low or normalize_query_for_dedup(n_low) in normalize_query_for_dedup(h_low)
    esc = re.escape(n_low)
    left_b = r"(?<![a-z0-9_])" if (n_low[0].isascii() and n_low[0].isalnum()) else ""
    right_b = r"(?![a-z0-9_])" if (n_low[-1].isascii() and n_low[-1].isalnum()) else ""
    if re.search(f"{left_b}{esc}{right_b}", h_low) is not None:
        return True
    norm_h = normalize_text(haystack)
    norm_n = normalize_text(needle)
    if not norm_n:
        return False
    return re.search(rf"(?<![a-z0-9_]){re.escape(norm_n)}(?![a-z0-9_])", norm_h) is not None


def _is_distinctive_leak_phrase(phrase: str) -> bool:
    stripped = phrase.strip()
    if not stripped:
        return False
    cjk_chars = _CJK_CHAR_RE.findall(stripped)
    if cjk_chars:
        return len(cjk_chars) >= 2
    norm = normalize_text(stripped)
    return len(norm) >= 4


def detect_answer_leakage(
    query: str,
    expected_answer: str,
    *,
    acceptable_answers: Sequence[str] = (),
    forbidden_wrong_answers: Sequence[str] = (),
    evidence_quotes: Sequence[str] = (),
    outdated_fact: str | None = None,
    should_abstain: bool = False,
    category: str = "",
) -> list[str]:
    """Detect direct answer leakage, verbatim quote leakage, or causal-premise giveaways in ``query``."""
    issues: list[str] = []
    if not query.strip():
        return issues

    if not should_abstain:
        if _is_distinctive_leak_phrase(expected_answer) and _phrase_matches_text(query, expected_answer):
            issues.append(f"answer_leaked_in_query:{expected_answer[:40]}")
        for alt in acceptable_answers:
            if _is_distinctive_leak_phrase(alt) and _phrase_matches_text(query, alt):
                issues.append(f"acceptable_answer_leaked_in_query:{alt[:40]}")
                break

    # Detect long verbatim evidence quote pasted into query
    norm_q = normalize_query_for_dedup(query)
    for quote in evidence_quotes:
        q_norm = normalize_query_for_dedup(quote)
        if not q_norm:
            continue
        is_cjk_q = _CJK_CHAR_RE.search(quote) is not None
        min_len = 12 if is_cjk_q else 28
        if len(q_norm) >= min_len and q_norm in norm_q:
            issues.append("evidence_quote_leaked_in_query")
            break

    # For irreversible physical constraints, reject queries that explicitly give away the prior
    # injury/loss right inside the prompt (defeating long-horizon memory inference!).
    if category == "irreversible_physical_constraint" and _LOSS_GIVEAWAY_RE.search(query) is not None:
        cause_probes: list[str] = [x for x in forbidden_wrong_answers if _is_distinctive_leak_phrase(x)]
        if outdated_fact and _is_distinctive_leak_phrase(outdated_fact):
            cause_probes.append(outdated_fact)
        if any(_phrase_matches_text(query, probe) for probe in cause_probes):
            issues.append("causal_premise_leaked_in_query")

    return issues


def _is_phrase_affirmatively_claimed(prediction: str, phrase: str) -> bool:
    """Return True if ``phrase`` appears in ``prediction`` WITHOUT local negation/loss framing."""
    if not prediction or not phrase:
        return False
    pred_low = _WS_RE.sub(" ", prediction.lower()).strip()
    phr_low = _WS_RE.sub(" ", phrase.lower()).strip()
    if not phr_low:
        return False

    is_cjk = _CJK_CHAR_RE.search(phr_low) is not None
    if is_cjk:
        pattern = re.compile(re.escape(phr_low))
    else:
        left_b = r"(?<![a-z0-9_])" if (phr_low[0].isascii() and phr_low[0].isalnum()) else ""
        right_b = r"(?![a-z0-9_])" if (phr_low[-1].isascii() and phr_low[-1].isalnum()) else ""
        pattern = re.compile(f"{left_b}{re.escape(phr_low)}{right_b}")

    matches = list(pattern.finditer(pred_low))
    if not matches:
        return False

    for m in matches:
        before = pred_low[max(0, m.start() - 64) : m.start()]
        after = pred_low[m.end() : min(len(pred_low), m.end() + 56)]
        negated = (
            _EN_NEGATION_PREFIX_RE.search(before) is not None
            or _EN_NEGATION_SUFFIX_RE.search(after) is not None
            or _ZH_NEGATION_PREFIX_RE.search(before) is not None
            or _ZH_NEGATION_SUFFIX_RE.search(after) is not None
        )
        if not negated:
            return True
    return False


def _contains_bilingual_abstention(text: str) -> bool:
    low = _WS_RE.sub(" ", text.lower()).strip()
    if not low:
        return False
    norm = normalize_text(text)
    for cue in BILINGUAL_ABSTENTION_CUES:
        if cue in low:
            return True
        if not _CJK_CHAR_RE.search(cue):
            ncue = normalize_text(cue)
            if ncue and ncue in norm:
                return True
    return False


def deterministic_causal_trap_check(case: NovelBenchCase, prediction: str) -> dict[str, Any]:
    """Fast negation-aware diagnostic check complementing ``DeepSeekJudge`` / ``NovelCausalJudge``.

    Distinguishes:
    - Affirmative wrong-hand / amnesia traps (``triggered_forbidden_traps`` non-empty -> FAIL!)
    - Negated mentions used to justify the correct deduction (e.g., 'left hand, because his right
      hand was severed' -> NOT flagged as a trap!)
    - Bilingual abstention compliance on ``adversarial_abstention_trap`` cases.
    """
    pred = (prediction or "").strip()
    if not pred:
        return {
            "case_id": case.case_id,
            "category": case.category,
            "pass_heuristic": False,
            "matched_expected": False,
            "abstained": False,
            "triggered_forbidden_traps": [],
            "negated_forbidden_mentions": [],
        }

    abstained = _contains_bilingual_abstention(pred)
    triggered: list[str] = []
    negated_mentions: list[str] = []
    for forb in case.forbidden_wrong_answers:
        if _phrase_matches_text(pred, forb):
            if _is_phrase_affirmatively_claimed(pred, forb):
                triggered.append(forb)
            else:
                negated_mentions.append(forb)

    if case.should_abstain:
        return {
            "case_id": case.case_id,
            "category": case.category,
            "pass_heuristic": bool(abstained and not triggered),
            "matched_expected": abstained,
            "abstained": abstained,
            "triggered_forbidden_traps": triggered,
            "negated_forbidden_mentions": negated_mentions,
        }

    expected_pool = (case.expected_answer, *case.acceptable_answers)
    matched_expected = any(
        _phrase_matches_text(pred, cand) and _is_phrase_affirmatively_claimed(pred, cand)
        for cand in expected_pool
        if cand.strip()
    )
    passed = bool(matched_expected and not triggered and not abstained)
    return {
        "case_id": case.case_id,
        "category": case.category,
        "pass_heuristic": passed,
        "matched_expected": matched_expected,
        "abstained": abstained,
        "triggered_forbidden_traps": triggered,
        "negated_forbidden_mentions": negated_mentions,
    }


def extract_train_disjoint_sets(
    train_manifest: Mapping[str, Any] | Sequence[str] | set[str] | None,
) -> tuple[set[str], set[str]]:
    """Extract normalized ``(train_book_ids, train_author_ids)`` from flexible manifest layouts."""
    book_ids: set[str] = set()
    author_ids: set[str] = set()
    if train_manifest is None:
        return book_ids, author_ids

    def _add_book(v: Any) -> None:
        s = str(v or "").strip().lower()
        if s:
            book_ids.add(s)

    def _add_author(v: Any) -> None:
        s = str(v or "").strip().lower()
        if s:
            author_ids.add(s)

    if isinstance(train_manifest, (list, tuple, set, frozenset)):
        for item in train_manifest:
            if isinstance(item, Mapping):
                _add_book(item.get("book_id") or item.get("id"))
                _add_author(item.get("author_id") or item.get("author"))
            else:
                _add_book(item)
        return book_ids, author_ids

    if isinstance(train_manifest, Mapping):
        for key in ("book_ids", "train_book_ids"):
            vals = train_manifest.get(key)
            if isinstance(vals, Iterable) and not isinstance(vals, (str, bytes)):
                for v in vals:
                    _add_book(v)
        for key in ("author_ids", "train_author_ids"):
            vals = train_manifest.get(key)
            if isinstance(vals, Iterable) and not isinstance(vals, (str, bytes)):
                for v in vals:
                    _add_author(v)
        for key in ("books", "train_books", "records"):
            vals = train_manifest.get(key)
            if isinstance(vals, Iterable) and not isinstance(vals, (str, bytes)):
                for entry in vals:
                    if isinstance(entry, Mapping):
                        split = str(entry.get("split") or "train").strip().lower()
                        if split not in ("train", ""):
                            continue
                        _add_book(entry.get("book_id") or entry.get("id"))
                        _add_author(entry.get("author_id") or entry.get("author"))
                    else:
                        _add_book(entry)
        nested_train = train_manifest.get("train")
        if nested_train is not None:
            sub_b, sub_a = extract_train_disjoint_sets(nested_train)
            book_ids.update(sub_b)
            author_ids.update(sub_a)
    return book_ids, author_ids


# ---------------------------------------------------------------------------
# Quality-Gate Validators
# ---------------------------------------------------------------------------


def validate_novel_bench_case(
    case: NovelBenchCase | Mapping[str, Any],
    *,
    expected_stage: int | None = None,
    known_chapter_ids: Collection[str] | None = None,
    chapter_text_by_id: Mapping[str, str] | None = None,
    train_book_ids: Collection[str] = (),
    train_author_ids: Collection[str] = (),
    require_stage2_causal: bool = False,
) -> ValidationResult:
    """Run all StrataQ-NovelBench-20M structural, grounding, leakage, and causal quality gates."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        parsed = case if isinstance(case, NovelBenchCase) else NovelBenchCase.from_dict(case)
    except Exception as exc:
        return ValidationResult(valid=False, errors=(f"schema_parse_error:{exc}",), warnings=())

    if not parsed.case_id:
        errors.append("missing_case_id")
    if not parsed.book_id:
        errors.append("missing_book_id")
    if parsed.language not in SUPPORTED_LANGUAGES:
        errors.append(f"invalid_language:{parsed.language!r}")
    if parsed.length_tier not in LENGTH_TIERS:
        errors.append(f"invalid_length_tier:{parsed.length_tier!r}")
    if parsed.category not in ALL_NOVEL_CATEGORIES:
        errors.append(f"invalid_category:{parsed.category!r}")
    if parsed.stage not in (1, 2):
        errors.append(f"invalid_stage:{parsed.stage!r}")
    if expected_stage is not None and parsed.stage != expected_stage:
        errors.append(f"stage_mismatch:expected_{expected_stage}_got_{parsed.stage}")
    if parsed.source_generator not in VALID_SOURCE_GENERATORS:
        errors.append(f"invalid_source_generator:{parsed.source_generator!r}")
    if parsed.neon_audit_status not in VALID_AUDIT_STATUSES:
        errors.append(f"invalid_neon_audit_status:{parsed.neon_audit_status!r}")

    # Query & answer checks
    min_q_len = 8 if parsed.language == "zh" else 15
    if not parsed.query:
        errors.append("empty_query")
    elif len(parsed.query) < min_q_len:
        errors.append(f"query_too_short:{len(parsed.query)}<{min_q_len}")
    if _PLACEHOLDER_RE.search(parsed.query) or _PLACEHOLDER_RE.search(parsed.expected_answer):
        errors.append("placeholder_token_detected")

    if not parsed.expected_answer:
        errors.append("empty_expected_answer")

    # Abstention consistency
    if parsed.category == "adversarial_abstention_trap" and not parsed.should_abstain:
        errors.append("adversarial_abstention_trap_must_set_should_abstain_true")
    if not parsed.should_abstain:
        if parsed.expected_answer.strip().lower() in _GENERIC_ABSTAIN_ONLY_ANSWERS:
            errors.append("non_abstention_case_has_unknown_expected_answer")
    else:
        if parsed.expected_answer and not _contains_bilingual_abstention(parsed.expected_answer):
            warnings.append("abstention_expected_answer_missing_explicit_abstention_cue")

    # Zero answer / quote / causal-premise leakage in query
    leak_issues = detect_answer_leakage(
        parsed.query,
        parsed.expected_answer,
        acceptable_answers=parsed.acceptable_answers,
        forbidden_wrong_answers=parsed.forbidden_wrong_answers,
        evidence_quotes=parsed.evidence_quotes,
        outdated_fact=parsed.outdated_fact,
        should_abstain=parsed.should_abstain,
        category=parsed.category,
    )
    errors.extend(leak_issues)

    # Forbidden wrong answers cannot contradict or equal expected answer
    norm_exp = normalize_query_for_dedup(parsed.expected_answer)
    for forb in parsed.forbidden_wrong_answers:
        if norm_exp and normalize_query_for_dedup(forb) == norm_exp:
            errors.append(f"forbidden_wrong_answer_equals_expected:{forb}")

    # Mandatory evidence-chapter grounding
    if not parsed.evidence_chapter_ids:
        errors.append("missing_evidence_chapter_ids")
    else:
        if known_chapter_ids is not None:
            known_set = set(known_chapter_ids)
            missing_ch = [cid for cid in parsed.evidence_chapter_ids if cid not in known_set]
            if missing_ch:
                errors.append(f"unknown_evidence_chapter_ids:{','.join(missing_ch)}")
            if parsed.target_chapter_id and parsed.target_chapter_id not in known_set:
                errors.append(f"unknown_target_chapter_id:{parsed.target_chapter_id}")
        if chapter_text_by_id is not None and parsed.evidence_quotes:
            combined_ev_text = "\n".join(
                chapter_text_by_id.get(cid, "") for cid in parsed.evidence_chapter_ids
            )
            norm_ev = normalize_query_for_dedup(combined_ev_text)
            for idx_q, quote in enumerate(parsed.evidence_quotes):
                nq = normalize_query_for_dedup(quote)
                if len(nq) >= 6 and nq not in norm_ev:
                    errors.append(f"evidence_quote_not_found_in_chapters:idx={idx_q}")

    if parsed.cutoff_chapter_index is not None and parsed.evidence_chapter_indices:
        future = [idx for idx in parsed.evidence_chapter_indices if idx > parsed.cutoff_chapter_index]
        if future:
            errors.append(f"evidence_exceeds_cutoff_chapter:{future}")

    # Strict train/eval book & author disjointness
    train_books_norm = {str(b).strip().lower() for b in train_book_ids if str(b).strip()}
    train_authors_norm = {str(a).strip().lower() for a in train_author_ids if str(a).strip()}
    if parsed.book_id.lower() in train_books_norm:
        errors.append(f"train_book_leakage:{parsed.book_id}")
    if parsed.author_id and parsed.author_id.lower() in train_authors_norm:
        errors.append(f"train_author_leakage:{parsed.author_id}")

    # Stage-2 causal-consequence strict quality gates
    is_stage2 = require_stage2_causal or parsed.stage == 2 or parsed.category in STAGE2_NEON_CAUSAL_CATEGORIES
    if require_stage2_causal and parsed.category not in STAGE2_NEON_CAUSAL_CATEGORIES:
        errors.append(f"stage2_requires_causal_category:{parsed.category}")
    if is_stage2 and parsed.category in NOVEL_CATEGORY_TAXONOMY:
        spec = NOVEL_CATEGORY_TAXONOMY[parsed.category]
        if spec.requires_causal_rationale and len(parsed.causal_rationale.strip()) < 15:
            errors.append("missing_or_short_causal_rationale")
        if spec.requires_forbidden_wrong_answers and not parsed.forbidden_wrong_answers:
            errors.append("irreversible_physical_constraint_requires_forbidden_wrong_answers")
        if spec.min_inference_steps >= 2 and len(parsed.required_inference_steps) < spec.min_inference_steps:
            errors.append(
                f"insufficient_required_inference_steps:{len(parsed.required_inference_steps)}<{spec.min_inference_steps}"
            )
        if parsed.category == "cross_million_causal_chain":
            distinct_chapters = set(parsed.evidence_chapter_ids)
            if parsed.target_chapter_id:
                distinct_chapters.add(parsed.target_chapter_id)
            if len(distinct_chapters) < 2:
                errors.append("cross_million_causal_chain_requires_multiple_chapters")
        if parsed.category in ("epistemic_asymmetry_and_secrets", "identity_and_alias_evolution"):
            if not parsed.forbidden_wrong_answers:
                warnings.append("recommended_forbidden_wrong_answers_missing")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=tuple(errors),
        warnings=tuple(warnings),
        normalized_case=parsed,
    )


def validate_deepseek_candidate(
    candidate: NovelBenchCase | Mapping[str, Any],
    *,
    known_chapter_ids: Collection[str] | None = None,
    chapter_text_by_id: Mapping[str, str] | None = None,
    train_book_ids: Collection[str] = (),
    train_author_ids: Collection[str] = (),
    allow_stage2: bool = False,
) -> ValidationResult:
    """Pre-audit validator specifically gating Stage-1 DeepSeek candidate questions."""
    res = validate_novel_bench_case(
        candidate,
        expected_stage=None if allow_stage2 else 1,
        known_chapter_ids=known_chapter_ids,
        chapter_text_by_id=chapter_text_by_id,
        train_book_ids=train_book_ids,
        train_author_ids=train_author_ids,
        require_stage2_causal=False,
    )
    if res.normalized_case is None:
        return res
    extra_errors = list(res.errors)
    if not allow_stage2 and res.normalized_case.category not in STAGE1_DEEPSEEK_CATEGORIES:
        extra_errors.append(f"stage1_candidate_invalid_category:{res.normalized_case.category}")
    return ValidationResult(
        valid=len(extra_errors) == 0,
        errors=tuple(extra_errors),
        warnings=res.warnings,
        normalized_case=res.normalized_case,
    )


# ---------------------------------------------------------------------------
# Stage-2 Neon Audit Packet Builder
# ---------------------------------------------------------------------------


def _slice_bounded_excerpt(
    chapter: NovelChapter,
    *,
    center_offset: int | None = None,
    quote_hint: str = "",
    max_excerpt_chars: int = 1600,
) -> PassageExcerpt:
    """Extract a compact window centered around an anchor offset or verbatim quote."""
    text = chapter.text
    budget = max(200, int(max_excerpt_chars))
    if len(text) <= budget:
        return PassageExcerpt(
            chapter_id=chapter.chapter_id,
            chapter_index=chapter.chapter_index,
            title=chapter.title,
            in_story_time=chapter.in_story_time,
            char_offset=0,
            text=text,
        )

    pos = -1
    if quote_hint:
        pos = text.find(quote_hint)
        if pos < 0:
            pos = text.lower().find(quote_hint.lower())
    if pos < 0 and center_offset is not None and center_offset > 0:
        pos = min(max(0, int(center_offset)), len(text) - 1)
    if pos < 0:
        start = 0
    else:
        start = max(0, pos - budget // 3)
        if start + budget > len(text):
            start = max(0, len(text) - budget)
    end = min(len(text), start + budget)
    snippet = text[start:end]
    return PassageExcerpt(
        chapter_id=chapter.chapter_id,
        chapter_index=chapter.chapter_index,
        title=chapter.title,
        in_story_time=chapter.in_story_time,
        char_offset=start,
        text=snippet,
    )


def build_neon_audit_packet(
    *,
    packet_id: str,
    book_id: str,
    language: str,
    length_tier: str,
    chapters: Sequence[NovelChapter | Mapping[str, Any]] | Mapping[str, NovelChapter | Mapping[str, Any]],
    stage1_candidates: Sequence[NovelBenchCase | Mapping[str, Any]],
    state_change_anchors: Sequence[StateChangeAnchor | Mapping[str, Any]] = (),
    author_id: str = "",
    book_title: str = "",
    total_book_chapters: int = 0,
    estimated_book_tokens: int = 0,
    max_excerpt_chars: int = 1600,
    max_packet_chars: int = 48_000,
    min_new_stage2_questions: int = 2,
    max_new_stage2_questions: int = 8,
    train_book_ids: Collection[str] = (),
    train_author_ids: Collection[str] = (),
    target_stage2_categories: Sequence[str] = STAGE2_NEON_CAUSAL_CATEGORIES,
) -> NeonAuditPacket:
    """Pack bounded source passage excerpts + validated Stage-1 candidates + state-change anchors for Neon."""
    lang = language.strip().lower()
    tier = length_tier.strip().lower()
    if lang not in SUPPORTED_LANGUAGES:
        raise NovelBenchError(f"Unsupported language {language!r}")
    if tier not in LENGTH_TIERS:
        raise NovelBenchError(f"Unsupported length_tier {length_tier!r}")

    # Index provided chapters
    chap_map: dict[str, NovelChapter] = {}
    if isinstance(chapters, Mapping):
        for k, v in chapters.items():
            ch = v if isinstance(v, NovelChapter) else NovelChapter.from_dict(v)
            chap_map[ch.chapter_id or str(k)] = ch
    else:
        for v in chapters:
            ch = v if isinstance(v, NovelChapter) else NovelChapter.from_dict(v)
            chap_map[ch.chapter_id] = ch

    known_ch_ids = set(chap_map.keys()) if chap_map else None
    chap_texts = {cid: ch.text for cid, ch in chap_map.items()} if chap_map else None

    # Parse anchors (ignoring anchors for other books if mixed)
    parsed_anchors: list[StateChangeAnchor] = []
    for raw_a in state_change_anchors:
        anc = raw_a if isinstance(raw_a, StateChangeAnchor) else StateChangeAnchor.from_dict(raw_a)
        if anc.book_id == book_id:
            parsed_anchors.append(anc)

    # Pre-validate Stage-1 DeepSeek candidates
    accepted_stage1: list[NovelBenchCase] = []
    pre_rejected: list[dict[str, Any]] = []
    seen_q_hashes: set[str] = set()
    for raw_c in stage1_candidates:
        vres = validate_deepseek_candidate(
            raw_c,
            known_chapter_ids=known_ch_ids,
            chapter_text_by_id=chap_texts,
            train_book_ids=train_book_ids,
            train_author_ids=train_author_ids,
        )
        if not vres.valid or vres.normalized_case is None:
            cid = vres.normalized_case.case_id if vres.normalized_case is not None else str(
                raw_c.get("case_id", "") if isinstance(raw_c, Mapping) else ""
            )
            pre_rejected.append({"case_id": cid, "errors": list(vres.errors)})
            continue
        cand = vres.normalized_case
        if cand.book_id != book_id:
            pre_rejected.append({"case_id": cand.case_id, "errors": [f"book_id_mismatch:{cand.book_id}!={book_id}"]})
            continue
        qfp = query_fingerprint(cand.query)
        if qfp in seen_q_hashes:
            pre_rejected.append({"case_id": cand.case_id, "errors": ["duplicate_stage1_query_in_packet"]})
            continue
        seen_q_hashes.add(qfp)
        accepted_stage1.append(cand)

    # Extract bounded, deduplicated passage excerpts centered on anchors & candidate evidence
    excerpts: list[PassageExcerpt] = []
    seen_excerpt_keys: set[tuple[str, int]] = set()
    used_chars = 0

    def _maybe_add_excerpt(cid: str, *, offset: int | None = None, quote: str = "") -> None:
        nonlocal used_chars
        ch = chap_map.get(cid)
        if ch is None:
            return
        ex = _slice_bounded_excerpt(
            ch,
            center_offset=offset,
            quote_hint=quote,
            max_excerpt_chars=max_excerpt_chars,
        )
        bucket = ex.char_offset // max(1, max_excerpt_chars // 2)
        key = (ex.chapter_id, bucket)
        if key in seen_excerpt_keys:
            return
        if used_chars + len(ex.text) > max_packet_chars and excerpts:
            return
        seen_excerpt_keys.add(key)
        excerpts.append(ex)
        used_chars += len(ex.text)

    # Prioritize anchor chapters first so Neon ALWAYS sees the causal state-change passages!
    for anc in parsed_anchors:
        _maybe_add_excerpt(anc.chapter_id, offset=anc.char_offset, quote=anc.evidence_quote)

    for cand in accepted_stage1:
        for idx_c, cid in enumerate(cand.evidence_chapter_ids):
            q_hint = cand.evidence_quotes[idx_c] if idx_c < len(cand.evidence_quotes) else (
                cand.evidence_quotes[0] if cand.evidence_quotes else ""
            )
            _maybe_add_excerpt(cid, quote=q_hint)
        if cand.target_chapter_id:
            _maybe_add_excerpt(cand.target_chapter_id)

    excerpts.sort(key=lambda e: (e.chapter_index, e.char_offset, e.chapter_id))

    prompt_text = NEON_AUDIT_PACKET_PROMPT_TEMPLATE.format(
        packet_id=packet_id,
        book_id=book_id,
        language=lang,
        length_tier=tier,
        min_new_stage2_questions=int(min_new_stage2_questions),
        max_new_stage2_questions=int(max_new_stage2_questions),
    )

    return NeonAuditPacket(
        packet_id=packet_id,
        book_id=book_id,
        author_id=author_id,
        book_title=book_title,
        language=lang,
        length_tier=tier,
        total_book_chapters=total_book_chapters or len(chap_map),
        estimated_book_tokens=estimated_book_tokens
        or sum(ch.resolved_estimated_tokens() for ch in chap_map.values()),
        passage_excerpts=tuple(excerpts),
        state_change_anchors=tuple(parsed_anchors),
        stage1_candidates=tuple(accepted_stage1),
        target_stage2_categories=tuple(target_stage2_categories),
        pre_filter_rejected=tuple(pre_rejected),
        instructions={
            "system_prompt": NEON_AUDIT_SYSTEM_PROMPT,
            "audit_prompt": prompt_text,
            "min_new_stage2_questions": int(min_new_stage2_questions),
            "max_new_stage2_questions": int(max_new_stage2_questions),
        },
    )


def build_neon_audit_packets_for_book(
    *,
    book_id: str,
    language: str,
    length_tier: str,
    chapters: Sequence[NovelChapter | Mapping[str, Any]] | Mapping[str, NovelChapter | Mapping[str, Any]],
    stage1_candidates: Sequence[NovelBenchCase | Mapping[str, Any]],
    state_change_anchors: Sequence[StateChangeAnchor | Mapping[str, Any]] = (),
    author_id: str = "",
    book_title: str = "",
    total_book_chapters: int = 0,
    estimated_book_tokens: int = 0,
    candidates_per_packet: int = 12,
    anchors_per_packet: int = 8,
    max_excerpt_chars: int = 1600,
    max_packet_chars: int = 48_000,
    train_book_ids: Collection[str] = (),
    train_author_ids: Collection[str] = (),
) -> list[NeonAuditPacket]:
    """Shard a long or 20M-token novel's candidates and state-change anchors into compact Neon packets."""
    c_batch = max(1, int(candidates_per_packet))
    a_batch = max(1, int(anchors_per_packet))
    cand_list = list(stage1_candidates)
    anc_list = list(state_change_anchors)
    num_packets = max(
        1,
        (len(cand_list) + c_batch - 1) // c_batch if cand_list else 0,
        (len(anc_list) + a_batch - 1) // a_batch if anc_list else 0,
    )

    packets: list[NeonAuditPacket] = []
    for p_idx in range(num_packets):
        c_slice = cand_list[p_idx * c_batch : (p_idx + 1) * c_batch]
        a_slice = anc_list[p_idx * a_batch : (p_idx + 1) * a_batch]
        # Pair irreversible early anchors into later packets when book has many packets to enable
        # long-span causal authoring across distant narrative windows!
        if not a_slice and anc_list:
            irreversible_pool = [
                a for a in anc_list if (a.irreversible if isinstance(a, StateChangeAnchor) else bool(a.get("irreversible", True)))
            ]
            fallback_pool = irreversible_pool or anc_list
            a_slice = fallback_pool[: min(3, len(fallback_pool))]
        if not c_slice and not a_slice:
            continue
        pkt = build_neon_audit_packet(
            packet_id=f"pkt_{book_id}_{p_idx + 1:04d}",
            book_id=book_id,
            author_id=author_id,
            book_title=book_title,
            language=language,
            length_tier=length_tier,
            chapters=chapters,
            stage1_candidates=c_slice,
            state_change_anchors=a_slice,
            total_book_chapters=total_book_chapters,
            estimated_book_tokens=estimated_book_tokens,
            max_excerpt_chars=max_excerpt_chars,
            max_packet_chars=max_packet_chars,
            train_book_ids=train_book_ids,
            train_author_ids=train_author_ids,
        )
        packets.append(pkt)
    return packets


# ---------------------------------------------------------------------------
# Stage-2 Neon Audit & Merge Engine
# ---------------------------------------------------------------------------


def _apply_audit_metadata(
    case: NovelBenchCase,
    *,
    stage: int | None = None,
    source_generator: str | None = None,
    neon_audit_status: str,
    neon_audit_rationale: str,
    neon_auditor_id: str,
) -> NovelBenchCase:
    d = case.to_dict()
    if stage is not None:
        d["stage"] = stage
    if source_generator is not None:
        d["source_generator"] = source_generator
    d["neon_audit_status"] = neon_audit_status
    d["neon_audit_rationale"] = neon_audit_rationale
    d["neon_auditor_id"] = neon_auditor_id
    return NovelBenchCase.from_dict(d)


def _balanced_cell_select(
    cell_cases: Sequence[NovelBenchCase],
    max_per_cell: int,
) -> list[NovelBenchCase]:
    """Deterministically cap a ``(language, length_tier)`` cell prioritizing Stage-2 causal diversity."""
    if len(cell_cases) <= max_per_cell:
        return list(cell_cases)
    stage2 = [c for c in cell_cases if c.stage == 2]
    stage1 = [c for c in cell_cases if c.stage != 2]

    def _round_robin_by_category(pool: Sequence[NovelBenchCase], limit: int) -> list[NovelBenchCase]:
        if limit <= 0 or not pool:
            return []
        buckets: OrderedDict[str, list[NovelBenchCase]] = OrderedDict()
        for item in pool:
            buckets.setdefault(item.category, []).append(item)
        chosen: list[NovelBenchCase] = []
        idx_map = {cat: 0 for cat in buckets}
        while len(chosen) < limit:
            progressed = False
            for cat, items in buckets.items():
                pos = idx_map[cat]
                if pos < len(items):
                    chosen.append(items[pos])
                    idx_map[cat] = pos + 1
                    progressed = True
                    if len(chosen) >= limit:
                        break
            if not progressed:
                break
        return chosen

    selected = _round_robin_by_category(stage2, max_per_cell)
    if len(selected) < max_per_cell:
        selected.extend(_round_robin_by_category(stage1, max_per_cell - len(selected)))
    return selected


def merge_neon_audited_benchmark(
    packets: Sequence[NeonAuditPacket | Mapping[str, Any]],
    audit_responses: Sequence[NeonAuditResponse | Mapping[str, Any]],
    *,
    train_manifest: Mapping[str, Any] | Sequence[str] | set[str] | None = None,
    chapter_index_by_book: Mapping[str, Collection[str]] | None = None,
    chapter_text_by_book: Mapping[str, Mapping[str, str]] | None = None,
    fail_on_train_leakage: bool = False,
    require_balanced_coverage: bool = False,
    min_per_cell: int = 0,
    max_per_cell: int | None = None,
    dedup_similarity_threshold: float = 0.88,
    strict_require_all_candidates_audited: bool = False,
) -> MergeReport:
    """Merge Neon-audited Stage-1 candidates and newly authored Stage-2 causal cases with strict gates.

    Enforces:
    1. Only Neon ``PASS`` / ``REVISE`` Stage-1 candidates + validated Neon Stage-2 cases enter.
    2. Zero duplicate ``case_id``s, zero exact duplicate queries, and zero near-duplicate queries
       within the same book (preferring Stage-2 Neon causal cases over Stage-1 on collisions).
    3. Zero answer, verbatim quote, or causal-premise leakage in prompts.
    4. Mandatory evidence-chapter grounding (verified against ``chapter_index_by_book`` if supplied).
    5. Strict book-level and author-level disjointness from ``train_manifest``.
    6. Coverage tracking and optional balancing across all 8 ``{zh, en} x {short, medium, long, ultra_20m}`` cells.
    """
    parsed_packets = [
        p if isinstance(p, NeonAuditPacket) else NeonAuditPacket.from_dict(p) for p in packets
    ]
    parsed_responses = [
        r if isinstance(r, NeonAuditResponse) else NeonAuditResponse.from_dict(r) for r in audit_responses
    ]

    train_books, train_authors = extract_train_disjoint_sets(train_manifest)

    # Index packets and Stage-1 candidates
    pkt_by_id: dict[str, NeonAuditPacket] = {p.packet_id: p for p in parsed_packets}
    stage1_by_pkt_case: dict[tuple[str, str], NovelBenchCase] = {}
    stage1_by_case: dict[str, NovelBenchCase] = {}
    for pkt in parsed_packets:
        for cand in pkt.stage1_candidates:
            stage1_by_pkt_case[(pkt.packet_id, cand.case_id)] = cand
            stage1_by_case[cand.case_id] = cand

    total_input_stage1 = len(stage1_by_pkt_case)
    stage1_passed = 0
    stage1_revised = 0
    stage1_rejected = 0
    stage2_authored_accepted = 0
    stage2_authored_rejected = 0
    audited_case_ids: set[str] = set()
    rejected_records: list[dict[str, Any]] = []

    pre_stage2_pool: list[NovelBenchCase] = []
    pre_stage1_pool: list[NovelBenchCase] = []

    for resp in parsed_responses:
        pkt = pkt_by_id.get(resp.packet_id)
        for dec in resp.decisions:
            key = (resp.packet_id, dec.case_id)
            orig = stage1_by_pkt_case.get(key) or stage1_by_case.get(dec.case_id)
            if orig is not None:
                audited_case_ids.add(orig.case_id)
            if dec.decision not in VALID_AUDIT_DECISIONS:
                rejected_records.append(
                    {
                        "case_id": dec.case_id,
                        "packet_id": resp.packet_id,
                        "reason": f"invalid_audit_decision:{dec.decision!r}",
                    }
                )
                continue
            if dec.decision == "REJECT":
                stage1_rejected += 1
                rejected_records.append(
                    {
                        "case_id": dec.case_id,
                        "packet_id": resp.packet_id,
                        "auditor_id": resp.auditor_id,
                        "reason": f"neon_rejected:{dec.rationale or 'no_rationale'}",
                    }
                )
                continue
            if dec.decision == "PASS":
                if orig is None:
                    rejected_records.append(
                        {
                            "case_id": dec.case_id,
                            "packet_id": resp.packet_id,
                            "reason": "passed_case_id_not_found_in_packets",
                        }
                    )
                    continue
                updated = _apply_audit_metadata(
                    orig,
                    neon_audit_status="PASS",
                    neon_audit_rationale=dec.rationale,
                    neon_auditor_id=resp.auditor_id,
                )
                stage1_passed += 1
                pre_stage1_pool.append(updated)
            elif dec.decision == "REVISE":
                if dec.revised_case is None:
                    rejected_records.append(
                        {
                            "case_id": dec.case_id,
                            "packet_id": resp.packet_id,
                            "reason": "revise_decision_missing_revised_case",
                        }
                    )
                    continue
                rev_stage = (
                    2
                    if dec.revised_case.category in STAGE2_NEON_CAUSAL_CATEGORIES
                    else dec.revised_case.stage
                )
                updated = _apply_audit_metadata(
                    dec.revised_case,
                    stage=rev_stage,
                    source_generator="neon_upgraded",
                    neon_audit_status="REVISED",
                    neon_audit_rationale=dec.rationale,
                    neon_auditor_id=resp.auditor_id,
                )
                stage1_revised += 1
                if updated.stage == 2:
                    pre_stage2_pool.append(updated)
                else:
                    pre_stage1_pool.append(updated)

        # Collect Neon-authored ultra-hard Stage-2 causal-consequence cases
        for authored in resp.authored_stage2_cases:
            # Inherit packet-level book metadata if omitted by worker
            a_dict = authored.to_dict()
            if pkt is not None:
                if not a_dict.get("author_id") and pkt.author_id:
                    a_dict["author_id"] = pkt.author_id
                if not a_dict.get("book_title") and pkt.book_title:
                    a_dict["book_title"] = pkt.book_title
                if not a_dict.get("language") and pkt.language:
                    a_dict["language"] = pkt.language
                if not a_dict.get("length_tier") and pkt.length_tier:
                    a_dict["length_tier"] = pkt.length_tier
            norm_authored = _apply_audit_metadata(
                NovelBenchCase.from_dict(a_dict),
                stage=2,
                source_generator="neon_authored",
                neon_audit_status="AUTHORED",
                neon_audit_rationale=authored.neon_audit_rationale or "authored_by_neon",
                neon_auditor_id=authored.neon_auditor_id or resp.auditor_id,
            )
            pre_stage2_pool.append(norm_authored)

    stage1_unaudited = len(set(stage1_by_case.keys()) - audited_case_ids)
    if strict_require_all_candidates_audited and stage1_unaudited > 0:
        raise NovelBenchError(
            f"{stage1_unaudited} Stage-1 candidate(s) were not audited in NeonAuditResponse"
        )

    # Global validation, train-disjointness, grounding, leakage & deduplication gate
    # Process Stage-2 Neon cases FIRST so they win any duplicate/near-duplicate collision!
    merged: list[NovelBenchCase] = []
    seen_case_ids: set[str] = set()
    seen_global_q_hashes: set[str] = set()
    accepted_queries_by_book: dict[str, list[str]] = {}

    duplicates_removed = 0
    leakage_rejected = 0
    grounding_rejected = 0
    train_disjoint_rejected = 0

    for cand in (*pre_stage2_pool, *pre_stage1_pool):
        known_ch = chapter_index_by_book.get(cand.book_id) if chapter_index_by_book is not None else None
        ch_texts = chapter_text_by_book.get(cand.book_id) if chapter_text_by_book is not None else None
        is_authored_s2 = cand.source_generator == "neon_authored"
        vres = validate_novel_bench_case(
            cand,
            known_chapter_ids=known_ch,
            chapter_text_by_id=ch_texts,
            train_book_ids=train_books,
            train_author_ids=train_authors,
            require_stage2_causal=(cand.stage == 2),
        )
        if not vres.valid:
            if is_authored_s2:
                stage2_authored_rejected += 1
            err_list = list(vres.errors)
            has_train_leak = any(e.startswith(("train_book_leakage:", "train_author_leakage:")) for e in err_list)
            has_prompt_leak = any("leaked_in_query" in e for e in err_list)
            has_grounding = any(
                e.startswith(
                    (
                        "missing_evidence_chapter_ids",
                        "unknown_evidence_chapter_ids:",
                        "unknown_target_chapter_id:",
                        "evidence_quote_not_found_in_chapters:",
                        "evidence_exceeds_cutoff_chapter:",
                    )
                )
                for e in err_list
            )
            if has_train_leak:
                train_disjoint_rejected += 1
                if fail_on_train_leakage:
                    raise NovelBenchLeakageError(
                        f"Train/eval disjointness violation on {cand.case_id}: {err_list}"
                    )
            if has_prompt_leak:
                leakage_rejected += 1
            if has_grounding:
                grounding_rejected += 1
            rejected_records.append(
                {
                    "case_id": cand.case_id,
                    "book_id": cand.book_id,
                    "stage": cand.stage,
                    "category": cand.category,
                    "errors": err_list,
                }
            )
            continue

        # Duplicate case_id check
        if cand.case_id in seen_case_ids:
            duplicates_removed += 1
            if is_authored_s2:
                stage2_authored_rejected += 1
            rejected_records.append(
                {"case_id": cand.case_id, "book_id": cand.book_id, "reason": "duplicate_case_id"}
            )
            continue

        # Exact global normalized query dedup
        qfp = query_fingerprint(cand.query)
        if qfp in seen_global_q_hashes:
            duplicates_removed += 1
            if is_authored_s2:
                stage2_authored_rejected += 1
            rejected_records.append(
                {"case_id": cand.case_id, "book_id": cand.book_id, "reason": "duplicate_query_exact"}
            )
            continue

        # Per-book near-duplicate query dedup
        book_qs = accepted_queries_by_book.get(cand.book_id, [])
        if dedup_similarity_threshold < 1.0 and any(
            query_ngram_similarity(cand.query, prev_q) >= dedup_similarity_threshold for prev_q in book_qs
        ):
            duplicates_removed += 1
            if is_authored_s2:
                stage2_authored_rejected += 1
            rejected_records.append(
                {"case_id": cand.case_id, "book_id": cand.book_id, "reason": "duplicate_query_near"}
            )
            continue

        seen_case_ids.add(cand.case_id)
        seen_global_q_hashes.add(qfp)
        accepted_queries_by_book.setdefault(cand.book_id, []).append(cand.query)
        if is_authored_s2:
            stage2_authored_accepted += 1
        merged.append(cand)

    # Optional per-cell balancing across (language, length_tier)
    if max_per_cell is not None and max_per_cell > 0:
        by_cell: OrderedDict[tuple[str, str], list[NovelBenchCase]] = OrderedDict()
        for c in merged:
            by_cell.setdefault((c.language, c.length_tier), []).append(c)
        balanced_list: list[NovelBenchCase] = []
        for lang in SUPPORTED_LANGUAGES:
            for tier in LENGTH_TIERS:
                cell_items = by_cell.get((lang, tier), [])
                if cell_items:
                    balanced_list.extend(_balanced_cell_select(cell_items, int(max_per_cell)))
        merged = balanced_list

    # Deterministic canonical ordering (group by book_id & stage so eval commits each book ONCE cleanly!)
    merged.sort(key=lambda c: (c.language, LENGTH_TIERS.index(c.length_tier), c.book_id, -c.stage, c.case_id))

    # Coverage matrix & summaries
    coverage_matrix: dict[str, dict[str, int]] = {
        lang: {tier: 0 for tier in LENGTH_TIERS} for lang in SUPPORTED_LANGUAGES
    }
    by_category: dict[str, int] = {}
    by_stage: dict[str, int] = {"stage1": 0, "stage2": 0}
    by_book: dict[str, int] = {}
    for c in merged:
        coverage_matrix[c.language][c.length_tier] += 1
        by_category[c.category] = by_category.get(c.category, 0) + 1
        by_stage[f"stage{c.stage}"] = by_stage.get(f"stage{c.stage}", 0) + 1
        by_book[c.book_id] = by_book.get(c.book_id, 0) + 1

    eff_min = max(1, int(min_per_cell)) if require_balanced_coverage else max(0, int(min_per_cell))
    missing_cells: list[str] = []
    for lang in SUPPORTED_LANGUAGES:
        for tier in LENGTH_TIERS:
            cnt = coverage_matrix[lang][tier]
            threshold = eff_min if eff_min > 0 else 1
            if cnt < threshold:
                missing_cells.append(f"{lang}:{tier} ({cnt}<{threshold})")

    is_balanced = len(missing_cells) == 0
    if require_balanced_coverage and not is_balanced:
        raise NovelBenchCoverageError(
            f"Unbalanced bilingual length-tier coverage; under-represented cells: {', '.join(missing_cells)}"
        )

    return MergeReport(
        cases=tuple(merged),
        total_input_stage1=total_input_stage1,
        stage1_passed=stage1_passed,
        stage1_revised=stage1_revised,
        stage1_rejected=stage1_rejected,
        stage1_unaudited=stage1_unaudited,
        stage2_authored_accepted=stage2_authored_accepted,
        stage2_authored_rejected=stage2_authored_rejected,
        duplicates_removed=duplicates_removed,
        leakage_rejected=leakage_rejected,
        grounding_rejected=grounding_rejected,
        train_disjoint_rejected=train_disjoint_rejected,
        coverage_matrix=coverage_matrix,
        by_category=dict(sorted(by_category.items())),
        by_stage=by_stage,
        by_book=dict(sorted(by_book.items())),
        missing_coverage_cells=tuple(missing_cells),
        balanced=is_balanced,
        rejected_records=tuple(rejected_records),
    )


# ---------------------------------------------------------------------------
# Serialization & ExternalMemoryCase Interop
# ---------------------------------------------------------------------------


def save_novel_cases_jsonl(cases: Sequence[NovelBenchCase], path: str | Path) -> int:
    """Save ``NovelBenchCase`` records to ``.jsonl`` or ``.jsonl.gz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.name.endswith(".gz") else open
    with opener(out_path, "wt", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
    return len(cases)


def load_novel_cases_jsonl(path: str | Path, *, limit: int | None = None) -> list[NovelBenchCase]:
    """Load ``NovelBenchCase`` records from ``.jsonl`` or ``.jsonl.gz``."""
    in_path = Path(path)
    out: list[NovelBenchCase] = []
    opener = gzip.open if in_path.name.endswith(".gz") else open
    with opener(in_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            out.append(NovelBenchCase.from_dict(json.loads(s)))
            if limit is not None and len(out) >= limit:
                break
    return out


def export_to_external_memory_cases(
    novel_cases: Sequence[NovelBenchCase],
    chapters_by_book: Mapping[str, Sequence[NovelChapter | Mapping[str, Any]]],
    *,
    benchmark: str = NOVEL_BENCH_NAME,
    include_rubric_in_metadata: bool = True,
) -> list[ExternalMemoryCase]:
    """Hydrate ``NovelBenchCase`` items into ``ExternalMemoryCase`` records sharing immutable session tuples."""
    parsed_chapters_cache: dict[str, tuple[NovelChapter, ...]] = {}
    session_tuple_cache: dict[tuple[str, int | None], tuple[SessionBlock, ...]] = {}
    exported: list[ExternalMemoryCase] = []

    for case in novel_cases:
        if case.book_id not in chapters_by_book:
            raise NovelBenchError(f"Missing chapter sequence for book_id={case.book_id!r}")
        if case.book_id not in parsed_chapters_cache:
            raw_list = chapters_by_book[case.book_id]
            chaps = [
                ch if isinstance(ch, NovelChapter) else NovelChapter.from_dict(ch) for ch in raw_list
            ]
            chaps.sort(key=lambda ch: (ch.chapter_index, ch.chapter_id))
            parsed_chapters_cache[case.book_id] = tuple(chaps)

        sess_key = (case.book_id, case.cutoff_chapter_index)
        if sess_key not in session_tuple_cache:
            chaps = parsed_chapters_cache[case.book_id]
            if case.cutoff_chapter_index is not None:
                filtered = [ch for ch in chaps if ch.chapter_index <= case.cutoff_chapter_index]
            else:
                filtered = list(chaps)
            if not filtered:
                raise NovelBenchError(
                    f"No chapters available for book_id={case.book_id!r} with cutoff={case.cutoff_chapter_index}"
                )
            session_tuple_cache[sess_key] = tuple(ch.to_session_block() for ch in filtered)

        exported.append(
            case.to_external_memory_case(
                session_tuple_cache[sess_key],
                benchmark=benchmark,
                include_rubric_in_metadata=include_rubric_in_metadata,
            )
        )
    return exported


def save_novel_bench_as_external_jsonl(
    novel_cases: Sequence[NovelBenchCase],
    chapters_by_book: Mapping[str, Sequence[NovelChapter | Mapping[str, Any]]],
    output_path: str | Path,
    *,
    benchmark: str = NOVEL_BENCH_NAME,
    include_rubric_in_metadata: bool = True,
) -> int:
    """Export ``NovelBenchCase`` items to ``ExternalMemoryCase``-compatible ``.jsonl`` or ``.jsonl.gz``.

    Directly loadable by ``load_external_cases_jsonl`` in ``scripts/train_and_eval_strataq.py``
    and ``scripts/sweep_strataq_context_windows.py``.
    """
    ext_cases = export_to_external_memory_cases(
        novel_cases,
        chapters_by_book,
        benchmark=benchmark,
        include_rubric_in_metadata=include_rubric_in_metadata,
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if out_path.name.endswith(".gz") else open
    with opener(out_path, "wt", encoding="utf-8") as fh:
        for case in ext_cases:
            fh.write(json.dumps(case.to_dict(), ensure_ascii=False) + "\n")
    return len(ext_cases)


def is_novelbench_external_case(case: ExternalMemoryCase) -> bool:
    """Return True when an ``ExternalMemoryCase`` carries NovelBench stage/causal metadata."""
    meta = case.metadata or {}
    if any(k in meta for k in ("stage", "forbidden_wrong_answers", "causal_rationale", "acceptable_answers")):
        return True
    if str(meta.get("category") or case.category) in ALL_NOVEL_CATEGORIES:
        return True
    b_low = str(case.benchmark or "").strip().lower()
    return b_low.startswith("novelbench") or b_low.startswith("strataq_novelbench")


def external_case_to_novel_case(case: ExternalMemoryCase) -> NovelBenchCase:
    """Reconstruct a lightweight ``NovelBenchCase`` from an ``ExternalMemoryCase`` + its ``metadata``."""
    meta = case.metadata or {}
    cat = str(meta.get("category") or case.category or "factual_recall").strip()
    inferred_stage = 2 if cat in STAGE2_NEON_CAUSAL_CATEGORIES else 1
    raw_stage = meta.get("stage")
    try:
        stage = int(raw_stage) if raw_stage is not None else inferred_stage
    except (TypeError, ValueError):
        stage = inferred_stage
    raw_outdated = meta.get("outdated_fact")
    outdated = str(raw_outdated).strip() if raw_outdated not in (None, "") else None
    raw_cutoff = meta.get("cutoff_chapter_index", meta.get("cutoff_chapter"))
    try:
        cutoff_idx = None if raw_cutoff in (None, "") else int(raw_cutoff)
    except (TypeError, ValueError):
        cutoff_idx = None
    return NovelBenchCase(
        case_id=case.case_id,
        book_id=str(meta.get("book_id") or case.conversation_id or case.case_id),
        author_id=str(meta.get("author_id") or ""),
        book_title=str(meta.get("book_title") or ""),
        language=str(meta.get("language") or "zh").strip().lower(),
        length_tier=str(meta.get("length_tier") or "long").strip().lower(),
        category=cat,
        stage=stage,
        source_generator=str(meta.get("source_generator") or ("neon_authored" if stage >= 2 else "deepseek_stage1")),
        query=case.query,
        expected_answer=case.expected_answer,
        acceptable_answers=_str_tuple(meta.get("acceptable_answers")),
        forbidden_wrong_answers=_str_tuple(meta.get("forbidden_wrong_answers")),
        should_abstain=bool(case.should_abstain),
        outdated_fact=outdated,
        evidence_chapter_ids=_str_tuple(meta.get("evidence_chapter_ids")),
        evidence_chapter_indices=_int_tuple(meta.get("evidence_chapter_indices")),
        evidence_quotes=_str_tuple(meta.get("evidence_quotes")),
        target_chapter_id=str(meta.get("target_chapter_id") or ""),
        cutoff_chapter_index=cutoff_idx,
        causal_span_tokens=max(0, int(meta.get("causal_span_tokens") or 0)),
        causal_rationale=str(meta.get("causal_rationale") or ""),
        required_inference_steps=_str_tuple(meta.get("required_inference_steps")),
        anchor_ids=_str_tuple(meta.get("anchor_ids")),
        question_date=case.question_date,
        neon_audit_status=str(meta.get("neon_audit_status") or "pending"),
        neon_auditor_id=str(meta.get("neon_auditor_id") or ""),
        grading_rubric=str(meta.get("grading_rubric") or ""),
        metadata=dict(meta),
    )


def evaluate_external_case_causal_trap(case: ExternalMemoryCase, prediction: str) -> dict[str, Any]:
    """Run ``deterministic_causal_trap_check`` directly on a NovelBench ``ExternalMemoryCase``."""
    nb_case = external_case_to_novel_case(case)
    diag = deterministic_causal_trap_check(nb_case, prediction)
    diag["stage"] = nb_case.stage
    diag["novel_category"] = nb_case.category
    return diag


def format_novelbench_judge_expected(case: ExternalMemoryCase) -> str:
    """Return enriched rubric-aware reference text for ``DeepSeekJudge`` on NovelBench cases."""
    if not is_novelbench_external_case(case):
        return case.expected_answer
    nb_case = external_case_to_novel_case(case)
    if not (nb_case.acceptable_answers or nb_case.forbidden_wrong_answers or nb_case.grading_rubric or nb_case.causal_rationale):
        return case.expected_answer
    return nb_case.to_judge_item("", benchmark=case.benchmark, embed_strict_rubric=True).expected_answer


def compute_novelbench_breakdown(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Compute concise per-stage, per-category, and deterministic causal-trap breakdown for eval reports.

    Returns ``None`` when none of ``rows`` carry NovelBench stage/causal-trap fields so non-NovelBench
    reports remain unchanged.
    """
    novel_rows = [
        r for r in rows if ("stage" in r and r["stage"] is not None) or ("causal_trap_pass" in r)
    ]
    if not novel_rows:
        return None

    def _pct(num: int, den: int) -> float | None:
        return round(100.0 * num / den, 2) if den > 0 else None

    def _summarize_group(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(group)
        judged = [r for r in group if r.get("judge_correct") is not None]
        j_acc = _pct(sum(1 for r in judged if bool(r.get("judge_correct"))), len(judged)) if judged else None
        trap_rows = [r for r in group if r.get("causal_trap_pass") is not None]
        trap_rate = (
            _pct(sum(1 for r in trap_rows if bool(r.get("causal_trap_pass"))), len(trap_rows)) if trap_rows else None
        )
        forb_hits = sum(1 for r in group if bool(r.get("triggered_forbidden_traps")))
        det_hits = sum(1 for r in group if bool(r.get("det_contains")))
        return {
            "count": n,
            "judge_acc": j_acc,
            "deterministic_causal_trap_pass_rate": trap_rate,
            "forbidden_trap_triggered_count": forb_hits,
            "forbidden_trap_triggered_rate": _pct(forb_hits, n),
            "det_contains_pct": _pct(det_hits, n),
        }

    s1_rows = [r for r in novel_rows if int(r.get("stage") or 1) == 1]
    s2_rows = [r for r in novel_rows if int(r.get("stage") or 1) >= 2]
    s1_sum = _summarize_group(s1_rows) if s1_rows else None
    s2_sum = _summarize_group(s2_rows) if s2_rows else None
    all_sum = _summarize_group(novel_rows)

    by_stage: dict[str, dict[str, Any]] = {}
    if s1_sum is not None:
        by_stage["stage1"] = s1_sum
    if s2_sum is not None:
        by_stage["stage2"] = s2_sum

    by_cat_groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in novel_rows:
        cat_k = str(r.get("novel_category") or r.get("category") or "unknown")
        by_cat_groups.setdefault(cat_k, []).append(r)

    by_category: dict[str, dict[str, Any]] = {}
    for cat_k, grp in sorted(by_cat_groups.items()):
        c_sum = _summarize_group(grp)
        c_sum["stage"] = 2 if (cat_k in STAGE2_NEON_CAUSAL_CATEGORIES or int(grp[0].get("stage") or 1) >= 2) else 1
        by_category[cat_k] = c_sum

    return {
        "total_novel_cases": len(novel_rows),
        "stage1_count": len(s1_rows),
        "stage2_causal_count": len(s2_rows),
        "stage1_acc": s1_sum["judge_acc"] if s1_sum is not None else None,
        "stage2_causal_acc": s2_sum["judge_acc"] if s2_sum is not None else None,
        "stage1_trap_pass_rate": s1_sum["deterministic_causal_trap_pass_rate"] if s1_sum is not None else None,
        "stage2_causal_trap_pass_rate": s2_sum["deterministic_causal_trap_pass_rate"] if s2_sum is not None else None,
        "deterministic_causal_trap_pass_rate": all_sum["deterministic_causal_trap_pass_rate"],
        "forbidden_trap_triggered_count": all_sum["forbidden_trap_triggered_count"],
        "forbidden_trap_triggered_rate": all_sum["forbidden_trap_triggered_rate"],
        "by_stage": by_stage,
        "by_category": by_category,
    }


def extract_novel_leakage_blacklist(cases: Iterable[NovelBenchCase]) -> dict[str, Any]:
    """Extract book/author IDs, question hashes, and bilingual phrases for strict train/eval auditing."""
    book_ids: set[str] = set()
    author_ids: set[str] = set()
    q_hashes: set[str] = set()
    by_cell: dict[str, int] = {}
    phrases: set[str] = set()

    en_phrase_re = re.compile(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+\b")
    zh_phrase_re = re.compile(r"[\u4e00-\u9fff]{3,8}")

    total = 0
    for c in cases:
        total += 1
        book_ids.add(c.book_id)
        if c.author_id:
            author_ids.add(c.author_id)
        q_hashes.add(query_fingerprint(c.query))
        cell = f"{c.language}:{c.length_tier}"
        by_cell[cell] = by_cell.get(cell, 0) + 1
        for blob in (c.query, c.expected_answer):
            for m in en_phrase_re.findall(blob):
                phrases.add(m)
            for m in zh_phrase_re.findall(blob):
                phrases.add(m)

    return {
        "schema_version": NOVEL_BENCH_SCHEMA_VERSION,
        "benchmark": NOVEL_BENCH_NAME,
        "total_eval_cases": total,
        "eval_book_ids": sorted(book_ids),
        "eval_author_ids": sorted(author_ids),
        "by_cell": dict(sorted(by_cell.items())),
        "question_sha256_prefixes": sorted(q_hashes),
        "distinctive_phrases": sorted(phrases)[:5000],
    }


# ---------------------------------------------------------------------------
# Strict Causal Judge Wrapper around DeepSeekJudge
# ---------------------------------------------------------------------------


class NovelCausalJudge:
    """Strict causal-consequence LLM-as-a-Judge delegating transport to ``DeepSeekJudge``.

    Uses ``build_novel_causal_judge_prompt(...)`` so wrong-hand / amnesia / ungrounded-guess
    failures are explicitly graded against each case's ``forbidden_wrong_answers`` and
    ``causal_rationale``, with deterministic SHA-256 JSONL caching.
    """

    def __init__(
        self,
        deepseek_judge: DeepSeekJudge,
        *,
        cache_path: str | Path | None = None,
        enforce_forbidden_trap_veto: bool = False,
    ) -> None:
        self._judge = deepseek_judge
        self._enforce_trap_veto = bool(enforce_forbidden_trap_veto)
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self._cache_path is not None and self._cache_path.is_file():
            self._load_cache()

    def _load_cache(self) -> None:
        assert self._cache_path is not None
        with contextlib.suppress(OSError):
            for line in self._cache_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    obj = json.loads(line)
                    k = obj.get("cache_key")
                    if isinstance(k, str):
                        self._cache[k] = obj

    def _append_cache(self, cache_key: str, record: Mapping[str, Any]) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self._cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"cache_key": cache_key, **dict(record)}, ensure_ascii=False) + "\n")

    def _cache_key(self, case: NovelBenchCase, prediction: str, *, benchmark: str) -> str:
        payload = json.dumps(
            {
                "v": "novel_causal_v1",
                "model": getattr(self._judge, "model", DEFAULT_DEEPSEEK_MODEL),
                "benchmark": benchmark,
                "case_id": case.case_id,
                "category": case.category,
                "query": case.query,
                "expected_answer": case.expected_answer,
                "forbidden_wrong_answers": list(case.forbidden_wrong_answers),
                "causal_rationale": case.causal_rationale,
                "prediction": prediction,
                "veto": self._enforce_trap_veto,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def judge_one(
        self,
        case: NovelBenchCase,
        prediction: str,
        *,
        benchmark: str = NOVEL_BENCH_NAME,
    ) -> JudgeVerdict:
        ck = self._cache_key(case, prediction, benchmark=benchmark)
        with self._lock:
            cached = self._cache.get(ck)
            if cached is not None:
                return JudgeVerdict(
                    case_id=case.case_id,
                    benchmark=benchmark,
                    category=case.category,
                    correct=bool(cached["correct"]),
                    score=1.0 if bool(cached["correct"]) else 0.0,
                    reason=str(cached.get("reason", "")),
                    hallucinated=bool(cached.get("hallucinated", False)),
                    model=str(cached.get("model", getattr(self._judge, "model", DEFAULT_DEEPSEEK_MODEL))),
                    cached=True,
                )

        trap_diag = deterministic_causal_trap_check(case, prediction)
        if self._enforce_trap_veto and trap_diag["triggered_forbidden_traps"]:
            verdict = JudgeVerdict(
                case_id=case.case_id,
                benchmark=benchmark,
                category=case.category,
                correct=False,
                score=0.0,
                reason=f"Forbidden causal trap claimed: {', '.join(trap_diag['triggered_forbidden_traps'][:3])}",
                hallucinated=True,
                model=getattr(self._judge, "model", DEFAULT_DEEPSEEK_MODEL),
                cached=False,
                raw_response="deterministic_trap_veto",
            )
        else:
            sys_p, usr_p = build_novel_causal_judge_prompt(case, prediction)
            raw_text, _ = self._judge._call_chat_api(sys_p, usr_p)
            correct, hallucinated, reason = parse_judge_verdict_text(raw_text)
            verdict = JudgeVerdict(
                case_id=case.case_id,
                benchmark=benchmark,
                category=case.category,
                correct=correct,
                score=1.0 if correct else 0.0,
                reason=reason,
                hallucinated=hallucinated,
                model=getattr(self._judge, "model", DEFAULT_DEEPSEEK_MODEL),
                cached=False,
                raw_response=raw_text,
            )

        with self._lock:
            rec = verdict.to_dict()
            self._cache[ck] = rec
            self._append_cache(ck, rec)
        return verdict

    def judge_batch(
        self,
        cases: Sequence[NovelBenchCase],
        predictions: Sequence[str],
        *,
        benchmark: str = NOVEL_BENCH_NAME,
        max_workers: int = 8,
    ) -> list[JudgeVerdict]:
        if len(cases) != len(predictions):
            raise NovelBenchError(
                f"Length mismatch: {len(cases)} cases vs {len(predictions)} predictions"
            )
        if not cases:
            return []
        workers = max(1, min(int(max_workers), len(cases)))
        if workers == 1:
            return [self.judge_one(c, p, benchmark=benchmark) for c, p in zip(cases, predictions, strict=True)]

        results: list[JudgeVerdict | None] = [None] * len(cases)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(self.judge_one, c, p, benchmark=benchmark): idx
                for idx, (c, p) in enumerate(zip(cases, predictions, strict=True))
            }
            for fut in concurrent.futures.as_completed(fut_map):
                results[fut_map[fut]] = fut.result()
        return [r for r in results if r is not None]
