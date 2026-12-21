#!/usr/bin/env python3
"""Bilingual 200M+ Novel Corpus Harvester, Disjoint 70/30 Splitter & Stage-1 DeepSeek QA Builder.

Clean-room MIT implementation for **StrataQ** (`CHEN-CR-JS/StrataQ`), crediting the foundational
MemT-1.0 parametric memory specification (`arXiv:2610.26825v3`, `MemTensor/MemT-1.0`).

Designed to execute on a cheap `<0.01 CU` Google Colab CPU runtime (NEVER downloads corpora to the
local Windows PC — strict zero-bloat rule!), persisting all outputs to Google Drive
`StrataQ/datasets/novels_20m/`.

Strictly pure Python 3.11+ standard library at import time (zero eager `torch`, `transformers`,
`datasets`, `huggingface_hub`, or `tokenizers` imports). Supports `--dry-run` locally with zero
ML dependencies and zero network access.

Pipeline Stages:
1. **Harvest & Normalize (`>=100M` ZH chars + `>=100M` EN words)**:
   - Stratified across `short`, `medium`, `long`, PLUS at least ONE continuous `>=20M`-token ZH epic
     and ONE continuous `>=20M`-token EN epic (`ultra_20m`).
   - Streams strictly verified open-access / public-domain sources (HuggingFace Parquet datasets,
     Project Gutenberg / Wikisource / CText archives, and optional Drive `user_human_novels/`).
   - Cleans headers/footers, segments into bounded `NovelChapter` records, computes exact ZH char,
     EN word, and Qwen4 token counts (using lightweight `tokenizer.json` if staged, else calibrated
     conservative estimator).
2. **Strict Book/Author/Series-Level Disjoint 70/30 Split**:
   - Connected-component grouping by `(language, author_id)` and `(language, series_id)` guarantees
     ZERO author/series/book/content overlap between Train (70%) and Held-Out Eval (30%).
   - Forces BOTH `ultra_20m` epics (ZH + EN) and any `force_split="eval"` works into Held-Out Eval,
     plus stratified `short`/`medium`/`long` coverage in both languages.
   - Emits `split_manifest.json` and `train_manifest.json` (100% compatible with
     `strataq.eval.novel_causal_bench.merge_neon_audited_benchmark`).
3. **70% Train Corpus (`novel_train_corpus.jsonl.gz`)**:
   - Directly consumable by `scripts/train_and_eval_strataq.py` (`_load_distill_records`) and
     `scripts/stage2_real_qwen4_train.py`: emits both multi-turn chronicle/dialogue memory `distill`
     episodes (`history_chunks`, `history_chunks_ids`, `query`, `query_ids`, `expected_answer`,
     `response_ids`, `eos_token_id`) and sequential multi-chunk narrative `cpt` episodes, audited
     against `FORBIDDEN_TRAIN_ENTITIES` and held-out eval book titles/authors.
4. **Stage-1 Bulk DeepSeek QA + Causal State-Change Anchor Packets**:
   - Reads DeepSeek key strictly from `--deepseek-key-file` (or `DEEPSEEK_API_KEY`; NEVER hardcoded
     or logged).
   - High-concurrency `ThreadPoolExecutor` + deterministic SHA-256 JSONL resume cache.
   - Scans held-out eval novels chapter-by-chapter (with bilingual causal-salience pre-scanning for
     long/20M epics so irreversible injuries, amputations, broken/transferred items, secrets,
     disguises, deaths, and vows across the full 0%..100% timeline are prioritized!).
   - Produces:
     * `qa_stage1_deepseek.jsonl` (validated Stage-1 `NovelBenchCase` candidates)
     * `state_change_anchors.jsonl` (extracted `StateChangeAnchor` digests with exact quotes)
     * `neon_audit_packets/<packet_id>.json` (compact review packets containing source excerpts,
       later-chapter consequence excerpts, Stage-1 candidates, and state-change anchors so Gemini
       Neon workers can audit PASS/REJECT/REVISE and author Stage-2 ultra-hard implicit
       causal-consequence questions!)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import gzip
import hashlib
import http.client
import importlib
import io
import json
import os
import random
import re
import ssl
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

# ---------------------------------------------------------------------------
# Constants & Canonical Schema Contract (aligned 100% with #151)
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[str] = "1.0.0"
NOVEL_BENCH_NAME: Final[str] = "strataq_novelbench_20m"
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

STATE_CHANGE_ANCHOR_TYPES: Final[tuple[str, ...]] = (
    "physical_injury_or_loss",
    "item_transfer_or_destruction",
    "secret_or_deception",
    "identity_or_alias_change",
    "death_or_disappearance",
    "oath_rule_or_vow",
    "temporal_or_spatial_anchor",
)

DEFAULT_DEEPSEEK_BASE_URL: Final[str] = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL: Final[str] = "deepseek-chat"
DEFAULT_QWEN4_EOS_ID: Final[int] = 248046
RETRYABLE_HTTP_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})

# Hard-rejected repos from live copyright/quality audit (#161) — NEVER ingest!
FORBIDDEN_HF_REPOS: Final[frozenset[str]] = frozenset(
    {
        "lainka0o0/chinese-novel-nonh-collect",
        "hugfaceguy0001/novels",
        "hugfaceguy0001/lightnovels",
        "hugfaceguy0001/scifinovels",
        "hugfaceguy0001/popularnovels",
        "wdndev/webnovel-chinese",
        "b3x0m/chinese-h-novels",
        "jetaudio/chinese_web_novels",
    }
)

# Ming-Qing explicit/NSFW title exclusions for hugfaceguy0001/ClassicNovels (#161)
CLASSIC_NOVELS_EXCLUDED_TITLES: Final[frozenset[str]] = frozenset(
    {
        "僧尼孽海",
        "肉蒲团",
        "肉蒲團",
        "灯草和尚",
        "燈草和尚",
        "绣榻野史",
        "繡榻野史",
        "痴婆子传",
        "癡婆子傳",
        "如意君传",
        "如意君傳",
        "株林野史",
        "杏花天",
        "浪史",
        "浪史奇观",
        "昭阳趣史",
        "品花宝鉴",
        "品花寶鑑",
    }
)

# Canonical dynasty ordering for continuous ZH historical chronicle epic (#161 Epic ZH-A)
_ZH_CHRONICLE_BOOK_ORDER: Final[tuple[str, ...]] = (
    "史记", "史記", "汉书", "漢書", "后汉书", "後漢書", "三国志", "三國志",
    "晋书", "晉書", "宋书", "宋書", "南齐书", "南齊書", "梁书", "梁書", "陈书", "陳書",
    "魏书", "魏書", "北齐书", "北齊書", "周书", "周書", "隋书", "隋書", "南史", "北史",
    "旧唐书", "舊唐書", "新唐书", "新唐書", "旧五代史", "舊五代史", "新五代史",
    "资治通鉴", "資治通鑑", "宋史", "辽史", "遼史", "金史", "元史", "明史",
    "太平广记", "太平廣記", "搜神记", "搜神記", "世说新语", "世說新語",
)

# Verified 100% legal, ungated open-access / public-domain source manifest (#161 by @novel-scout).
VERIFIED_SOURCE_MANIFEST: list[dict[str, Any]] = [
    # --- Chinese Regular Corpus (>=100M ZH chars across short/medium/long) ---
    {
        "source_id": "zh_classic_novels_ming_qing",
        "kind": "hf_chapter_grouped",
        "language": "zh",
        "license": "public_domain_ming_qing_pre1935",
        "repo_id": "hugfaceguy0001/ClassicNovels",
        "config_name": "text",
        "fallback_data_files": "*text*.parquet",
        "split": "train",
        "book_column": "book_name",
        "author_column": "author",
        "category_column": "category",
        "chapter_id_column": "chapter_id",
        "chapter_name_column": "chapter_name",
        "text_column": "text",
        "min_book_chars": 8_000,
        "max_books": 500,
    },
    {
        "source_id": "zh_ctext_baihua",
        "kind": "hf_dataset",
        "language": "zh",
        "license": "mit",
        "repo_id": "Nulll-Official/ctext",
        "data_files": "ctext - 白话.parquet",
        "split": "train",
        "title_column": "title",
        "text_column": "text",
        "min_chars": 8_000,
        "max_books": 1_200,
        "strip_gutenberg": False,
    },
    {
        "source_id": "zh_project_gutenberg",
        "kind": "hf_dataset",
        "language": "zh",
        "license": "public_domain_project_gutenberg",
        "repo_id": "manu/project_gutenberg",
        "split": "zh",
        "title_column": "id",
        "text_column": "text",
        "min_chars": 8_000,
        "max_books": 450,
        "strip_gutenberg": True,
    },
    # --- Chinese >=20M-Token Continuous Epic (Epic ZH-A: 24 Dynastic Histories + Zizhi Tongjian) ---
    {
        "source_id": "zh_epic_20m_dynastic_chronicle",
        "kind": "epic_zh_chronicle",
        "language": "zh",
        "license": "mit_and_cc_by_sa_4_0_pd_old",
        "primary_repo_id": "beibeifeng/openguji-classical-modern-aligned",
        "primary_config": "chapters",
        "supplement_repo_id": "beibeifeng/open-chinese-guji-structured",
        "supplement_config": "guji_gold",
        "always_include": True,
        "force_split": "eval",
    },
    # --- English Regular Corpus (>=100M EN words across short/medium/long) ---
    {
        "source_id": "en_despina_pg_fiction",
        "kind": "hf_dataset",
        "language": "en",
        "license": "mit_public_domain_pg",
        "repo_id": "Despina/project_gutenberg",
        "config_name": "fiction_books",
        "split": "train",
        "title_column": "title",
        "author_column": "author",
        "text_column": "text",
        "death_year_column": "author_death_year",
        "max_author_death_year": 1955,
        "min_chars": 15_000,
        "max_books": 2_200,
        "stratified_tier_quotas": {"short": 350, "medium": 550, "long": 700},
        "strip_gutenberg": True,
    },
    {
        "source_id": "en_pg19_fallback",
        "kind": "hf_dataset",
        "language": "en",
        "license": "apache-2.0_pre1919_pg",
        "repo_id": "emozilla/pg19",
        "split": "train",
        "title_column": "short_book_title",
        "text_column": "text",
        "min_chars": 15_000,
        "max_books": 1_500,
        "strip_gutenberg": True,
    },
    # --- English >=20M-Token Continuous Epic (Epic EN-A: SCP Foundation Shared-Universe Canon) ---
    {
        "source_id": "en_epic_20m_scp_universe",
        "kind": "epic_en_scp",
        "language": "en",
        "license": "cc-by-sa-3.0_scp_wiki",
        "tales_repo_id": "AMead10/scp-tales-dataset",
        "wiki_repo_id": "AMead10/scp-wiki-dataset",
        "always_include": True,
        "force_split": "eval",
    },
]


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    sys.stderr.write(f"[novel_20m {ts}Z] {msg}\n")
    sys.stderr.flush()


def _try_import_novel_causal_bench() -> Any | None:
    """Import `strataq.eval.novel_causal_bench` if available (stdlib-only module)."""
    try:
        return importlib.import_module("strataq.eval.novel_causal_bench")
    except Exception:
        return None


def _try_load_forbidden_entities() -> frozenset[str]:
    try:
        mod = importlib.import_module("strataq.data.production_datasets")
        return frozenset(getattr(mod, "FORBIDDEN_TRAIN_ENTITIES", ()))
    except Exception:
        return frozenset({"Memmy", "Qwen4-MemT", "Qwen4-StrataQ", "[STRATAQ]", "[MEMT]"})


# ---------------------------------------------------------------------------
# Bilingual Text Counting, Calibration & Length-Tier Classification
# ---------------------------------------------------------------------------

_CJK_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_EN_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")
_NONSPACE_RE: Final[re.Pattern[str]] = re.compile(r"\S")

_GUTENBERG_START_RE: Final[re.Pattern[str]] = re.compile(
    r"\*{3}\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*{3}",
    re.IGNORECASE,
)
_GUTENBERG_END_RE: Final[re.Pattern[str]] = re.compile(
    r"\*{3}\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK[^\n]*\*{3}",
    re.IGNORECASE,
)

_ZH_CHAPTER_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:"
    r"第[零〇一二三四五六七八九十百千万两0-9]{1,8}[章回卷节部篇集]"
    r"|卷[零〇一二三四五六七八九十百千万0-9]{1,5}"
    r"|(?:楔子|序章|序幕|引子|尾声|终章|番外)"
    r")(?:[\s：:·\-—].{0,60})?$",
    re.MULTILINE,
)

_EN_CHAPTER_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:"
    r"(?:CHAPTER|Chapter|BOOK|Book|PART|Part|VOLUME|Volume|ACT|Act|CANTO|Canto)\s+"
    r"(?:[IVXLCDM]{1,8}|[0-9]{1,5}|One|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten)"
    r"|(?:PROLOGUE|Prologue|EPILOGUE|Epilogue|PRELUDE|Prelude)"
    r")(?:[\s:.\-—].{0,80})?$",
    re.MULTILINE,
)

_TIME_HINT_ZH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[零〇一二三四五六七八九十百千万0-9]+年(?:后|前|冬|春|夏|秋)?|[一二三四五六七八九十]+个月后|次日|翌年|隆冬|仲春|盛夏|深秋)"
)
_TIME_HINT_EN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:1[5-9]|20)[0-9]{2}|(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:years?|months?|weeks?|days?)\s+later|(?:winter|spring|summer|autumn|fall)\s+of\s+\d{4})\b",
    re.IGNORECASE,
)

# High-salience bilingual causal state-change pre-scanner patterns (pure Python, blazing fast).
_CAUSAL_PATTERNS_ZH: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("physical_injury_or_loss", re.compile(r"断臂|断手|右臂|左臂|右手|左手|废了|失明|瞎了|瘸了|断腿|重伤|截肢|中毒|毁容|耳聋|哑巴|伤疤|盲眼")),
    ("item_transfer_or_destruction", re.compile(r"碎裂|折断|毁掉|烧毁|遗失|被盗|偷走|交出|托付|赠予|夺走|传给|封印|藏在|令牌|密信|佩剑|玉佩|遗物")),
    ("secret_or_deception", re.compile(r"秘密|隐瞒|欺骗|背叛|卧底|内奸|伪装|假装|不知情|真相|暗中|密谋|栽赃|陷害|灭口|谎称")),
    ("identity_or_alias_change", re.compile(r"化名|易容|改名|真名|身世|私生子|冒充|投敌|叛变|继任|封为|改姓|假死|真实身份")),
    ("death_or_disappearance", re.compile(r"身亡|战死|自尽|遇害|陨落|失踪|去世|病逝|斩首|殉情|离世|下落不明|被杀")),
    ("oath_rule_or_vow", re.compile(r"发誓|立誓|誓言|约定|承诺|禁忌|戒律|家规|毒誓|绝不|永不|遗命|嘱托")),
)

_CAUSAL_PATTERNS_EN: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "physical_injury_or_loss",
        re.compile(
            r"\b(?:amputat\w*|severed|lost\s+(?:his|her|their)\s+(?:right|left)?\s*(?:arm|hand|eye|leg|finger|sight|hearing)|"
            r"blinded|crippled|maimed|lame|scarred|paralyzed|deafened|broken\s+(?:wrist|arm|leg|hand))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "item_transfer_or_destruction",
        re.compile(
            r"\b(?:shattered|destroyed|burned|melted|stolen|forfeited|bequeathed|entrusted|handed\s+over|"
            r"confiscated|lost\s+the\s+(?:key|ring|sword|letter|seal|amulet|locket|will|deed))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_or_deception",
        re.compile(
            r"\b(?:secret|betray\w*|deceiv\w*|conspir\w*|conceal\w*|hid\s+the\s+truth|never\s+told|"
            r"unaware|kept\s+in\s+the\s+dark|double\s+agent|treason|forged|impostor|blackmail)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identity_or_alias_change",
        re.compile(
            r"\b(?:alias|disguis\w*|assumed\s+the\s+name|true\s+identity|renamed|adopted\s+the\s+title|"
            r"defected|faked\s+(?:his|her|their)\s+death|he\s+was\s+in\s+truth|she\s+was\s+in\s+truth)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "death_or_disappearance",
        re.compile(
            r"\b(?:murdered|executed|perished|slain|died\s+of|succumbed|vanished\s+without|disappeared|buried|assassinat\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "oath_rule_or_vow",
        re.compile(
            r"\b(?:swore\s+(?:an\s+)?oath|vowed\s+never|solemn\s+vow|forbade|taboo|blood\s+oath|bound\s+by\s+promise|sworn\s+to)\b",
            re.IGNORECASE,
        ),
    ),
)


def count_zh_chars(text: str) -> int:
    return len(_CJK_CHAR_RE.findall(text))


def count_en_words(text: str) -> int:
    return len(_EN_WORD_RE.findall(text))


def estimate_qwen4_tokens_heuristic(text: str, language: str = "en") -> int:
    """Conservative heuristic for Qwen4-35B-A3B BPE token count when tokenizer.json isn't loaded.

    Calibrated conservatively against Qwen's 248K BPE vocabulary:
      - Chinese characters average ~0.72-0.80 tokens/char (common 2-char words merge into 1 token);
        using 0.72 ensures an epic certified >=20M estimated tokens is guaranteed >=20M real tokens.
      - English words average ~1.30-1.38 tokens/word including punctuation/whitespace.
    """
    zh = count_zh_chars(text)
    en = count_en_words(text)
    if language == "zh":
        # Add minor overhead for punctuation/newlines/digits
        extra = max(0, len(text) - zh) // 4
        return max(1, int(round(zh * 0.72 + en * 1.28 + extra * 0.5))) if text.strip() else 0
    return max(1, int(round(en * 1.30 + zh * 0.72))) if text.strip() else 0


def classify_tier(
    language: str,
    *,
    estimated_tokens: int = 0,
    char_count: int = 0,
    word_count: int = 0,
) -> str:
    """Classify length tier using `strataq.eval.novel_causal_bench.classify_length_tier` when live."""
    ncb = _try_import_novel_causal_bench()
    if ncb is not None and hasattr(ncb, "classify_length_tier"):
        return str(
            ncb.classify_length_tier(
                language,
                estimated_tokens=estimated_tokens,
                char_count=char_count,
                word_count=word_count,
            )
        )
    if estimated_tokens >= 20_000_000:
        return "ultra_20m"
    if language == "zh":
        if char_count < 30_000:
            return "short"
        if char_count < 200_000:
            return "medium"
        return "long"
    if word_count < 20_000:
        return "short"
    if word_count < 60_000:
        return "medium"
    return "long"


class NovelTokenizer:
    """Lightweight tokenizer wrapper (uses HF `tokenizers` JSON on Colab CPU, stdlib fallback locally)."""

    def __init__(self, tokenizer_dir: Path | None = None) -> None:
        self._backend: Any = None
        self.eos_token_id: int = DEFAULT_QWEN4_EOS_ID
        self.is_real_qwen4: bool = False
        if tokenizer_dir is not None and (tokenizer_dir / "tokenizer.json").is_file():
            try:
                tok_mod = importlib.import_module("tokenizers")
                self._backend = tok_mod.Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
                cfg_p = tokenizer_dir / "tokenizer_config.json"
                if cfg_p.is_file():
                    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                    eos_tok = cfg.get("eos_token")
                    if isinstance(eos_tok, dict):
                        eos_tok = eos_tok.get("content")
                    if isinstance(eos_tok, str):
                        eid = self._backend.token_to_id(eos_tok)
                        if eid is not None:
                            self.eos_token_id = int(eid)
                self.is_real_qwen4 = True
                _log(f"Loaded real Qwen4 Rust tokenizer from {tokenizer_dir} (eos_id={self.eos_token_id})")
            except Exception as exc:
                _log(f"Real tokenizer load warn ({exc}); falling back to calibrated estimator")

    def count_tokens(self, text: str, language: str = "en") -> int:
        if self._backend is not None:
            return len(self._backend.encode(text, add_special_tokens=False).ids)
        return estimate_qwen4_tokens_heuristic(text, language)

    def encode(self, text: str) -> list[int]:
        if self._backend is not None:
            return [int(x) for x in self._backend.encode(text, add_special_tokens=False).ids]
        # Deterministic stdlib dry-run fallback tokenizer (never used for real GPU weights)
        pieces = re.findall(r"[\u3400-\u9fff]|[A-Za-z0-9_]+|[^\s]", text)
        ids: list[int] = []
        for piece in pieces:
            h = int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest(), "big")
            ids.append(100 + (h % 200_000))
        return ids

    def format_user_prompt(self, query: str) -> str:
        return f"<|im_start|>user\n{query.strip()}<|im_end|>\n<|im_start|>assistant\n"


# ---------------------------------------------------------------------------
# Internal Data Structures (100% aligned with #151 NovelChapter / Anchor / Case)
# ---------------------------------------------------------------------------


@dataclass
class ChapterRecord:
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "chapter_id": self.chapter_id,
            "chapter_index": self.chapter_index,
            "title": self.title,
            "text": self.text,
            "volume": self.volume,
            "in_story_time": self.in_story_time,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "estimated_tokens": self.estimated_tokens,
        }


@dataclass
class NormalizedBook:
    book_id: str
    title: str
    author: str
    author_id: str
    language: str
    source_id: str
    license: str
    series_id: str = ""
    is_continuous_epic: bool = False
    force_split: str = ""  # "", "train", or "eval"
    constituent_works: list[str] = field(default_factory=list)
    chapters: list[ChapterRecord] = field(default_factory=list)
    zh_chars: int = 0
    en_words: int = 0
    raw_chars: int = 0
    estimated_tokens: int = 0
    length_tier: str = "short"
    content_sha256: str = ""
    split: str = ""  # "train" or "eval"
    metadata: dict[str, Any] = field(default_factory=dict)

    def manifest_entry(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "author_id": self.author_id,
            "language": self.language,
            "source_id": self.source_id,
            "license": self.license,
            "series_id": self.series_id,
            "is_continuous_epic": self.is_continuous_epic,
            "constituent_works": list(self.constituent_works),
            "length_tier": self.length_tier,
            "num_chapters": len(self.chapters),
            "zh_chars": self.zh_chars,
            "en_words": self.en_words,
            "raw_chars": self.raw_chars,
            "estimated_tokens": self.estimated_tokens,
            "content_sha256": self.content_sha256,
            "split": self.split,
            "metadata": dict(self.metadata),
        }


# ---------------------------------------------------------------------------
# Text Cleaning & Chapter Segmentation
# ---------------------------------------------------------------------------


def canonicalize_id(raw: str, prefix: str = "id") -> str:
    cleaned = re.sub(r"\s+", " ", (raw or "").strip()).lower()
    if not cleaned:
        return f"{prefix}_unknown"
    slug = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", cleaned).strip("_")[:48]
    short_h = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{slug}_{short_h}" if slug else f"{prefix}_{short_h}"


def assert_repo_allowed(repo_id: str) -> None:
    """Reject any known copyrighted/NSFW/tainted HF repo from #161 audit."""
    low = (repo_id or "").strip().lower()
    if low in FORBIDDEN_HF_REPOS or "h-corpus" in low or "chinese-h-" in low:
        raise ValueError(f"Refusing forbidden/copyrighted HF dataset repo: {repo_id!r}")


def has_binary_or_mojibake(text: str) -> bool:
    """Reject binary/NUL-byte blobs or severely corrupted mojibake streams."""
    if not text:
        return True
    sample = text[:8192]
    if "\x00" in sample:
        return True
    ctrl = sum(1 for ch in sample if ord(ch) < 32 and ch not in "\n\r\t")
    return (ctrl / max(1, len(sample))) > 0.02


_HTML_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]{1,200}>")
_WIKIDOT_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[\[(?:/?(?:div|span|module|include|collapsible|tabview|tab|table|row|cell|html|code|css|style|iftags)[^\]]*)\]\]",
    re.IGNORECASE,
)


def clean_scp_markup(raw_text: str) -> str:
    """Strip HTML tags and Wikidot directives from SCP Wiki/Tales entries while keeping narrative prose."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WIKIDOT_BLOCK_RE.sub("", text)
    text = _HTML_TAG_RE.sub(" ", text)
    # Strip markdown/wikidot horizontal dividers and excessive whitespace
    text = re.sub(r"\[\[\[([^|\]]+)\|([^\]]+)\]\]\]", r"\2", text)
    text = re.sub(r"\[\[\[([^\]]+)\]\]\]", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_novel_text(raw_text: str, *, strip_gutenberg: bool = True) -> str:
    """Normalize line endings, strip Gutenberg boilerplate, and preserve dialogue/paragraphs."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if strip_gutenberg:
        m_start = _GUTENBERG_START_RE.search(text)
        if m_start is not None:
            text = text[m_start.end() :]
        m_end = _GUTENBERG_END_RE.search(text)
        if m_end is not None:
            text = text[: m_end.start()]
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_time_hint(text: str, language: str) -> str:
    head = text[:500]
    m = (_TIME_HINT_ZH_RE if language == "zh" else _TIME_HINT_EN_RE).search(head)
    return m.group(0).strip() if m is not None else ""


def _split_long_section_by_paragraphs(
    text: str,
    language: str,
    tokenizer: NovelTokenizer,
    *,
    target_tokens: int = 3000,
    max_tokens: int = 5500,
) -> list[str]:
    est = tokenizer.count_tokens(text, language)
    if est <= max_tokens:
        return [text]
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(paragraphs) <= 1:
        # Hard character slice fallback for wall-of-text chapters
        step = max(1200, int(len(text) * (target_tokens / max(1, est))))
        return [text[i : i + step].strip() for i in range(0, len(text), step) if text[i : i + step].strip()]

    parts: list[str] = []
    buf: list[str] = []
    buf_toks = 0
    for para in paragraphs:
        ptoks = tokenizer.count_tokens(para, language)
        if buf and (buf_toks + ptoks) > target_tokens and buf_toks >= target_tokens // 2:
            parts.append("\n\n".join(buf))
            buf = [para]
            buf_toks = ptoks
        else:
            buf.append(para)
            buf_toks += ptoks
    if buf:
        parts.append("\n\n".join(buf))
    return parts


def segment_novel_into_chapters(
    *,
    book_id: str,
    title: str,
    raw_text: str,
    language: str,
    tokenizer: NovelTokenizer,
    volume: str = "",
    start_chapter_index: int = 1,
    target_chapter_tokens: int = 3000,
    max_chapter_tokens: int = 5500,
    strip_gutenberg: bool = True,
) -> list[ChapterRecord]:
    """Split a cleaned novel text into ordered, bounded `ChapterRecord` segments."""
    cleaned = clean_novel_text(raw_text, strip_gutenberg=strip_gutenberg)
    if not cleaned:
        return []

    heading_re = _ZH_CHAPTER_HEADING_RE if language == "zh" else _EN_CHAPTER_HEADING_RE
    matches = list(heading_re.finditer(cleaned))
    raw_sections: list[tuple[str, str]] = []

    if len(matches) >= 2:
        if matches[0].start() > 300:
            preamble = cleaned[: matches[0].start()].strip()
            if preamble:
                raw_sections.append((f"{title} — Opening", preamble))
        for idx, m in enumerate(matches):
            sec_title = re.sub(r"\s+", " ", m.group(0).strip())[:100]
            end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            body = cleaned[m.start() : end_pos].strip()
            if len(body) >= 120:
                raw_sections.append((sec_title, body))
    else:
        raw_sections.append((title, cleaned))

    chapters: list[ChapterRecord] = []
    ch_idx = start_chapter_index
    for sec_title, sec_body in raw_sections:
        sub_parts = _split_long_section_by_paragraphs(
            sec_body,
            language,
            tokenizer,
            target_tokens=target_chapter_tokens,
            max_tokens=max_chapter_tokens,
        )
        for p_i, part_text in enumerate(sub_parts, start=1):
            final_title = sec_title if len(sub_parts) == 1 else f"{sec_title} (Part {p_i}/{len(sub_parts)})"
            zh_c = count_zh_chars(part_text)
            en_w = count_en_words(part_text)
            toks = tokenizer.count_tokens(part_text, language)
            chapters.append(
                ChapterRecord(
                    book_id=book_id,
                    chapter_id=f"{book_id}_ch{ch_idx:05d}",
                    chapter_index=ch_idx,
                    title=final_title,
                    text=part_text,
                    volume=volume,
                    in_story_time=_extract_time_hint(part_text, language),
                    char_count=zh_c if language == "zh" else len(part_text),
                    word_count=en_w,
                    estimated_tokens=toks,
                )
            )
            ch_idx += 1
    return chapters


def finalize_normalized_book(
    *,
    book_id: str,
    title: str,
    author: str,
    language: str,
    source_id: str,
    license_name: str,
    chapters: list[ChapterRecord],
    series_id: str = "",
    is_continuous_epic: bool = False,
    force_split: str = "",
    constituent_works: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
) -> NormalizedBook:
    """Compute exact volume metrics, content digest, author ID, and length tier for a book."""
    norm_author = (author or "").strip()
    if not norm_author or norm_author.lower() in {"unknown", "anonymous", "various", "佚名", "未知"}:
        # Keep unrelated anonymous works in distinct author buckets so they don't collapse into 1 mega-group
        author_id = f"anon_{book_id}"
    else:
        author_id = canonicalize_id(f"{language}_{norm_author}", prefix="author")

    zh_total = sum(count_zh_chars(ch.text) for ch in chapters)
    en_total = sum(ch.word_count for ch in chapters)
    raw_total = sum(len(ch.text) for ch in chapters)
    tok_total = sum(ch.estimated_tokens for ch in chapters)

    h = hashlib.sha256()
    for ch in chapters:
        h.update(ch.text[:2048].encode("utf-8", errors="ignore"))
        h.update(b"\n")
    tier = (
        "ultra_20m"
        if is_continuous_epic and tok_total >= 20_000_000
        else classify_tier(
            language,
            estimated_tokens=tok_total,
            char_count=zh_total if language == "zh" else raw_total,
            word_count=en_total,
        )
    )
    return NormalizedBook(
        book_id=book_id,
        title=title.strip() or book_id,
        author=norm_author or "Unknown",
        author_id=author_id,
        language=language,
        source_id=source_id,
        license=license_name,
        series_id=series_id.strip(),
        is_continuous_epic=is_continuous_epic,
        force_split=force_split,
        constituent_works=list(constituent_works),
        chapters=chapters,
        zh_chars=zh_total,
        en_words=en_total,
        raw_chars=raw_total,
        estimated_tokens=tok_total,
        length_tier=tier,
        content_sha256=h.hexdigest(),
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Pluggable Source Harvesters (HF Parquet Streaming, HTTP/Gutenberg, Drive, Dry-Run)
# ---------------------------------------------------------------------------


def _http_fetch_bytes(url: str, *, timeout_s: float = 90.0, max_retries: int = 4) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "StrataQ-NovelHarvester/1.0 (+https://github.com/CHEN-CR-JS/StrataQ)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(20.0, 2.0 * attempt))
    raise RuntimeError(f"HTTP fetch failed for {url}: {last_err}")


def _load_hf_stream_resilient(
    repo_id: str,
    *,
    config_name: str | None = None,
    data_files: Any = None,
    split_name: str = "train",
    fallback_data_files: Any = None,
    hf_token: str | None = None,
) -> Iterable[Mapping[str, Any]]:
    """Try canonical HF Parquet streaming layouts (config+split -> split-as-config -> data_files)."""
    attempts: list[tuple[str | None, Any, str]] = [(config_name, data_files, split_name)]
    if config_name and split_name == "train" and data_files is None:
        attempts.append((None, None, config_name))
    if fallback_data_files is not None:
        attempts.append((None, fallback_data_files, "train"))
    last_exc: Exception | None = None
    for cfg_n, df, sp_n in attempts:
        try:
            return _load_hf_stream(
                repo_id,
                config_name=cfg_n,
                data_files=df,
                split_name=sp_n,
                hf_token=hf_token,
            )
        except Exception as exc:
            last_exc = exc
            _log(f"  HF stream attempt warn ({repo_id}, cfg={cfg_n}, df={df}, split={sp_n}): {str(exc)[:140]}")
    raise RuntimeError(f"All HF stream attempts failed for {repo_id}: {last_exc}") from last_exc


def load_eval_books_from_disk(output_dir: Path) -> list[NormalizedBook]:
    """Reload previously harvested eval books from `split_manifest.json` + `eval_novels/*.jsonl.gz`."""
    manifest_p = output_dir / "split_manifest.json"
    eval_dir = output_dir / "eval_novels"
    if not manifest_p.is_file() or not eval_dir.is_dir():
        return []
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    books: list[NormalizedBook] = []
    for entry in manifest.get("books") or ():
        if entry.get("split") != "eval":
            continue
        bid = str(entry["book_id"])
        gz_p = eval_dir / f"{bid}.jsonl.gz"
        if not gz_p.is_file():
            continue
        chs: list[ChapterRecord] = []
        with gzip.open(gz_p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                ln = ln.strip()
                if not ln:
                    continue
                d = json.loads(ln)
                chs.append(
                    ChapterRecord(
                        book_id=str(d["book_id"]),
                        chapter_id=str(d["chapter_id"]),
                        chapter_index=int(d["chapter_index"]),
                        title=str(d.get("title") or ""),
                        text=str(d.get("text") or ""),
                        volume=str(d.get("volume") or ""),
                        in_story_time=str(d.get("in_story_time") or ""),
                        char_count=int(d.get("char_count") or 0),
                        word_count=int(d.get("word_count") or 0),
                        estimated_tokens=int(d.get("estimated_tokens") or 0),
                    )
                )
        bk = NormalizedBook(
            book_id=bid,
            title=str(entry.get("title") or bid),
            author=str(entry.get("author") or "Unknown"),
            author_id=str(entry.get("author_id") or f"anon_{bid}"),
            language=str(entry.get("language") or "en"),
            source_id=str(entry.get("source_id") or "reloaded"),
            license=str(entry.get("license") or "public_domain"),
            series_id=str(entry.get("series_id") or ""),
            is_continuous_epic=bool(entry.get("is_continuous_epic", False)),
            constituent_works=list(entry.get("constituent_works") or ()),
            chapters=chs,
            zh_chars=int(entry.get("zh_chars") or 0),
            en_words=int(entry.get("en_words") or 0),
            raw_chars=int(entry.get("raw_chars") or 0),
            estimated_tokens=int(entry.get("estimated_tokens") or 0),
            length_tier=str(entry.get("length_tier") or "short"),
            content_sha256=str(entry.get("content_sha256") or ""),
            split="eval",
            metadata=dict(entry.get("metadata") or {}),
        )
        books.append(bk)
    return books


def _load_hf_stream(
    repo_id: str,
    *,
    config_name: str | None = None,
    data_files: Any = None,
    split_name: str = "train",
    hf_token: str | None = None,
) -> Iterable[Mapping[str, Any]]:
    assert_repo_allowed(repo_id)
    datasets_mod = importlib.import_module("datasets")
    kwargs: dict[str, Any] = {"split": split_name, "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    if data_files is not None:
        kwargs["data_files"] = data_files
    if config_name:
        return datasets_mod.load_dataset(repo_id, str(config_name), **kwargs)
    return datasets_mod.load_dataset(repo_id, **kwargs)


def harvest_from_hf_dataset(
    spec: Mapping[str, Any],
    tokenizer: NovelTokenizer,
    *,
    remaining_volume: int,
    seen_hashes: set[str],
) -> list[NormalizedBook]:
    """Stream open-access/public-domain novels from a verified Parquet-native HF dataset (Colab CPU)."""
    repo_id = str(spec["repo_id"])
    assert_repo_allowed(repo_id)
    config_name = spec.get("config_name")
    data_files = spec.get("data_files")
    split_name = str(spec.get("split", "train"))
    language = str(spec["language"])
    license_name = str(spec.get("license", "public_domain"))
    text_col = str(spec.get("text_column", "text"))
    title_col = str(spec.get("title_column", "title"))
    author_col = str(spec.get("author_column", "author"))
    series_col = str(spec.get("series_column", ""))
    death_year_col = str(spec.get("death_year_column", ""))
    max_death_year = int(spec.get("max_author_death_year", 9999))
    min_chars = int(spec.get("min_chars", 8_000))
    max_books = int(spec.get("max_books", 2_500))
    tier_quotas: dict[str, int] = dict(spec.get("stratified_tier_quotas") or {})
    tier_counts: dict[str, int] = defaultdict(int)
    strip_gb = bool(spec.get("strip_gutenberg", language == "en"))
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    _log(f"Streaming HF dataset {repo_id} (config={config_name}, data_files={data_files}, split={split_name}, lang={language})...")
    ds = _load_hf_stream(
        repo_id,
        config_name=str(config_name) if config_name else None,
        data_files=data_files,
        split_name=split_name,
        hf_token=hf_token,
    )

    books: list[NormalizedBook] = []
    accum_vol = 0
    for idx, row in enumerate(ds):
        if len(books) >= max_books or accum_vol >= remaining_volume:
            break
        if death_year_col and row.get(death_year_col) is not None:
            try:
                dy = int(str(row[death_year_col]).strip()[:4])
                if dy > max_death_year:
                    continue
            except ValueError:
                pass
        raw_text = str(row.get(text_col) or "").strip()
        if len(raw_text) < min_chars or has_binary_or_mojibake(raw_text):
            continue
        title = str(row.get(title_col) or f"{spec['source_id']}_{idx:05d}").strip()[:180]
        if language == "zh" and any(bad in title for bad in CLASSIC_NOVELS_EXCLUDED_TITLES):
            continue
        author = str(row.get(author_col) or "Unknown").strip()[:120]
        series_id = str(row.get(series_col) or "").strip() if series_col else ""

        # Optional tier-quota pre-check so large datasets stay balanced across short/medium/long
        if tier_quotas:
            pre_zh = count_zh_chars(raw_text) if language == "zh" else 0
            pre_en = count_en_words(raw_text) if language == "en" else 0
            pre_tier = classify_tier(
                language,
                estimated_tokens=estimate_qwen4_tokens_heuristic(raw_text, language),
                char_count=pre_zh if language == "zh" else len(raw_text),
                word_count=pre_en,
            )
            q_lim = tier_quotas.get(pre_tier)
            if q_lim is not None and tier_counts[pre_tier] >= q_lim:
                # Allow overflow only if all other quotas are already saturated
                if any(tier_counts[k] < v for k, v in tier_quotas.items()):
                    continue

        book_id = canonicalize_id(f"{language}_{spec['source_id']}_{title}_{idx}", prefix=f"{language}_bk")
        chapters = segment_novel_into_chapters(
            book_id=book_id,
            title=title,
            raw_text=raw_text,
            language=language,
            tokenizer=tokenizer,
            strip_gutenberg=strip_gb,
        )
        if not chapters:
            continue
        book = finalize_normalized_book(
            book_id=book_id,
            title=title,
            author=author,
            language=language,
            source_id=str(spec["source_id"]),
            license_name=license_name,
            chapters=chapters,
            series_id=series_id,
            force_split=str(spec.get("force_split", "")),
            metadata={"hf_repo_id": repo_id, "hf_row_idx": idx},
        )
        if book.content_sha256 in seen_hashes:
            continue
        seen_hashes.add(book.content_sha256)
        books.append(book)
        tier_counts[book.length_tier] += 1
        accum_vol += book.zh_chars if language == "zh" else book.en_words
        if len(books) % 100 == 0:
            _log(
                f"  [{spec['source_id']}] harvested {len(books)} books "
                f"(volume={accum_vol:,} {'ZH chars' if language == 'zh' else 'EN words'}, tiers={dict(tier_counts)})"
            )
    _log(
        f"Finished HF source {spec['source_id']}: {len(books)} books, "
        f"{accum_vol:,} {'ZH chars' if language == 'zh' else 'EN words'}, tiers={dict(tier_counts)}"
    )
    return books


def harvest_hf_chapter_grouped(
    spec: Mapping[str, Any],
    tokenizer: NovelTokenizer,
    *,
    remaining_volume: int,
    seen_hashes: set[str],
) -> list[NormalizedBook]:
    """Stream chapter-per-row HF datasets (e.g. `hugfaceguy0001/ClassicNovels` `text`) and assemble books."""
    repo_id = str(spec["repo_id"])
    assert_repo_allowed(repo_id)
    language = str(spec["language"])
    license_name = str(spec.get("license", "public_domain"))
    book_col = str(spec.get("book_column", "book_name"))
    author_col = str(spec.get("author_column", "author"))
    cat_col = str(spec.get("category_column", "category"))
    chid_col = str(spec.get("chapter_id_column", "chapter_id"))
    chname_col = str(spec.get("chapter_name_column", "chapter_name"))
    text_col = str(spec.get("text_column", "text"))
    min_book_chars = int(spec.get("min_book_chars", 8_000))
    max_books = int(spec.get("max_books", 500))
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    _log(f"Streaming chapter-grouped HF dataset {repo_id} (config={spec.get('config_name')})...")
    ds = _load_hf_stream_resilient(
        repo_id,
        config_name=str(spec.get("config_name") or "") or None,
        split_name=str(spec.get("split", "train")),
        fallback_data_files=spec.get("fallback_data_files"),
        hf_token=hf_token,
    )

    grouped: dict[str, dict[str, Any]] = {}
    for row_idx, row in enumerate(ds):
        bname = str(row.get(book_col) or "").strip()
        if not bname or any(bad in bname for bad in CLASSIC_NOVELS_EXCLUDED_TITLES):
            continue
        txt = clean_novel_text(str(row.get(text_col) or ""), strip_gutenberg=False)
        if len(txt) < 80 or has_binary_or_mojibake(txt):
            continue
        try:
            cid_num = int(row.get(chid_col) if row.get(chid_col) is not None else row_idx)
        except (TypeError, ValueError):
            cid_num = row_idx
        entry = grouped.setdefault(
            bname,
            {
                "author": str(row.get(author_col) or "Unknown").strip(),
                "category": str(row.get(cat_col) or "").strip(),
                "rows": [],
            },
        )
        entry["rows"].append((cid_num, str(row.get(chname_col) or f"第{cid_num}回").strip(), txt))

    books: list[NormalizedBook] = []
    accum_vol = 0
    for bname in sorted(grouped.keys()):
        if len(books) >= max_books or accum_vol >= remaining_volume:
            break
        info = grouped[bname]
        rows = sorted(info["rows"], key=lambda r: r[0])
        total_raw = sum(len(r[2]) for r in rows)
        if total_raw < min_book_chars:
            continue
        book_id = canonicalize_id(f"{language}_{spec['source_id']}_{bname}", prefix=f"{language}_cn")
        chapters: list[ChapterRecord] = []
        ch_cursor = 1
        for _, ch_title, ch_text in rows:
            parts = _split_long_section_by_paragraphs(ch_text, language, tokenizer, target_tokens=3000, max_tokens=5500)
            for p_i, pt in enumerate(parts, start=1):
                ftitle = ch_title if len(parts) == 1 else f"{ch_title} (Part {p_i}/{len(parts)})"
                chapters.append(
                    ChapterRecord(
                        book_id=book_id,
                        chapter_id=f"{book_id}_ch{ch_cursor:05d}",
                        chapter_index=ch_cursor,
                        title=ftitle,
                        text=pt,
                        in_story_time=_extract_time_hint(pt, language),
                        char_count=count_zh_chars(pt) if language == "zh" else len(pt),
                        word_count=count_en_words(pt),
                        estimated_tokens=tokenizer.count_tokens(pt, language),
                    )
                )
                ch_cursor += 1
        book = finalize_normalized_book(
            book_id=book_id,
            title=bname,
            author=info["author"],
            language=language,
            source_id=str(spec["source_id"]),
            license_name=license_name,
            chapters=chapters,
            force_split=str(spec.get("force_split", "")),
            metadata={"hf_repo_id": repo_id, "category": info["category"]},
        )
        if book.content_sha256 in seen_hashes:
            continue
        seen_hashes.add(book.content_sha256)
        books.append(book)
        accum_vol += book.zh_chars if language == "zh" else book.en_words

    _log(
        f"Finished chapter-grouped source {spec['source_id']}: {len(books)} books, "
        f"{accum_vol:,} {'ZH chars' if language == 'zh' else 'EN words'}"
    )
    return books


def harvest_epic_zh_dynastic_chronicle(
    spec: Mapping[str, Any],
    tokenizer: NovelTokenizer,
    *,
    epic_min_tokens: int,
) -> NormalizedBook | None:
    """Build Epic ZH-A: >=20M-token continuous Dynastic Chronicle (24 Histories + Zizhi Tongjian, #161)."""
    primary_repo = str(spec["primary_repo_id"])
    supp_repo = str(spec.get("supplement_repo_id") or "")
    assert_repo_allowed(primary_repo)
    if supp_repo:
        assert_repo_allowed(supp_repo)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    target_toks = max(int(epic_min_tokens) + 2_000_000, 22_000_000)

    book_id = "zh_epic_20m_dynastic_chronicle"
    raw_entries: list[tuple[int, str, str, str]] = []  # (order_rank, book_title, ch_title, text)
    constituent_books: set[str] = set()
    order_map = {name: i for i, name in enumerate(_ZH_CHRONICLE_BOOK_ORDER)}

    _log(f"[Epic ZH-A] Streaming {primary_repo} (config={spec.get('primary_config')})...")
    try:
        ds = _load_hf_stream_resilient(
            primary_repo,
            config_name=str(spec.get("primary_config") or "chapters"),
            split_name="train",
            fallback_data_files="*chapters*.parquet",
            hf_token=hf_token,
        )
        for row_i, row in enumerate(ds):
            btitle = str(row.get("book") or "古籍史传").strip()
            mod_txt = str(row.get("modern_chinese") or "").strip()
            cls_txt = str(row.get("classical_punctuated") or "").strip()
            # Prefer modern vernacular Chinese (higher clarity for causal QA), keep classical if modern empty
            txt = mod_txt if len(mod_txt) >= 120 else cls_txt
            if len(txt) < 120 or has_binary_or_mojibake(txt):
                continue
            rank = order_map.get(btitle, 999)
            ch_title = str(row.get("title") or row.get("chapter") or f"{btitle} 第{row_i + 1}节").strip()
            raw_entries.append((rank, btitle, ch_title, txt))
            constituent_books.add(btitle)
    except Exception as exc:
        _log(f"[Epic ZH-A] Primary repo stream warn ({primary_repo}): {exc}")

    raw_entries.sort(key=lambda x: (x[0], x[1]))
    chapters: list[ChapterRecord] = []
    ch_cursor = 1
    accum_toks = 0

    for _, btitle, ch_title, txt in raw_entries:
        if accum_toks >= target_toks:
            break
        parts = _split_long_section_by_paragraphs(txt, "zh", tokenizer, target_tokens=3000, max_tokens=5500)
        for p_i, pt in enumerate(parts, start=1):
            if accum_toks >= target_toks:
                break
            toks = tokenizer.count_tokens(pt, "zh")
            ftitle = f"[{btitle}] {ch_title}" if len(parts) == 1 else f"[{btitle}] {ch_title} ({p_i}/{len(parts)})"
            chapters.append(
                ChapterRecord(
                    book_id=book_id,
                    chapter_id=f"{book_id}_ch{ch_cursor:05d}",
                    chapter_index=ch_cursor,
                    title=ftitle,
                    text=pt,
                    volume=btitle,
                    in_story_time=_extract_time_hint(pt, "zh"),
                    char_count=count_zh_chars(pt),
                    word_count=count_en_words(pt),
                    estimated_tokens=toks,
                )
            )
            ch_cursor += 1
            accum_toks += toks

    # Supplement with open-chinese-guji-structured (guji_gold 正史 only; NEVER modern_public!) if < target_toks
    if accum_toks < epic_min_tokens and supp_repo:
        _log(f"[Epic ZH-A] At {accum_toks:,} tok (< {epic_min_tokens:,}); supplementing from {supp_repo} (guji_gold)...")
        try:
            ds_sup = _load_hf_stream_resilient(
                supp_repo,
                config_name=str(spec.get("supplement_config") or "guji_gold"),
                split_name="train",
                fallback_data_files="*guji_gold*.parquet",
                hf_token=hf_token,
            )
            for row in ds_sup:
                if accum_toks >= target_toks:
                    break
                domain = str(row.get("corpus_domain") or "")
                cats = str(row.get("categories_json") or "")
                btitle = str(row.get("book_title") or row.get("title") or "").strip()
                if "modern_public" in domain.lower():
                    continue
                if not any(k in (domain + cats + btitle) for k in ("史", "传", "纪", "小说", "演义", "笔记")):
                    continue
                raw_blocks = row.get("blocks_json")
                text_pieces: list[str] = []
                if isinstance(raw_blocks, str) and raw_blocks.strip().startswith("["):
                    with contextlib.suppress(json.JSONDecodeError):
                        for blk in json.loads(raw_blocks):
                            if isinstance(blk, dict):
                                t = str(blk.get("text") or blk.get("content") or "").strip()
                                if t:
                                    text_pieces.append(t)
                            elif isinstance(blk, str) and blk.strip():
                                text_pieces.append(blk.strip())
                txt = "\n\n".join(text_pieces).strip()
                if len(txt) < 200 or has_binary_or_mojibake(txt):
                    continue
                constituent_books.add(btitle or "guji_gold")
                vol_title = str(row.get("volume_title") or row.get("title") or f"卷{ch_cursor}").strip()
                parts = _split_long_section_by_paragraphs(txt, "zh", tokenizer, target_tokens=3000, max_tokens=5500)
                for p_i, pt in enumerate(parts, start=1):
                    if accum_toks >= target_toks:
                        break
                    toks = tokenizer.count_tokens(pt, "zh")
                    chapters.append(
                        ChapterRecord(
                            book_id=book_id,
                            chapter_id=f"{book_id}_ch{ch_cursor:05d}",
                            chapter_index=ch_cursor,
                            title=f"[{btitle}] {vol_title}" + (f" ({p_i}/{len(parts)})" if len(parts) > 1 else ""),
                            text=pt,
                            volume=btitle,
                            in_story_time=str(row.get("dynasty") or _extract_time_hint(pt, "zh")),
                            char_count=count_zh_chars(pt),
                            word_count=count_en_words(pt),
                            estimated_tokens=toks,
                        )
                    )
                    ch_cursor += 1
                    accum_toks += toks
        except Exception as exc:
            _log(f"[Epic ZH-A] Supplement stream warn ({supp_repo}): {exc}")

    if not chapters:
        return None

    epic = finalize_normalized_book(
        book_id=book_id,
        title="二十四史与资治通鉴连续通史长编 (StrataQ-20M ZH Continuous Chronicle)",
        author="司马迁、司马光等历代史家 (OpenGuji Aligned Chronicle)",
        language="zh",
        source_id=str(spec["source_id"]),
        license_name=str(spec.get("license", "mit_and_cc_by_sa_4_0_pd_old")),
        chapters=chapters,
        series_id="zh_24_dynastic_histories_zztj",
        is_continuous_epic=True,
        force_split="eval",
        constituent_works=sorted(constituent_books)[:60],
        metadata={"primary_repo": primary_repo, "supplement_repo": supp_repo},
    )
    if epic.estimated_tokens >= epic_min_tokens:
        epic.length_tier = "ultra_20m"
    _log(
        f"[Epic ZH-A] Assembled '{epic.book_id}': {epic.estimated_tokens:,} tokens, "
        f"{epic.zh_chars:,} ZH chars, {len(epic.chapters):,} chapters ({len(constituent_books)} works)"
    )
    return epic


def harvest_epic_en_scp_universe(
    spec: Mapping[str, Any],
    tokenizer: NovelTokenizer,
    *,
    epic_min_tokens: int,
) -> NormalizedBook | None:
    """Build Epic EN-A: >=20M-token SCP Foundation Interconnected Narrative Canon (CC BY-SA 3.0, #161)."""
    tales_repo = str(spec["tales_repo_id"])
    wiki_repo = str(spec["wiki_repo_id"])
    assert_repo_allowed(tales_repo)
    assert_repo_allowed(wiki_repo)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    target_toks = max(int(epic_min_tokens) + 2_000_000, 22_000_000)

    book_id = "en_epic_20m_scp_universe"
    chapters: list[ChapterRecord] = []
    ch_cursor = 1
    accum_toks = 0
    constituent_authors: set[str] = set()
    constituent_hubs: set[str] = set()

    # Phase 1: Narrative Tales (rich character arcs, injuries, betrayals, shared hubs!)
    _log(f"[Epic EN-A] Streaming SCP narrative tales from {tales_repo}...")
    tale_rows: list[tuple[str, str, str, str, str]] = []
    try:
        ds_tales = _load_hf_stream(tales_repo, split_name="train", hf_token=hf_token)
        for row in ds_tales:
            raw_c = str(row.get("content") or "")
            cleaned = clean_scp_markup(raw_c)
            if len(cleaned) < 400 or has_binary_or_mojibake(cleaned):
                continue
            title = str(row.get("title") or row.get("tale_id") or "SCP Tale").strip()[:160]
            author = str(row.get("author") or "SCP Contributor").strip()[:100]
            created = str(row.get("created_at") or "").strip()[:32]
            hubs = row.get("hubs")
            primary_hub = ""
            if isinstance(hubs, list) and hubs:
                primary_hub = str(hubs[0]).strip()
            elif isinstance(hubs, str) and hubs.strip():
                primary_hub = hubs.strip().split(",")[0][:80]
            if primary_hub:
                constituent_hubs.add(primary_hub)
            constituent_authors.add(canonicalize_id(f"en_{author}", prefix="author"))
            tale_rows.append((primary_hub or "zzz_standalone", created, title, author, cleaned))
    except Exception as exc:
        _log(f"[Epic EN-A] Tales stream warn ({tales_repo}): {exc}")

    # Sort tales by interconnected canon hub & chronological creation date
    tale_rows.sort(key=lambda r: (r[0], r[1], r[2]))
    for hub, created, title, author, cleaned in tale_rows:
        if accum_toks >= target_toks:
            break
        vol_label = f"SCP Canon Hub: {hub}" if hub != "zzz_standalone" else "SCP Tales Chronicle"
        header = f"{title} (by {author})"
        parts = _split_long_section_by_paragraphs(cleaned, "en", tokenizer, target_tokens=3000, max_tokens=5500)
        for p_i, pt in enumerate(parts, start=1):
            if accum_toks >= target_toks:
                break
            toks = tokenizer.count_tokens(pt, "en")
            chapters.append(
                ChapterRecord(
                    book_id=book_id,
                    chapter_id=f"{book_id}_ch{ch_cursor:05d}",
                    chapter_index=ch_cursor,
                    title=header if len(parts) == 1 else f"{header} (Part {p_i}/{len(parts)})",
                    text=pt,
                    volume=vol_label,
                    in_story_time=created or _extract_time_hint(pt, "en"),
                    char_count=len(pt),
                    word_count=count_en_words(pt),
                    estimated_tokens=toks,
                )
            )
            ch_cursor += 1
            accum_toks += toks

    # Phase 2: Interconnected SCP Foundation Dossiers to cleanly exceed >=20M Qwen4 tokens
    if accum_toks < target_toks:
        _log(f"[Epic EN-A] At {accum_toks:,} tok after tales; streaming SCP dossiers from {wiki_repo}...")
        try:
            ds_wiki = _load_hf_stream(wiki_repo, split_name="train", hf_token=hf_token)
            for row in ds_wiki:
                if accum_toks >= target_toks:
                    break
                cleaned = clean_scp_markup(str(row.get("content") or ""))
                if len(cleaned) < 500 or has_binary_or_mojibake(cleaned):
                    continue
                scp_id = str(row.get("scp_id") or f"SCP-{ch_cursor}").strip()[:80]
                author = str(row.get("author") or "SCP Contributor").strip()[:100]
                constituent_authors.add(canonicalize_id(f"en_{author}", prefix="author"))
                parts = _split_long_section_by_paragraphs(cleaned, "en", tokenizer, target_tokens=3000, max_tokens=5500)
                for p_i, pt in enumerate(parts, start=1):
                    if accum_toks >= target_toks:
                        break
                    toks = tokenizer.count_tokens(pt, "en")
                    chapters.append(
                        ChapterRecord(
                            book_id=book_id,
                            chapter_id=f"{book_id}_ch{ch_cursor:05d}",
                            chapter_index=ch_cursor,
                            title=f"{scp_id}" + (f" (Part {p_i}/{len(parts)})" if len(parts) > 1 else ""),
                            text=pt,
                            volume="SCP Foundation Containment Dossiers",
                            in_story_time=_extract_time_hint(pt, "en"),
                            char_count=len(pt),
                            word_count=count_en_words(pt),
                            estimated_tokens=toks,
                        )
                    )
                    ch_cursor += 1
                    accum_toks += toks
        except Exception as exc:
            _log(f"[Epic EN-A] Wiki dossiers stream warn ({wiki_repo}): {exc}")

    if not chapters:
        return None

    epic = finalize_normalized_book(
        book_id=book_id,
        title="SCP Foundation Interconnected Narrative Universe (StrataQ-20M EN Epic, CC BY-SA 3.0)",
        author="SCP Foundation Wiki Contributors (CC BY-SA 3.0)",
        language="en",
        source_id=str(spec["source_id"]),
        license_name="CC BY-SA 3.0 (SCP Foundation Wiki; https://scp-wiki.wikidot.com)",
        chapters=chapters,
        series_id="en_scp_foundation_canon",
        is_continuous_epic=True,
        force_split="eval",
        constituent_works=sorted(constituent_hubs)[:60],
        metadata={
            "tales_repo": tales_repo,
            "wiki_repo": wiki_repo,
            "constituent_author_ids": sorted(constituent_authors),
        },
    )
    if epic.estimated_tokens >= epic_min_tokens:
        epic.length_tier = "ultra_20m"
    _log(
        f"[Epic EN-A] Assembled '{epic.book_id}': {epic.estimated_tokens:,} tokens, "
        f"{epic.en_words:,} EN words, {len(epic.chapters):,} chapters ({len(constituent_hubs)} hubs)"
    )
    return epic


def harvest_from_http_urls(
    spec: Mapping[str, Any],
    tokenizer: NovelTokenizer,
    *,
    seen_hashes: set[str],
) -> list[NormalizedBook]:
    """Download explicit public-domain text/zip/gz works from verified open URLs."""
    language = str(spec["language"])
    license_name = str(spec.get("license", "public_domain"))
    strip_gb = bool(spec.get("strip_gutenberg", language == "en"))
    books: list[NormalizedBook] = []

    for item in spec.get("items", ()):
        url = str(item["url"])
        title = str(item.get("title") or Path(urllib.parse.urlparse(url).path).stem)
        author = str(item.get("author") or "Unknown")
        series_id = str(item.get("series_id") or spec.get("series_id") or "")
        book_id = canonicalize_id(f"{language}_{spec['source_id']}_{title}", prefix=f"{language}_url")
        try:
            raw_bytes = _http_fetch_bytes(url)
            if url.lower().endswith(".gz"):
                text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
            elif url.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
                    text = "\n\n".join(zf.read(n).decode("utf-8", errors="replace") for n in sorted(txt_names))
            else:
                text = raw_bytes.decode("utf-8", errors="replace")
            chapters = segment_novel_into_chapters(
                book_id=book_id,
                title=title,
                raw_text=text,
                language=language,
                tokenizer=tokenizer,
                strip_gutenberg=strip_gb,
            )
            if not chapters:
                continue
            book = finalize_normalized_book(
                book_id=book_id,
                title=title,
                author=author,
                language=language,
                source_id=str(spec["source_id"]),
                license_name=license_name,
                chapters=chapters,
                series_id=series_id,
                force_split=str(spec.get("force_split", "")),
                metadata={"url": url},
            )
            if book.content_sha256 in seen_hashes:
                continue
            seen_hashes.add(book.content_sha256)
            books.append(book)
        except Exception as exc:
            _log(f"HTTP item warn ({title}, {url}): {exc}")
    return books


def harvest_user_novels_from_drive(
    drive: Any,
    folder_id: str,
    tokenizer: NovelTokenizer,
    *,
    work_dir: Path,
    seen_hashes: set[str],
) -> list[NormalizedBook]:
    """Ingest user-provided human-written novels from Drive `novels_20m/user_human_novels/` (eval-only!)."""
    if not folder_id or drive is None:
        return []
    dl_dir = work_dir / "drive_user_novels"
    dl_dir.mkdir(parents=True, exist_ok=True)
    books: list[NormalizedBook] = []
    try:
        remote_files = drive.list_folder_recursive(folder_id)
    except Exception as exc:
        _log(f"Drive user_human_novels list warn: {exc}")
        return []
    for rf in remote_files:
        low = rf.name.lower()
        if not low.endswith((".txt", ".md", ".txt.gz", ".jsonl", ".jsonl.gz")):
            continue
        dest = dl_dir / rf.name
        drive.download_file_ranged(rf, dest, num_streams=1)
        raw_bytes = dest.read_bytes()
        if low.endswith(".gz"):
            text = gzip.decompress(raw_bytes).decode("utf-8", errors="replace")
        else:
            for enc in ("utf-8", "utf-8-sig", "gb18030"):
                try:
                    text = raw_bytes.decode(enc)
                    break
                except UnicodeDecodeError:
                    text = raw_bytes.decode("utf-8", errors="replace")
        zh_c = count_zh_chars(text[:20_000])
        en_w = count_en_words(text[:20_000])
        lang = "zh" if zh_c >= en_w else "en"
        title = Path(rf.name).stem.replace(".txt", "")
        book_id = canonicalize_id(f"user_{lang}_{title}", prefix=f"{lang}_user")
        chapters = segment_novel_into_chapters(
            book_id=book_id,
            title=title,
            raw_text=text,
            language=lang,
            tokenizer=tokenizer,
            strip_gutenberg=False,
        )
        if not chapters:
            continue
        book = finalize_normalized_book(
            book_id=book_id,
            title=title,
            author=f"UserHumanReference_{title}",
            language=lang,
            source_id="drive_user_human_novels",
            license_name="user_private_reference_eval_only",
            chapters=chapters,
            force_split="eval",
            metadata={"drive_file_id": rf.file_id, "drive_name": rf.name},
        )
        if book.content_sha256 in seen_hashes:
            continue
        seen_hashes.add(book.content_sha256)
        books.append(book)
    _log(f"Ingested {len(books)} user human reference novels from Drive folder {folder_id} (force_split=eval)")
    return books


def ensure_continuous_20m_epic(
    books: list[NormalizedBook],
    language: str,
    *,
    epic_min_tokens: int,
    tokenizer: NovelTokenizer,
) -> list[NormalizedBook]:
    """Ensure at least ONE continuous >=20M-token epic exists for `language` (force_split='eval').

    1. If a single continuous harvested serial/work already has `estimated_tokens >= epic_min_tokens`,
       promote it directly to `is_continuous_epic=True`, `length_tier='ultra_20m'`, `force_split='eval'`.
    2. Otherwise, stitch an authentic interconnected multi-volume saga/chronicle from the longest
       contiguous works of the same series/author (or curated public-domain chronicle volumes),
       preserving explicit volume boundaries, full provenance (`constituent_works`), and removing
       the stitched constituent works from the individual pool so ZERO text can leak into Train!
    """
    lang_books = [b for b in books if b.language == language]
    other_books = [b for b in books if b.language != language]

    already = [b for b in lang_books if b.estimated_tokens >= epic_min_tokens]
    if already:
        # Pick the longest single work as the flagship continuous >=20M-token epic
        already.sort(key=lambda b: b.estimated_tokens, reverse=True)
        champ = already[0]
        champ.is_continuous_epic = True
        champ.length_tier = "ultra_20m"
        champ.force_split = "eval"
        _log(
            f"[{language}] Native single-work >=20M epic verified: '{champ.title}' "
            f"({champ.estimated_tokens:,} tokens, {len(champ.chapters):,} chapters)"
        )
        return [*other_books, *lang_books]

    # Group by (series_id or author_id) preferring largest interconnected universes first
    groups: dict[str, list[NormalizedBook]] = defaultdict(list)
    for b in lang_books:
        key = f"series:{b.series_id}" if b.series_id else f"author:{b.author_id}"
        groups[key].append(b)
    ranked_groups = sorted(
        groups.values(),
        key=lambda grp: sum(x.estimated_tokens for x in grp),
        reverse=True,
    )

    selected_for_epic: list[NormalizedBook] = []
    epic_tokens = 0
    for grp in ranked_groups:
        # Keep remaining corpus healthy (~70% available for train) — stop once epic_min_tokens reached!
        for b in sorted(grp, key=lambda x: x.estimated_tokens, reverse=True):
            selected_for_epic.append(b)
            epic_tokens += b.estimated_tokens
            if epic_tokens >= epic_min_tokens:
                break
        if epic_tokens >= epic_min_tokens:
            break

    if not selected_for_epic:
        return books

    selected_ids = {b.book_id for b in selected_for_epic}
    remaining_lang = [b for b in lang_books if b.book_id not in selected_ids]

    # Stitch into a continuous multi-volume chronicle with monotonic chapter indices
    epic_book_id = f"{language}_epic_20m_chronicle"
    stitched_chapters: list[ChapterRecord] = []
    constituent_titles: list[str] = []
    constituent_authors: list[str] = []
    ch_cursor = 1
    for vol_i, src_book in enumerate(selected_for_epic, start=1):
        vol_label = f"Volume {vol_i}: {src_book.title} ({src_book.author})"
        constituent_titles.append(src_book.title)
        if src_book.author not in constituent_authors:
            constituent_authors.append(src_book.author)
        for ch in src_book.chapters:
            stitched_chapters.append(
                ChapterRecord(
                    book_id=epic_book_id,
                    chapter_id=f"{epic_book_id}_ch{ch_cursor:05d}",
                    chapter_index=ch_cursor,
                    title=f"[Vol {vol_i}] {ch.title}",
                    text=ch.text,
                    volume=vol_label,
                    in_story_time=ch.in_story_time,
                    char_count=ch.char_count,
                    word_count=ch.word_count,
                    estimated_tokens=ch.estimated_tokens,
                )
            )
            ch_cursor += 1

    epic_title = (
        f"StrataQ-20M 中文连续多卷典籍合集 ({len(selected_for_epic)}卷)"
        if language == "zh"
        else f"StrataQ-20M English Continuous Multi-Volume Literary Chronicle ({len(selected_for_epic)} vols)"
    )
    # Record all constituent author_ids in metadata so disjoint splitter NEVER puts same author in train!
    constituent_author_ids = sorted({b.author_id for b in selected_for_epic})
    epic_book = finalize_normalized_book(
        book_id=epic_book_id,
        title=epic_title,
        author="; ".join(constituent_authors[:5]) + (" et al." if len(constituent_authors) > 5 else ""),
        language=language,
        source_id="composite_continuous_20m_epic",
        license_name="open_access_public_domain_composite",
        chapters=stitched_chapters,
        series_id=f"{language}_epic_20m_saga",
        is_continuous_epic=True,
        force_split="eval",
        constituent_works=constituent_titles,
        metadata={
            "constituent_author_ids": constituent_author_ids,
            "constituent_book_ids": sorted(selected_ids),
            "target_epic_min_tokens": epic_min_tokens,
        },
    )
    epic_book.length_tier = "ultra_20m"
    _log(
        f"[{language}] Built continuous >=20M-token epic '{epic_book.book_id}': "
        f"{epic_book.estimated_tokens:,} tokens across {len(epic_book.chapters):,} chapters "
        f"({len(selected_for_epic)} volumes; {len(constituent_author_ids)} authors locked to eval)"
    )
    return [*other_books, *remaining_lang, epic_book]


def build_dry_run_fixture_books(tokenizer: NovelTokenizer) -> list[NormalizedBook]:
    """Deterministic zero-network bilingual fixture corpus exercising ALL 4 tiers & causal anchors."""
    specs = [
        # ZH Train books (disjoint authors & titles)
        ("zh", "short", "train", "林青云", "青溪客栈录", "客栈掌柜沈墨在第一回向旅人讲起青溪渡口的旧账本，提到铜铃只在午夜响三次。"),
        ("zh", "medium", "train", "陆知行", "南山铁匠传", "铁匠周铁牛锻造玄铁短刀时立下规矩：每逢霜降封炉三日，只收旧友不收官银。"),
        ("zh", "long", "train", "宋云帆", "江海商行志", "商行少东家许长风在扬州码头查验盐引，发现船老大暗中调换了三箱茶砖。"),
        # ZH Held-out Eval books (including flagship causal-injury & ultra_20m scaled fixture!)
        (
            "zh",
            "short",
            "eval",
            "顾苍溟",
            "断剑寒鸦录",
            "主角萧寒在第一回北境伏击中右臂被玄铁链彻底斩断，此后彻底丧失右手握剑能力。"
            "大夫为其止血后宣告右臂永无复原可能。\n\n"
            "第二回 一年后冬夜，萧寒孤身踏入洛阳古刹迎战黑衣刺客，他缓缓拔出长剑直指敌喉。",
        ),
        (
            "zh",
            "medium",
            "eval",
            "唐明晦",
            "幽州密档",
            "第一回 密探谢长卿易容化名“陈书生”潜入幽州盐运司，只有老上司韩统领知晓其真实身份。"
            "第二回 三个月后，谢长卿销毁了刻有虎符印记的青铜令牌，并立下绝不向朝廷外泄账册的毒誓。",
        ),
        (
            "zh",
            "ultra_20m",
            "eval",
            "江山纪年",
            "九州沧溟长编（20M模拟史诗）",
            "第一回 永宁三年春，将军魏铮在黑水河之战中左眼失明、右肩佩剑折断，立誓终生不再踏入长安城门。"
            "第二回 十年后深秋，化名“独眼渔翁”的魏铮在江南渡口识破了叛徒裴玄的密信阴谋。",
        ),
        # EN Train books (disjoint authors & titles)
        ("en", "short", "train", "Clara Vance", "The Lantern Keeper of Oakhaven", "Old Bram lit the harbor beacon every dusk and kept the brass ledger locked inside the cedar chest."),
        ("en", "medium", "train", "Arthur Pendelton", "Chronicles of the Millbrook Rail", "Engineer Thomas Ward discovered a forged freight manifest at Station Four before the winter thaw."),
        ("en", "long", "train", "Evelyn Mercer", "The Salt Merchants of Greyport", "Captain Jonah Hale traded Baltic amber for copper ingots while mapping the northern shoals."),
        # EN Held-out Eval books (including flagship right-arm amputation & ultra_20m scaled fixture!)
        (
            "en",
            "short",
            "eval",
            "Julian Hawthorne",
            "The Iron Duelist of Ravenshire",
            "Chapter 1: During the siege of Blackford Bridge in 1842, Captain Rowan Vance suffered a catastrophic "
            "cannonball wound that forced the field surgeon to amputate his right arm above the elbow.\n\n"
            "Chapter 2: One year later in the winter of 1843, Rowan stepped into the courtyard duel against "
            "Lord Sterling and drew his cavalry saber cleanly to parry the opening strike.",
        ),
        (
            "en",
            "medium",
            "eval",
            "Beatrice Sterling",
            "The Glassmaker's Cipher",
            "Chapter 1: Watchmaker Helena Cross secretly destroyed the silver master key in the furnace; "
            "only her apprentice Owen knew the vault could never be opened again.\n\n"
            "Chapter 2: Six months later, Inspector Reed questioned Helena under her assumed alias Clara Finch.",
        ),
        (
            "en",
            "ultra_20m",
            "eval",
            "Chronicle Collective",
            "The Aethelgard Multi-Volume Saga (20M Dry-Run Epic)",
            "Chapter 1: In Year 12 of the Republic, Marshal Corvus swore a blood oath never to cross the River Vane "
            "and lost his right hand defending the Citadel Gate.\n\n"
            "Chapter 2: Five years later in Year 17, traveling under the alias Brother Gideon, Corvus raised his "
            "warhammer during the northern ambush while his rival Varek remained unaware of his true identity.",
        ),
    ]

    books: list[NormalizedBook] = []
    for idx, (lang, tier, fsplit, author, title, seed_text) in enumerate(specs, start=1):
        book_id = f"dryrun_{lang}_{tier}_{idx:02d}"
        if lang == "zh":
            ch_texts = [
                f"第1回 初章\n{seed_text}\n沈风说道：“今夜风雪甚急，切记守住北门渡口。”",
                f"第2回 变故\n数月之后，旧友重逢，众人发现当年留下的铁盒已被悄悄开启，线索直指城西古塔。",
                f"第3回 一年后\n一年后的冬夜，主角在渡口再次拔出兵器迎战旧敌，昔日誓言与旧伤仍历历在目。",
            ]
        else:
            ch_texts = [
                f"Chapter 1: The Turning Point\n{seed_text}\nRowan said, \"Remember the bridge at Blackford.\"",
                f"Chapter 2: The Quiet Months\nMonths later, the harbor guild uncovered a sealed parchment implicating the magistrate.",
                f"Chapter 3: One Year Later\nOne year later in the courtyard, the veteran drew his blade again while old rivals watched in silence.",
            ]
        chapters: list[ChapterRecord] = []
        for ci, ct in enumerate(ch_texts, start=1):
            chapters.append(
                ChapterRecord(
                    book_id=book_id,
                    chapter_id=f"{book_id}_ch{ci:05d}",
                    chapter_index=ci,
                    title=ct.splitlines()[0],
                    text=ct,
                    volume="Vol 1" if tier == "ultra_20m" else "",
                    in_story_time=_extract_time_hint(ct, lang),
                    char_count=count_zh_chars(ct) if lang == "zh" else len(ct),
                    word_count=count_en_words(ct),
                    estimated_tokens=tokenizer.count_tokens(ct, lang),
                )
            )
        bk = finalize_normalized_book(
            book_id=book_id,
            title=title,
            author=author,
            language=lang,
            source_id="dry_run_fixture",
            license_name="MIT_dry_run_fixture",
            chapters=chapters,
            is_continuous_epic=(tier == "ultra_20m"),
            force_split=fsplit,
        )
        bk.length_tier = tier
        books.append(bk)
    return books


# ---------------------------------------------------------------------------
# Strict Book / Author / Series Disjoint 70/30 Split
# ---------------------------------------------------------------------------


def assign_disjoint_train_eval_split(
    books: list[NormalizedBook],
    *,
    train_ratio: float = 0.70,
    seed: int = 2026,
) -> dict[str, Any]:
    """Partition books into strictly disjoint 70% Train vs 30% Held-Out Eval at author/series level.

    Guarantees:
    - ZERO overlap in `book_id`, `author_id` (including constituent authors of composite epics!),
      `series_id`, or `content_sha256` between Train and Eval.
    - Both `ultra_20m` epics (ZH + EN) and all `force_split='eval'` books are placed in Eval.
    - Stratified coverage of `short`, `medium`, `long`, `ultra_20m` in Eval for both `zh` and `en`.
    """
    if not (0.1 <= train_ratio <= 0.95):
        raise ValueError(f"train_ratio must be in [0.1, 0.95], got {train_ratio}")

    # Collect author_ids locked to Eval (e.g., from ultra_20m epics & user_human_novels)
    locked_eval_authors: set[str] = set()
    locked_eval_series: set[str] = set()
    for b in books:
        if b.force_split == "eval" or b.length_tier == "ultra_20m" or b.is_continuous_epic:
            locked_eval_authors.add(b.author_id)
            for ca in b.metadata.get("constituent_author_ids") or ():
                locked_eval_authors.add(str(ca))
            if b.series_id:
                locked_eval_series.add(b.series_id)

    # Union-Find over books sharing (language, author_id) or (language, series_id)
    parent = list(range(len(books)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_author: dict[tuple[str, str], int] = {}
    by_series: dict[tuple[str, str], int] = {}
    for idx, b in enumerate(books):
        ak = (b.language, b.author_id)
        if ak in by_author:
            union(idx, by_author[ak])
        else:
            by_author[ak] = idx
        if b.series_id:
            sk = (b.language, b.series_id)
            if sk in by_series:
                union(idx, by_series[sk])
            else:
                by_series[sk] = idx

    comp_map: dict[int, list[NormalizedBook]] = defaultdict(list)
    for idx, b in enumerate(books):
        comp_map[find(idx)].append(b)

    rng = random.Random(seed)
    for lang in SUPPORTED_LANGUAGES:
        lang_comps = [c for c in comp_map.values() if c[0].language == lang]
        forced_eval_comps: list[list[NormalizedBook]] = []
        forced_train_comps: list[list[NormalizedBook]] = []
        free_comps: list[list[NormalizedBook]] = []

        for comp in lang_comps:
            is_ev = any(
                b.force_split == "eval"
                or b.length_tier == "ultra_20m"
                or b.is_continuous_epic
                or b.author_id in locked_eval_authors
                or (b.series_id and b.series_id in locked_eval_series)
                for b in comp
            )
            is_tr = any(b.force_split == "train" for b in comp) and not is_ev
            if is_ev:
                forced_eval_comps.append(comp)
            elif is_tr:
                forced_train_comps.append(comp)
            else:
                free_comps.append(comp)

        for comp in forced_eval_comps:
            for b in comp:
                b.split = "eval"
        for comp in forced_train_comps:
            for b in comp:
                b.split = "train"

        def _vol(b: NormalizedBook) -> int:
            return b.zh_chars if lang == "zh" else b.en_words

        train_vol = sum(_vol(b) for comp in forced_train_comps for b in comp)
        eval_vol = sum(_vol(b) for comp in forced_eval_comps for b in comp)
        total_lang_vol = train_vol + eval_vol + sum(_vol(b) for comp in free_comps for b in comp)
        target_train_vol = int(total_lang_vol * train_ratio)

        # Ensure every length tier present in free_comps gets >=1 eval representative when possible
        tier_buckets: dict[str, list[list[NormalizedBook]]] = defaultdict(list)
        for comp in free_comps:
            dominant_tier = max(
                (b.length_tier for b in comp),
                key=lambda t: LENGTH_TIERS.index(t) if t in LENGTH_TIERS else 0,
            )
            tier_buckets[dominant_tier].append(comp)

        eval_tiers_present = {b.length_tier for comp in forced_eval_comps for b in comp}
        remaining_free: list[list[NormalizedBook]] = []
        for tier_name in ("short", "medium", "long"):
            bucket = tier_buckets.get(tier_name, [])
            rng.shuffle(bucket)
            if bucket and tier_name not in eval_tiers_present and len(bucket) >= 2:
                ev_seed = bucket.pop()
                for b in ev_seed:
                    b.split = "eval"
                eval_vol += sum(_vol(b) for b in ev_seed)
                eval_tiers_present.add(tier_name)
            remaining_free.extend(bucket)

        rng.shuffle(remaining_free)
        for comp in remaining_free:
            cvol = sum(_vol(b) for b in comp)
            if train_vol < target_train_vol:
                for b in comp:
                    b.split = "train"
                train_vol += cvol
            else:
                for b in comp:
                    b.split = "eval"
                eval_vol += cvol

    # Hard Zero-Leakage Disjointness Verification
    train_books = [b for b in books if b.split == "train"]
    eval_books = [b for b in books if b.split == "eval"]

    train_book_ids = {b.book_id for b in train_books}
    eval_book_ids = {b.book_id for b in eval_books}
    train_authors = {b.author_id for b in train_books}
    eval_authors = {b.author_id for b in eval_books}
    for b in eval_books:
        for ca in b.metadata.get("constituent_author_ids") or ():
            eval_authors.add(str(ca))
    train_series = {b.series_id for b in train_books if b.series_id}
    eval_series = {b.series_id for b in eval_books if b.series_id}
    train_hashes = {b.content_sha256 for b in train_books if b.content_sha256}
    eval_hashes = {b.content_sha256 for b in eval_books if b.content_sha256}

    ov_books = sorted(train_book_ids & eval_book_ids)
    ov_authors = sorted(train_authors & eval_authors)
    ov_series = sorted(train_series & eval_series)
    ov_hashes = sorted(train_hashes & eval_hashes)
    clean = not (ov_books or ov_authors or ov_series or ov_hashes)
    audit = {
        "clean": clean,
        "train_books": len(train_books),
        "eval_books": len(eval_books),
        "overlap_books": ov_books,
        "overlap_authors": ov_authors,
        "overlap_series": ov_series,
        "overlap_content_hashes": ov_hashes,
    }
    if not clean:
        raise RuntimeError(f"STRICT DISJOINT SPLIT FAILED: {audit}")
    return audit


# ---------------------------------------------------------------------------
# 70% Train Corpus Builder (`novel_train_corpus.jsonl.gz`)
# ---------------------------------------------------------------------------

_ZH_DIALOGUE_RE: Final[re.Pattern[str]] = re.compile(
    r"([\u4e00-\u9fff]{2,5})(?:说道|笑道|冷笑道|喝道|问道|叹道|低声道|沉声道)[：:]?[“「]([^”」]{6,120})[”」]"
)
_EN_DIALOGUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:said|replied|whispered|asked|exclaimed|answered|murmured),\s*\"([^\"]{10,160})\""
)


def _contains_any_phrase(text: str, phrases: frozenset[str]) -> bool:
    low = text.lower()
    for p in phrases:
        if p and len(p) >= 3 and p.lower() in low:
            return True
    return False


def build_novel_train_corpus_gz(
    train_books: Sequence[NormalizedBook],
    eval_books: Sequence[NormalizedBook],
    tokenizer: NovelTokenizer,
    output_gz: Path,
    *,
    max_train_episodes: int = 24_000,
    chunk_tokens: int = 2048,
    target_cpt_tokens: int = 512,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build `novel_train_corpus.jsonl.gz` directly consumable by `train_and_eval_strataq.py`.

    Emits both:
    - `stage="distill"` multi-turn chronicle/dialogue memory episodes (with BOTH text fields and
      pre-tokenized `history_chunks_ids`/`query_ids`/`response_ids`/`eos_token_id`), AND
    - `stage="cpt"` sequential long-context narrative continuation windows.
    """
    t0 = time.monotonic()
    rng = random.Random(seed)
    forbidden_base = _try_load_forbidden_entities()
    eval_titles = frozenset(b.title for b in eval_books if len(b.title) >= 4)
    eval_authors = frozenset(
        b.author for b in eval_books if b.author and b.author != "Unknown" and len(b.author) >= 3
    )
    forbidden_all = forbidden_base | eval_titles | eval_authors

    eos_id = int(tokenizer.eos_token_id)
    distill_cap = max(10, int(max_train_episodes * 0.75))
    cpt_cap = max(4, max_train_episodes - distill_cap)

    distill_count = 0
    cpt_count = 0
    skipped_leakage = 0
    cat_counts: dict[str, int] = defaultdict(int)
    lang_counts: dict[str, int] = defaultdict(int)

    output_gz.parent.mkdir(parents=True, exist_ok=True)
    shuffled_books = list(train_books)
    rng.shuffle(shuffled_books)

    def _encode_history_chunks(texts: Sequence[str], max_chunks: int = 4) -> list[list[int]]:
        chunks_ids: list[list[int]] = []
        for txt in texts:
            toks = tokenizer.encode(txt)
            if not toks:
                continue
            if toks[-1] != eos_id:
                toks = [*toks, eos_id]
            for st in range(0, len(toks), chunk_tokens):
                sub = toks[st : st + chunk_tokens]
                if sub:
                    chunks_ids.append(sub)
        return chunks_ids[-max_chunks:] if len(chunks_ids) > max_chunks else chunks_ids

    with gzip.open(output_gz, "wt", encoding="utf-8", compresslevel=5) as fh:
        # 1. Multi-turn Chronicle & Dialogue Memory Distill Episodes
        per_book_budget = max(3, distill_cap // max(1, len(shuffled_books)) + 1)
        for bk in shuffled_books:
            if distill_count >= distill_cap:
                break
            if not bk.chapters:
                continue
            emitted_for_book = 0
            n_ch = len(bk.chapters)
            # Sample chapter windows evenly across the training novel
            step = max(1, n_ch // max(1, per_book_budget))
            for ch_pos in range(0, n_ch, step):
                if distill_count >= distill_cap or emitted_for_book >= per_book_budget:
                    break
                win_start = max(0, ch_pos - 2)
                win_chs = bk.chapters[win_start : ch_pos + 1]
                history_texts = [
                    f"[Chronicle | Book: {bk.title} | Ch.{c.chapter_index}: {c.title}]\n{c.text[:4000]}"
                    for c in win_chs
                ]
                joined_hist = "\n".join(history_texts)
                if _contains_any_phrase(joined_hist, forbidden_all):
                    skipped_leakage += 1
                    continue

                cur_ch = win_chs[-1]
                q_text = ""
                a_text = ""
                cat = "chronicle_chapter_recall"
                should_abstain = False

                # Try dialogue attribution first (rich grounded speaker -> quote memory)
                dlg_re = _ZH_DIALOGUE_RE if bk.language == "zh" else _EN_DIALOGUE_RE
                m_dlg = dlg_re.search(cur_ch.text)
                if m_dlg is not None and (emitted_for_book % 3 != 2):
                    speaker = m_dlg.group(1).strip()
                    quote = m_dlg.group(2).strip()
                    if bk.language == "zh":
                        q_text = f"在《{bk.title}》的“{cur_ch.title}”中，是谁说了“{quote[:45]}”这句话？"
                        a_text = f"说话的人物是{speaker}。"
                    else:
                        q_text = f"In '{bk.title}' ({cur_ch.title}), who spoke the line: \"{quote[:70]}\"?"
                        a_text = f"{speaker} spoke that line."
                    cat = "chronicle_dialogue_recall"
                elif len(win_chs) >= 2 and (emitted_for_book % 3 == 1):
                    prev_ch = win_chs[0]
                    if bk.language == "zh":
                        q_text = f"在《{bk.title}》中，“{prev_ch.title}”与“{cur_ch.title}”哪一章发生在前？"
                        a_text = f"“{prev_ch.title}”（第{prev_ch.chapter_index}章）发生在“{cur_ch.title}”（第{cur_ch.chapter_index}章）之前。"
                    else:
                        q_text = f"In '{bk.title}', which occurred earlier: '{prev_ch.title}' or '{cur_ch.title}'?"
                        a_text = f"'{prev_ch.title}' (Chapter {prev_ch.chapter_index}) occurred earlier than '{cur_ch.title}' (Chapter {cur_ch.chapter_index})."
                    cat = "chronicle_timeline_order"
                elif emitted_for_book % 5 == 4:
                    # Unanswerable abstention negative (prevents hallucination on novel facts!)
                    if bk.language == "zh":
                        q_text = f"在已阅读的《{bk.title}》章节中，是否明确交代了主角的现代银行卡密码或卫星电话号码？"
                        a_text = "前文并未提及该信息，无法根据已阅读内容作答。"
                    else:
                        q_text = f"In the chapters of '{bk.title}' read so far, what is the protagonist's modern passport number or email address?"
                        a_text = "That information is not mentioned in the chapters provided."
                    cat = "chronicle_abstention"
                    should_abstain = True
                else:
                    # Grounded opening/closing event recall
                    first_line = next(
                        (ln.strip() for ln in cur_ch.text.splitlines()[1:] if len(ln.strip()) >= 20),
                        cur_ch.text[:160].strip(),
                    )
                    if bk.language == "zh":
                        q_text = f"请简要回忆《{bk.title}》中“{cur_ch.title}”的核心情节开端。"
                        a_text = first_line[:180]
                    else:
                        q_text = f"Briefly recall what occurs at the start of '{cur_ch.title}' in '{bk.title}'."
                        a_text = first_line[:220]
                    cat = "chronicle_chapter_recall"

                if _contains_any_phrase(q_text + "\n" + a_text, forbidden_all):
                    skipped_leakage += 1
                    continue

                h_ids = _encode_history_chunks(history_texts, max_chunks=4)
                q_ids = tokenizer.encode(tokenizer.format_user_prompt(q_text))
                r_ids = tokenizer.encode(a_text)[:255]
                if not h_ids or not q_ids or not r_ids:
                    continue
                if r_ids[-1] != eos_id:
                    r_ids = [*r_ids, eos_id]

                rec = {
                    "stage": "distill",
                    "kind": "distill",
                    "sample_id": f"novel_tr_d_{distill_count:06d}",
                    "source": f"novel_corpus_{bk.language}",
                    "language": bk.language,
                    "book_id": bk.book_id,
                    "author_id": bk.author_id,
                    "length_tier": bk.length_tier,
                    "category": cat,
                    "history_chunks": history_texts,
                    "history_chunks_ids": h_ids,
                    "query": q_text,
                    "query_ids": q_ids,
                    "expected_answer": a_text,
                    "teacher_response": a_text,
                    "response_ids": r_ids,
                    "eos_token_id": eos_id,
                    "should_abstain": should_abstain,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                distill_count += 1
                emitted_for_book += 1
                cat_counts[cat] += 1
                lang_counts[bk.language] += 1

        # 2. Long-Horizon Sequential Narrative CPT Episodes
        for bk in shuffled_books:
            if cpt_count >= cpt_cap:
                break
            tok_buf: list[int] = []
            for ch in bk.chapters:
                if cpt_count >= cpt_cap:
                    break
                if _contains_any_phrase(ch.text[:2000], forbidden_all):
                    skipped_leakage += 1
                    continue
                toks = tokenizer.encode(ch.text)
                if not toks:
                    continue
                tok_buf.extend(toks)
                tok_buf.append(eos_id)
                hist_len = chunk_tokens * 2
                need = hist_len + target_cpt_tokens
                while len(tok_buf) >= need and cpt_count < cpt_cap:
                    win = tok_buf[:need]
                    tok_buf = tok_buf[need:]
                    h_chunks = [win[i : i + chunk_tokens] for i in range(0, hist_len, chunk_tokens)]
                    cpt_rec = {
                        "stage": "cpt",
                        "kind": "cpt",
                        "corpus_source": f"novel_corpus_{bk.language}",
                        "language": bk.language,
                        "book_id": bk.book_id,
                        "author_id": bk.author_id,
                        "sample_id": f"novel_tr_c_{cpt_count:06d}",
                        "history_chunks_ids": h_chunks,
                        "target_ids": win[hist_len:],
                        "eos_token_id": eos_id,
                    }
                    fh.write(json.dumps(cpt_rec, ensure_ascii=False) + "\n")
                    cpt_count += 1
                    lang_counts[bk.language] += 1

    size_bytes = output_gz.stat().st_size
    summary = {
        "output_file": output_gz.name,
        "gzip_bytes": size_bytes,
        "gzip_mib": round(size_bytes / (1024.0 * 1024.0), 2),
        "num_distill_episodes": distill_count,
        "num_cpt_episodes": cpt_count,
        "total_episodes": distill_count + cpt_count,
        "skipped_leakage_guard": skipped_leakage,
        "by_category": dict(sorted(cat_counts.items())),
        "by_language": dict(sorted(lang_counts.items())),
        "real_qwen4_tokenizer": tokenizer.is_real_qwen4,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    _log(
        f"Built {output_gz.name}: distill={distill_count:,}, cpt={cpt_count:,} "
        f"({summary['gzip_mib']} MiB, skipped_leakage={skipped_leakage}, {summary['elapsed_s']}s)"
    )
    return summary


# ---------------------------------------------------------------------------
# Stage-1 Bulk DeepSeek QA + Causal State-Change Anchor Extractor
# ---------------------------------------------------------------------------


def score_chapter_causal_salience(ch: ChapterRecord, language: str) -> tuple[int, list[str]]:
    """Fast pure-Python pre-scanner scoring causal state-change density in a chapter."""
    patterns = _CAUSAL_PATTERNS_ZH if language == "zh" else _CAUSAL_PATTERNS_EN
    score = 0
    matched_types: list[str] = []
    for atype, pat in patterns:
        hits = len(pat.findall(ch.text))
        if hits > 0:
            weight = 3 if atype in ("physical_injury_or_loss", "item_transfer_or_destruction", "secret_or_deception") else 2
            score += min(hits, 5) * weight
            matched_types.append(atype)
    return score, matched_types


def select_chapters_for_stage1_scan(
    book: NormalizedBook,
    *,
    max_chapters: int = 40,
) -> list[ChapterRecord]:
    """Select chapters covering opening, closing, full 0%..100% span, AND highest causal salience."""
    chs = book.chapters
    if len(chs) <= max_chapters:
        return list(chs)

    chosen_idx: set[int] = set()
    # 1. Opening arc & closing arc
    for i in range(min(5, len(chs))):
        chosen_idx.add(i)
    for i in range(max(0, len(chs) - 3), len(chs)):
        chosen_idx.add(i)

    # 2. Uniform timeline milestones spanning 0% -> 100% of the entire epic
    milestone_budget = max(6, max_chapters // 3)
    for k in range(milestone_budget):
        pos = int(round(k * (len(chs) - 1) / max(1, milestone_budget - 1)))
        chosen_idx.add(pos)

    # 3. Top causal-salience chapters (amputations, lost items, secrets, aliases, deaths, vows!)
    scored: list[tuple[int, int]] = []
    for i, ch in enumerate(chs):
        if i in chosen_idx:
            continue
        sc, _ = score_chapter_causal_salience(ch, book.language)
        if sc > 0:
            scored.append((sc, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    for _, i in scored:
        if len(chosen_idx) >= max_chapters:
            break
        chosen_idx.add(i)

    # Fill any leftover slots evenly
    if len(chosen_idx) < max_chapters:
        stride = max(1, len(chs) // max_chapters)
        for i in range(0, len(chs), stride):
            chosen_idx.add(i)
            if len(chosen_idx) >= max_chapters:
                break

    return [chs[i] for i in sorted(chosen_idx)]


def find_later_consequence_excerpts(
    book: NormalizedBook,
    anchor: Mapping[str, Any],
    *,
    max_later: int = 2,
    excerpt_chars: int = 1200,
) -> list[dict[str, Any]]:
    """Locate much-later chapters mentioning the anchor's character/entity for Stage-2 Neon authoring."""
    entity = str(anchor.get("character_or_entity") or "").strip()
    if len(entity) < 2:
        return []
    origin_idx = int(anchor.get("chapter_index") or 0)
    later_chs = [ch for ch in book.chapters if ch.chapter_index > origin_idx]
    if not later_chs:
        return []

    # Prefer distant later mentions (e.g. second half of remaining timeline) so causal spans are long!
    matches: list[tuple[int, ChapterRecord, int]] = []
    for ch in later_chs:
        pos = ch.text.find(entity)
        if pos >= 0:
            dist = ch.chapter_index - origin_idx
            matches.append((dist, ch, pos))
    if not matches:
        return []

    # Pick one mid-distance and one far-distance later scene when available
    matches.sort(key=lambda x: x[0])
    picked: list[tuple[int, ChapterRecord, int]] = []
    if len(matches) <= max_later:
        picked = matches
    else:
        picked = [matches[len(matches) // 2], matches[-1]][:max_later]

    out: list[dict[str, Any]] = []
    for _, ch, pos in picked:
        start = max(0, pos - excerpt_chars // 3)
        snippet = ch.text[start : start + excerpt_chars].strip()
        out.append(
            {
                "chapter_id": ch.chapter_id,
                "chapter_index": ch.chapter_index,
                "title": ch.title,
                "in_story_time": ch.in_story_time,
                "char_offset": start,
                "text": snippet,
            }
        )
    return out


class DeepSeekNovelExtractor:
    """High-concurrency, cache-backed DeepSeek Stage-1 QA & State-Change Anchor Extractor.

    Strictly reads API key from `--deepseek-key-file` or env var; NEVER prints or logs secrets.
    """

    def __init__(
        self,
        *,
        api_key_file: str | Path | None = None,
        api_key: str | None = None,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        cache_path: Path | None = None,
        timeout_s: float = 75.0,
        max_retries: int = 5,
        dry_run: bool = False,
    ) -> None:
        resolved = (api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
        if not resolved and api_key_file:
            kp = Path(api_key_file)
            if kp.is_file():
                resolved = kp.read_text(encoding="utf-8").strip()
        self._api_key = resolved
        self.base_url = base_url.rstrip("/")
        self.model = model.strip() or DEFAULT_DEEPSEEK_MODEL
        self.timeout_s = float(timeout_s)
        self.max_retries = max(1, int(max_retries))
        self.dry_run = bool(dry_run)
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.total_api_calls = 0
        self.total_cache_hits = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        if self.cache_path is not None and self.cache_path.is_file():
            self._load_cache()

    def __repr__(self) -> str:
        return (
            f"DeepSeekNovelExtractor(model={self.model!r}, has_key={bool(self._api_key)}, "
            f"dry_run={self.dry_run}, api_calls={self.total_api_calls}, cache_hits={self.total_cache_hits})"
        )

    def _load_cache(self) -> None:
        assert self.cache_path is not None
        with contextlib.suppress(OSError):
            for ln in self.cache_path.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                with contextlib.suppress(json.JSONDecodeError):
                    obj = json.loads(ln)
                    ck = obj.get("cache_key")
                    if isinstance(ck, str):
                        self._cache[ck] = obj

    def _append_cache(self, ck: str, payload: Mapping[str, Any]) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        row = {"cache_key": ck, **dict(payload)}
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _build_prompt(self, book: NormalizedBook, chapter: ChapterRecord) -> tuple[str, str]:
        ncb = _try_import_novel_causal_bench()
        excerpt = chapter.text[:10_000]
        lang_label = "Chinese (Simplified/Traditional matching source)" if book.language == "zh" else "English"
        sys_p = (
            "You are a rigorous literary benchmark data curator extracting high-precision Stage-1 QA "
            "candidates and irreversible causal state-change anchors from novel chapters. "
            "Return ONLY a single valid JSON object (no markdown commentary outside JSON). "
            "Every question and anchor MUST be strictly grounded in verbatim quotes from the provided text. "
            "NEVER leak the answer inside the question."
        )
        if ncb is not None and hasattr(ncb, "STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE"):
            tpl = str(ncb.STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE)
            try:
                header_inst = tpl.format(
                    book_id=book.book_id,
                    language=book.language,
                    length_tier=book.length_tier,
                )
                usr_p = (
                    f"{header_inst}\n\n"
                    f"Book Title: {book.title} | Author: {book.author} | Language: {lang_label} | Tier: {book.length_tier}\n"
                    f"Chapter ID: {chapter.chapter_id} | Chapter Index: {chapter.chapter_index} | Title: {chapter.title}\n\n"
                    f"CHAPTER TEXT:\n{excerpt}\n\n"
                    "Return ONLY valid JSON with keys `stage1_candidates` and `state_change_anchors`."
                )
                return sys_p, usr_p
            except Exception:
                pass

        usr_p = (
            f"Book: {book.title} | Author: {book.author} | Language: {lang_label} | Tier: {book.length_tier}\n"
            f"Chapter ID: {chapter.chapter_id} | Chapter #{chapter.chapter_index} | Title: {chapter.title}\n\n"
            "Extract strictly grounded JSON with TWO keys:\n"
            '1. "stage1_candidates": list of 2-4 objects, each with:\n'
            '   - "category": one of ["factual_recall", "dialogue_attribution", "state_update", "timeline_ordering", "multi_hop_relation"]\n'
            '   - "query": self-contained question in the book\'s language (mention book/character explicitly; NEVER leak answer)\n'
            '   - "expected_answer": concise, unambiguous ground-truth answer\n'
            '   - "acceptable_answers": list of 0-2 brief equivalent answers\n'
            '   - "outdated_fact": superseded earlier fact if category=="state_update", else null\n'
            '   - "evidence_quote": verbatim quote (15-180 chars) directly from this chapter\n'
            '2. "state_change_anchors": list of 0-3 high-salience narrative state changes (especially irreversible injuries/amputations/disabilities, '
            "destroyed/transferred items, secrets/epistemic asymmetry, disguises/aliases, deaths, binding vows/rules), each with:\n"
            '   - "anchor_type": one of ["physical_injury_or_loss", "item_transfer_or_destruction", "secret_or_deception", '
            '"identity_or_alias_change", "death_or_disappearance", "oath_rule_or_vow", "temporal_or_spatial_anchor"]\n'
            '   - "character_or_entity": exact character or artifact name\n'
            '   - "state_before": prior state\n'
            '   - "state_after": new state after the event\n'
            '   - "irreversible": true or false\n'
            '   - "in_story_time": date/time marker if stated, else ""\n'
            '   - "evidence_quote": verbatim quote from the chapter\n'
            '   - "downstream_implication_hint": brief note on what MUST logically change in future scenes (e.g., lost right arm -> must wield weapon with left hand)\n\n'
            f"CHAPTER TEXT:\n{excerpt}\n\n"
            "Output ONLY valid JSON: {\"stage1_candidates\": [...], \"state_change_anchors\": [...]}"
        )
        return sys_p, usr_p

    def _call_chat_json(self, sys_p: str, usr_p: str) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("DeepSeek API key missing (pass --deepseek-key-file or set DEEPSEEK_API_KEY)")

        url = f"{self.base_url}/chat/completions"
        use_json_mode = True
        disable_thinking = "flash" in self.model.lower() or "reasoner" in self.model.lower()
        max_tokens = 3072
        active_model = self.model
        last_err = ""

        for attempt in range(self.max_retries):
            body: dict[str, Any] = {
                "model": active_model,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
            }
            if use_json_mode:
                body["response_format"] = {"type": "json_object"}
            if disable_thinking:
                body["thinking"] = {"type": "disabled"}

            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                method="POST",
            )
            req.add_header("Authorization", f"Bearer {self._api_key}")
            req.add_header("Content-Type", "application/json")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    status = int(getattr(resp, "status", 200))
                    raw = resp.read()
            except urllib.error.HTTPError as err:
                status = int(err.code)
                raw = b""
                with contextlib.suppress(Exception):
                    raw = err.read()
            except (
                ssl.SSLError,
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries:
                    time.sleep(min(20.0, 1.5 * (2**attempt) + random.uniform(0.0, 0.5)))
                    continue
                raise RuntimeError(f"DeepSeek network error: {last_err}") from exc

            if status in (400, 404) and active_model != "deepseek-chat":
                err_txt = raw[:300].decode("utf-8", errors="replace").lower()
                if "model" in err_txt and ("not exist" in err_txt or "not found" in err_txt or "invalid" in err_txt):
                    _log(f"DeepSeek model {active_model!r} unavailable ({status}); falling back to 'deepseek-chat'")
                    active_model = "deepseek-chat"
                    disable_thinking = False
                    continue

            if status == 400 and (disable_thinking or use_json_mode):
                if disable_thinking:
                    disable_thinking = False
                else:
                    use_json_mode = False
                max_tokens = max(max_tokens, 3584)
                continue

            if status == 200:
                try:
                    data = json.loads(raw.decode("utf-8"))
                    choice = data["choices"][0]
                    msg = choice["message"]
                    finish_reason = str(choice.get("finish_reason") or "")
                except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as parse_exc:
                    last_err = f"Malformed 200 payload: {parse_exc}"
                    if attempt + 1 < self.max_retries:
                        time.sleep(min(15.0, 1.5 * (2**attempt)))
                        continue
                    raise RuntimeError(last_err) from parse_exc
                content = str(msg.get("content") or "").strip()
                usage = dict(data.get("usage") or {})
                with self._lock:
                    self.total_api_calls += 1
                    self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
                if (not content or finish_reason == "length") and attempt + 1 < self.max_retries:
                    # Reasoning or long JSON hit max_tokens; switch to deepseek-chat / bump tokens and retry!
                    max_tokens = min(4096, max_tokens + 1024)
                    if active_model != "deepseek-chat":
                        active_model = "deepseek-chat"
                        disable_thinking = False
                    continue
                parsed = _parse_json_object_tolerant(content)
                if not parsed.get("stage1_candidates") and not parsed.get("state_change_anchors") and attempt + 1 < self.max_retries:
                    last_err = f"Unparseable/empty JSON content (finish={finish_reason}, len={len(content)})"
                    time.sleep(1.0)
                    continue
                return parsed

            last_err = f"HTTP {status}: {raw[:240].decode('utf-8', errors='replace')}"
            if status in RETRYABLE_HTTP_CODES and attempt + 1 < self.max_retries:
                time.sleep(min(25.0, 1.8 * (2**attempt) + random.uniform(0.0, 0.6)))
                continue
            raise RuntimeError(f"DeepSeek API error ({last_err})")

        raise RuntimeError(f"DeepSeek API exhausted retries ({last_err})")

    def _dry_run_extract(self, book: NormalizedBook, chapter: ChapterRecord) -> dict[str, Any]:
        """Deterministic offline dry-run extractor demonstrating exact #151 schema + causal anchors."""
        cands: list[dict[str, Any]] = []
        anchors: list[dict[str, Any]] = []
        quote = chapter.text[:140].replace("\n", " ").strip()
        if book.language == "zh":
            cands.append(
                {
                    "category": "factual_recall",
                    "query": f"在《{book.title}》第{chapter.chapter_index}回（{chapter.title}）中发生了什么关键事件？",
                    "expected_answer": quote[:60],
                    "acceptable_answers": [],
                    "outdated_fact": None,
                    "evidence_quote": quote[:110],
                }
            )
            if "右臂" in chapter.text and "斩断" in chapter.text:
                anchors.append(
                    {
                        "anchor_type": "physical_injury_or_loss",
                        "character_or_entity": "萧寒",
                        "state_before": "双臂健全，惯用右手握剑",
                        "state_after": "右臂被玄铁链彻底斩断，永无复原可能",
                        "irreversible": True,
                        "in_story_time": chapter.in_story_time or "第一回",
                        "evidence_quote": "主角萧寒在第一回北境伏击中右臂被玄铁链彻底斩断，此后彻底丧失右手握剑能力。",
                        "downstream_implication_hint": "此后任何需要持剑/单手动作的场景（如一年后古刹迎战）只能使用左手！",
                    }
                )
            elif "失明" in chapter.text or "化名" in chapter.text:
                anchors.append(
                    {
                        "anchor_type": "identity_or_alias_change" if "化名" in chapter.text else "physical_injury_or_loss",
                        "character_or_entity": "魏铮" if "魏铮" in chapter.text else "谢长卿",
                        "state_before": "原身份/健全状态",
                        "state_after": quote[:70],
                        "irreversible": True,
                        "in_story_time": chapter.in_story_time,
                        "evidence_quote": quote[:110],
                        "downstream_implication_hint": "后续章节出现化名或身体受限动作时须隐式推断此状态约束。",
                    }
                )
        else:
            cands.append(
                {
                    "category": "factual_recall",
                    "query": f"What key event happens in Chapter {chapter.chapter_index} ({chapter.title}) of '{book.title}'?",
                    "expected_answer": quote[:75],
                    "acceptable_answers": [],
                    "outdated_fact": None,
                    "evidence_quote": quote[:120],
                }
            )
            if "amputate his right arm" in chapter.text.lower() or "lost his right hand" in chapter.text.lower():
                char_name = "Rowan Vance" if "Rowan" in chapter.text else "Marshal Corvus"
                anchors.append(
                    {
                        "anchor_type": "physical_injury_or_loss",
                        "character_or_entity": char_name,
                        "state_before": "Both arms intact",
                        "state_after": "Right arm/hand permanently amputated",
                        "irreversible": True,
                        "in_story_time": chapter.in_story_time or "Chapter 1",
                        "evidence_quote": quote[:130],
                        "downstream_implication_hint": "In any later duel/combat scene (e.g. 1 year later), must hold weapon with LEFT hand!",
                    }
                )
            elif "alias" in chapter.text.lower() or "destroyed" in chapter.text.lower():
                anchors.append(
                    {
                        "anchor_type": "item_transfer_or_destruction" if "destroyed" in chapter.text.lower() else "identity_or_alias_change",
                        "character_or_entity": "Helena Cross" if "Helena" in chapter.text else "Marshal Corvus",
                        "state_before": "Prior intact item / known identity",
                        "state_after": quote[:80],
                        "irreversible": True,
                        "in_story_time": chapter.in_story_time,
                        "evidence_quote": quote[:120],
                        "downstream_implication_hint": "Later scenes must respect item destruction / epistemic secret / alias constraint.",
                    }
                )
        return {"stage1_candidates": cands, "state_change_anchors": anchors}

    def extract_chapter(self, book: NormalizedBook, chapter: ChapterRecord) -> dict[str, Any]:
        ck_raw = json.dumps(
            {"v": 1, "model": self.model, "book_id": book.book_id, "chapter_id": chapter.chapter_id, "sha": hashlib.sha1(chapter.text[:10_000].encode("utf-8")).hexdigest()},
            sort_keys=True,
        )
        ck = hashlib.sha256(ck_raw.encode("utf-8")).hexdigest()
        with self._lock:
            cached = self._cache.get(ck)
            if cached is not None:
                self.total_cache_hits += 1
                return cached["result"]

        if self.dry_run:
            result = self._dry_run_extract(book, chapter)
        else:
            sys_p, usr_p = self._build_prompt(book, chapter)
            result = self._call_chat_json(sys_p, usr_p)

        with self._lock:
            self._cache[ck] = {"result": result}
            self._append_cache(ck, {"result": result})
        return result

    def usage_stats(self) -> dict[str, Any]:
        with self._lock:
            est_usd = (self.total_prompt_tokens * 0.15 + self.total_completion_tokens * 0.60) / 1_000_000.0
            return {
                "model": self.model,
                "api_calls": self.total_api_calls,
                "cache_hits": self.total_cache_hits,
                "prompt_tokens": self.total_prompt_tokens,
                "completion_tokens": self.total_completion_tokens,
                "estimated_cost_usd": round(est_usd, 6),
            }


def _parse_json_object_tolerant(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first >= 0 and last > first:
        try:
            obj = json.loads(cleaned[first : last + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {"stage1_candidates": [], "state_change_anchors": []}


def _validate_candidate_compat(
    case_dict: dict[str, Any],
    chapter_id: str,
    chapter_text: str,
    *,
    train_book_ids: Sequence[str] = (),
    train_author_ids: Sequence[str] = (),
) -> tuple[bool, str]:
    """Validate candidate natively via `strataq.eval.novel_causal_bench.validate_deepseek_candidate`."""
    ncb = _try_import_novel_causal_bench()
    if ncb is not None and hasattr(ncb, "validate_deepseek_candidate"):
        res = ncb.validate_deepseek_candidate(
            case_dict,
            known_chapter_ids={chapter_id},
            chapter_text_by_id={chapter_id: chapter_text},
            train_book_ids=train_book_ids,
            train_author_ids=train_author_ids,
        )
        return bool(res.valid), "; ".join(res.errors)

    q = str(case_dict.get("query") or "").strip()
    a = str(case_dict.get("expected_answer") or "").strip()
    cat = str(case_dict.get("category") or "")
    quotes = list(case_dict.get("evidence_quotes") or [])
    if len(q) < 8:
        return False, "query_too_short"
    if len(a) < 1:
        return False, "empty_expected_answer"
    if cat not in STAGE1_DEEPSEEK_CATEGORIES:
        return False, f"invalid_stage1_category:{cat}"
    if not quotes or not str(quotes[0]).strip():
        return False, "missing_evidence_quote"
    if len(a) >= 6 and a.lower() in q.lower():
        return False, "answer_leaked_in_query"
    return True, ""


def select_eval_books_for_stage1_qa(
    eval_books: Sequence[NormalizedBook],
    *,
    max_books_per_lang: int = 24,
) -> list[NormalizedBook]:
    """Select stratified held-out eval books for Stage-1 DeepSeek QA + Neon packet authoring.

    - ALWAYS includes ALL `ultra_20m` continuous epics (ZH + EN) and all `drive_user_human_novels`.
    - When `max_books_per_lang <= 0`, scans ALL held-out eval books.
    - Otherwise allocates balanced coverage across `short`, `medium`, and `long` tiers per language,
      preferring distinct authors and higher causal-salience density.
    """
    if max_books_per_lang <= 0:
        return list(eval_books)

    selected: list[NormalizedBook] = []
    for lang in SUPPORTED_LANGUAGES:
        lb = [b for b in eval_books if b.language == lang]
        must_have = [
            b for b in lb
            if b.length_tier == "ultra_20m" or b.is_continuous_epic or b.source_id == "drive_user_human_novels"
        ]
        must_ids = {b.book_id for b in must_have}
        picked: list[NormalizedBook] = list(must_have)
        rem_slots = max(0, max_books_per_lang - len(picked))
        if rem_slots == 0:
            selected.extend(picked)
            continue

        # Score remaining books by causal-salience across first 10 chapters so rich narratives rank first
        by_tier: dict[str, list[tuple[int, NormalizedBook]]] = defaultdict(list)
        for b in lb:
            if b.book_id in must_ids:
                continue
            sal = sum(score_chapter_causal_salience(ch, lang)[0] for ch in b.chapters[:10])
            by_tier[b.length_tier].append((sal, b))
        for tier_list in by_tier.values():
            tier_list.sort(key=lambda x: (-x[0], x[1].book_id))

        # Round-robin across short, medium, long favoring distinct authors
        used_authors = {b.author_id for b in picked}
        tier_order = ("short", "medium", "long")
        cursors = {t: 0 for t in tier_order}
        while len(picked) < len(must_have) + rem_slots:
            progressed = False
            for t in tier_order:
                if len(picked) >= len(must_have) + rem_slots:
                    break
                lst = by_tier.get(t, [])
                while cursors[t] < len(lst):
                    _, cand = lst[cursors[t]]
                    cursors[t] += 1
                    if cand.author_id not in used_authors or len(lst) <= 3:
                        picked.append(cand)
                        used_authors.add(cand.author_id)
                        progressed = True
                        break
            if not progressed:
                # Fill any remaining slots without author uniqueness constraint
                for t in tier_order:
                    for _, cand in by_tier.get(t, []):
                        if len(picked) >= len(must_have) + rem_slots:
                            break
                        if cand.book_id not in {x.book_id for x in picked}:
                            picked.append(cand)
                break
        selected.extend(picked)
    return selected


def run_stage1_deepseek_extraction_and_packets(
    eval_books: Sequence[NormalizedBook],
    extractor: DeepSeekNovelExtractor,
    output_dir: Path,
    *,
    train_book_ids: Sequence[str] = (),
    train_author_ids: Sequence[str] = (),
    max_workers: int = 24,
    max_chapters_per_book: int = 24,
    max_chapters_epic: int = 80,
    max_books_per_lang: int = 24,
    cases_per_packet: int = 12,
) -> dict[str, Any]:
    """Run high-concurrency Stage-1 DeepSeek QA + causal anchor extraction & build Neon audit packets."""
    t0 = time.monotonic()
    packets_dir = output_dir / "neon_audit_packets"
    packets_dir.mkdir(parents=True, exist_ok=True)
    qa_out_path = output_dir / "qa_stage1_deepseek.jsonl"
    anchors_out_path = output_dir / "state_change_anchors.jsonl"

    target_books = select_eval_books_for_stage1_qa(eval_books, max_books_per_lang=max_books_per_lang)
    all_valid_cases: list[dict[str, Any]] = []
    all_anchors: list[dict[str, Any]] = []
    packet_files: list[str] = []
    total_rejected = 0
    total_chapters_scanned = 0

    for book in target_books:
        ch_budget = max_chapters_epic if (book.length_tier == "ultra_20m" or book.is_continuous_epic) else max_chapters_per_book
        selected_chs = select_chapters_for_stage1_scan(book, max_chapters=ch_budget)
        if not selected_chs:
            continue
        total_chapters_scanned += len(selected_chs)
        _log(
            f"[Stage1] Scanning {len(selected_chs)}/{len(book.chapters)} chapters of "
            f"'{book.title}' ({book.language}/{book.length_tier}, {book.estimated_tokens:,} tok)..."
        )

        # Parallel extraction across chapters of this book
        results_by_cid: dict[str, dict[str, Any]] = {}
        eff_workers = 1 if extractor.dry_run else max(1, min(max_workers, len(selected_chs)))
        if eff_workers == 1:
            for ch in selected_chs:
                try:
                    results_by_cid[ch.chapter_id] = extractor.extract_chapter(book, ch)
                except Exception as exc:
                    _log(f"  Chapter extract warn ({ch.chapter_id}): {exc}")
                    results_by_cid[ch.chapter_id] = {"stage1_candidates": [], "state_change_anchors": []}
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                fmap = {pool.submit(extractor.extract_chapter, book, ch): ch for ch in selected_chs}
                for fut in concurrent.futures.as_completed(fmap):
                    ch = fmap[fut]
                    try:
                        results_by_cid[ch.chapter_id] = fut.result()
                    except Exception as exc:
                        _log(f"  Chapter extract warn ({ch.chapter_id}): {exc}")
                        results_by_cid[ch.chapter_id] = {"stage1_candidates": [], "state_change_anchors": []}

        # Compute cumulative token offsets per chapter for causal span metadata
        cum_tokens: dict[str, int] = {}
        running = 0
        for ch in book.chapters:
            cum_tokens[ch.chapter_id] = running
            running += ch.estimated_tokens

        book_cases: list[dict[str, Any]] = []
        book_rejected: list[dict[str, Any]] = []
        book_anchors: list[dict[str, Any]] = []
        excerpts_by_cid: dict[str, dict[str, Any]] = {}

        for ch in selected_chs:
            res = results_by_cid.get(ch.chapter_id) or {}
            excerpts_by_cid[ch.chapter_id] = {
                "chapter_id": ch.chapter_id,
                "chapter_index": ch.chapter_index,
                "title": ch.title,
                "in_story_time": ch.in_story_time,
                "char_offset": 0,
                "text": ch.text[:4000],
            }

            # 1. State-change anchors
            for a_i, raw_a in enumerate(res.get("state_change_anchors") or ()):
                if not isinstance(raw_a, Mapping):
                    continue
                atype = str(raw_a.get("anchor_type") or "physical_injury_or_loss").strip()
                if atype not in STATE_CHANGE_ANCHOR_TYPES:
                    atype = "physical_injury_or_loss"
                quote = str(raw_a.get("evidence_quote") or "").strip()
                char_off = ch.text.find(quote[:40]) if quote else 0
                anchor_dict: dict[str, Any] = {
                    "anchor_id": f"{book.book_id}_anc_{ch.chapter_index:05d}_{a_i:02d}",
                    "book_id": book.book_id,
                    "chapter_id": ch.chapter_id,
                    "chapter_index": ch.chapter_index,
                    "anchor_type": atype,
                    "character_or_entity": str(raw_a.get("character_or_entity") or "").strip(),
                    "state_before": str(raw_a.get("state_before") or "").strip(),
                    "state_after": str(raw_a.get("state_after") or "").strip(),
                    "irreversible": bool(raw_a.get("irreversible", True)),
                    "in_story_time": str(raw_a.get("in_story_time") or ch.in_story_time).strip(),
                    "evidence_quote": quote,
                    "char_offset": max(0, char_off),
                    "downstream_implication_hint": str(raw_a.get("downstream_implication_hint") or "").strip(),
                }
                if anchor_dict["character_or_entity"] and anchor_dict["state_after"]:
                    book_anchors.append(anchor_dict)
                    # Attach distant later-chapter excerpts mentioning the same character for Neon Stage-2 authoring!
                    for later_ex in find_later_consequence_excerpts(book, anchor_dict):
                        excerpts_by_cid.setdefault(later_ex["chapter_id"], later_ex)

            # 2. Stage-1 DeepSeek candidate QAs
            for q_i, raw_q in enumerate(res.get("stage1_candidates") or ()):
                if not isinstance(raw_q, Mapping):
                    continue
                cat = str(raw_q.get("category") or "factual_recall").strip()
                if cat not in STAGE1_DEEPSEEK_CATEGORIES:
                    cat = "factual_recall"
                raw_eqs = raw_q.get("evidence_quotes")
                ev_quotes: list[str] = []
                if isinstance(raw_eqs, (list, tuple)):
                    ev_quotes = [str(x).strip() for x in raw_eqs if str(x).strip()]
                elif isinstance(raw_eqs, str) and raw_eqs.strip():
                    ev_quotes = [raw_eqs.strip()]
                ev_single = str(raw_q.get("evidence_quote") or "").strip()
                if ev_single and ev_single not in ev_quotes:
                    ev_quotes.append(ev_single)
                case_dict: dict[str, Any] = {
                    "case_id": f"{book.book_id}_s1_ch{ch.chapter_index:05d}_q{q_i:02d}",
                    "book_id": book.book_id,
                    "author_id": book.author_id,
                    "book_title": book.title,
                    "language": book.language,
                    "length_tier": book.length_tier,
                    "category": cat,
                    "stage": 1,
                    "source_generator": "deepseek_stage1",
                    "query": str(raw_q.get("query") or "").strip(),
                    "expected_answer": str(raw_q.get("expected_answer") or "").strip(),
                    "acceptable_answers": [str(x).strip() for x in (raw_q.get("acceptable_answers") or []) if str(x).strip()],
                    "forbidden_wrong_answers": [],
                    "should_abstain": False,
                    "outdated_fact": (str(raw_q["outdated_fact"]).strip() if raw_q.get("outdated_fact") else None),
                    "evidence_chapter_ids": [ch.chapter_id],
                    "evidence_chapter_indices": [ch.chapter_index],
                    "evidence_quotes": ev_quotes,
                    "target_chapter_id": ch.chapter_id,
                    "target_chapter_index": ch.chapter_index,
                    "cutoff_chapter_index": None,
                    "causal_span_tokens": cum_tokens.get(ch.chapter_id, 0),
                    "causal_rationale": "",
                    "required_inference_steps": [],
                    "anchor_ids": [a["anchor_id"] for a in book_anchors if a["chapter_id"] == ch.chapter_id],
                    "question_date": ch.in_story_time,
                    "neon_audit_status": "pending",
                    "neon_audit_rationale": "",
                    "neon_auditor_id": "",
                    "grading_rubric": "",
                    "metadata": {
                        "source_id": book.source_id,
                        "license": book.license,
                        "chapter_title": ch.title,
                        "chapter_token_offset": cum_tokens.get(ch.chapter_id, 0),
                    },
                }
                ok, reason = _validate_candidate_compat(
                    case_dict,
                    ch.chapter_id,
                    ch.text,
                    train_book_ids=train_book_ids,
                    train_author_ids=train_author_ids,
                )
                if ok:
                    book_cases.append(case_dict)
                else:
                    total_rejected += 1
                    book_rejected.append({"case_id": case_dict["case_id"], "reason": reason, "query": case_dict["query"][:120]})

        all_valid_cases.extend(book_cases)
        all_anchors.extend(book_anchors)

        # Package compact Neon Audit Packets natively via `strataq.eval.novel_causal_bench`
        ncb = _try_import_novel_causal_bench()
        built_via_ncb = False
        if ncb is not None and hasattr(ncb, "build_neon_audit_packets_for_book"):
            ncb_cases = [ncb.NovelBenchCase.from_dict(c) for c in book_cases]
            ncb_anchors = [ncb.StateChangeAnchor.from_dict(a) for a in book_anchors]
            ncb_chapters = [ncb.NovelChapter.from_dict(ch.to_dict()) for ch in selected_chs]
            packets = ncb.build_neon_audit_packets_for_book(
                book_id=book.book_id,
                author_id=book.author_id,
                book_title=book.title,
                language=book.language,
                length_tier=book.length_tier,
                total_book_chapters=len(book.chapters),
                estimated_book_tokens=book.estimated_tokens,
                chapters=ncb_chapters,
                stage1_candidates=ncb_cases,
                state_change_anchors=ncb_anchors,
                candidates_per_packet=cases_per_packet,
                train_book_ids=train_book_ids,
                train_author_ids=train_author_ids,
            )
            for p_i, pkt in enumerate(packets):
                pkt_dict = pkt.to_dict()
                # Preserve pre-filter rejections on packet 1 + attach distant later-chapter anchor excerpts!
                if p_i == 0 and book_rejected:
                    pkt_dict["pre_filter_rejected"] = [*pkt_dict.get("pre_filter_rejected", []), *book_rejected]
                existing_cids = {str(ex.get("chapter_id")) for ex in pkt_dict.get("passage_excerpts", ())}
                for cid, ex in sorted(excerpts_by_cid.items(), key=lambda kv: kv[1]["chapter_index"]):
                    if cid not in existing_cids and len(pkt_dict.get("passage_excerpts", [])) < 24:
                        pkt_dict.setdefault("passage_excerpts", []).append(ex)
                        existing_cids.add(cid)
                pkt_dict["passage_excerpts"].sort(key=lambda e: (int(e.get("chapter_index", 0)), int(e.get("char_offset", 0))))
                # Re-validate via NeonAuditPacket.from_dict round-trip to guarantee 100% schema integrity!
                verified_pkt = ncb.NeonAuditPacket.from_dict(pkt_dict)
                pkt_path = verified_pkt.save_json(packets_dir / f"{verified_pkt.packet_id}.json")
                packet_files.append(pkt_path.name)
            built_via_ncb = True

        if not built_via_ncb:
            # Partition cases into compact JSON batches (~12 Stage-1 candidates + all relevant anchors/excerpts)
            batches = [
                book_cases[i : i + cases_per_packet]
                for i in range(0, max(1, len(book_cases)), cases_per_packet)
            ]
            for b_idx, batch_cases in enumerate(batches, start=1):
                pkt_id = f"pkt_{book.book_id}_{b_idx:03d}"
                ref_cids = {cid for c in batch_cases for cid in c.get("evidence_chapter_ids", ())}
                batch_anchors = [
                    a for a in book_anchors if (not ref_cids or a["chapter_id"] in ref_cids or b_idx == 1)
                ][:20]
                for a in batch_anchors:
                    ref_cids.add(a["chapter_id"])
                pkt_excerpts = [
                    ex for cid, ex in sorted(excerpts_by_cid.items(), key=lambda kv: kv[1]["chapter_index"])
                    if cid in ref_cids or len(excerpts_by_cid) <= 16
                ][:20]
                pkt_obj = {
                    "schema_version": SCHEMA_VERSION,
                    "packet_id": pkt_id,
                    "book_id": book.book_id,
                    "author_id": book.author_id,
                    "book_title": book.title,
                    "language": book.language,
                    "length_tier": book.length_tier,
                    "total_book_chapters": len(book.chapters),
                    "estimated_book_tokens": book.estimated_tokens,
                    "passage_excerpts": pkt_excerpts,
                    "state_change_anchors": batch_anchors,
                    "stage1_candidates": batch_cases,
                    "target_stage2_categories": list(STAGE2_NEON_CAUSAL_CATEGORIES),
                    "pre_filter_rejected": book_rejected if b_idx == 1 else [],
                    "instructions": {
                        "audit_prompt": (
                            "Audit every stage1_candidate strictly (PASS / REJECT / REVISE with rationale) against "
                            "passage_excerpts, then author ultra-hard Stage-2 implicit causal-consequence questions "
                            "using state_change_anchors (e.g., right-arm amputation -> 1 year later which hand holds "
                            "the weapon -> left hand; forbidden_wrong_answers=['right hand'])."
                        ),
                        "min_new_stage2_questions": 2,
                        "max_new_stage2_questions": 6,
                    },
                }
                pkt_path = packets_dir / f"{pkt_id}.json"
                pkt_path.write_text(json.dumps(pkt_obj, indent=2, ensure_ascii=False), encoding="utf-8")
                packet_files.append(pkt_path.name)

    with qa_out_path.open("w", encoding="utf-8") as qf:
        for row in all_valid_cases:
            qf.write(json.dumps(row, ensure_ascii=False) + "\n")
    with anchors_out_path.open("w", encoding="utf-8") as af:
        for row in all_anchors:
            af.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "eval_books_selected_for_qa": len(target_books),
        "eval_books_total": len(eval_books),
        "chapters_scanned": total_chapters_scanned,
        "stage1_valid_cases": len(all_valid_cases),
        "stage1_pre_filter_rejected": total_rejected,
        "state_change_anchors": len(all_anchors),
        "neon_audit_packets": len(packet_files),
        "packet_files": sorted(packet_files),
        "deepseek_usage": extractor.usage_stats(),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Eval Novel Serialization & Google Drive Resumable Persistence
# ---------------------------------------------------------------------------


def save_eval_novels_jsonl_gz(
    eval_books: Sequence[NormalizedBook],
    output_dir: Path,
    *,
    per_book_selected: Sequence[NormalizedBook] | None = None,
) -> list[Path]:
    """Write individual `eval_novels/<book_id>.jsonl.gz` for QA-targeted eval books + full reserve archives."""
    eval_dir = output_dir / "eval_novels"
    eval_dir.mkdir(parents=True, exist_ok=True)
    individual_books = list(per_book_selected) if per_book_selected is not None else list(eval_books)
    written: list[Path] = []
    for bk in individual_books:
        out_p = eval_dir / f"{bk.book_id}.jsonl.gz"
        with gzip.open(out_p, "wt", encoding="utf-8", compresslevel=5) as fh:
            for ch in bk.chapters:
                fh.write(json.dumps(ch.to_dict(), ensure_ascii=False) + "\n")
        written.append(out_p)

    # Also write compact per-language full 30% held-out eval archives so 100% of eval books are backed up on Drive
    for lang in SUPPORTED_LANGUAGES:
        lb = [b for b in eval_books if b.language == lang]
        if not lb:
            continue
        arch_p = output_dir / f"eval_corpus_all_{lang}.jsonl.gz"
        with gzip.open(arch_p, "wt", encoding="utf-8", compresslevel=5) as fh:
            for bk in lb:
                for ch in bk.chapters:
                    fh.write(json.dumps(ch.to_dict(), ensure_ascii=False) + "\n")
    return written


def upload_outputs_to_drive(
    *,
    drive: Any,
    output_dir: Path,
    novels_folder_id: str,
    eval_novels_folder_id: str,
    packets_folder_id: str,
    resume: bool = True,
) -> dict[str, Any]:
    """Upload all manifests, train corpus, eval novels, QA JSONL, and Neon packets to Drive."""
    uploaded: list[str] = []
    skipped: list[str] = []

    def _sync_one(local_p: Path, folder_id: str, mime: str) -> None:
        if not local_p.is_file() or not folder_id:
            return
        drive.token_store.maybe_reload_token()
        if resume:
            existing = drive.find_file_in_folder(folder_id, local_p.name)
            if existing is not None and existing.size == local_p.stat().st_size:
                skipped.append(local_p.name)
                return
        res = drive.upload_file_resumable(local_p, folder_id, mime_type=mime)
        uploaded.append(f"{res.remote_name} ({res.remote_bytes} B)")

    for fname, mime in (
        ("split_manifest.json", "application/json"),
        ("train_manifest.json", "application/json"),
        ("corpus_stats.json", "application/json"),
        ("build_summary.json", "application/json"),
        ("novel_train_corpus.jsonl.gz", "application/gzip"),
        ("eval_corpus_all_zh.jsonl.gz", "application/gzip"),
        ("eval_corpus_all_en.jsonl.gz", "application/gzip"),
        ("qa_stage1_deepseek.jsonl", "application/json"),
        ("state_change_anchors.jsonl", "application/json"),
    ):
        _sync_one(output_dir / fname, novels_folder_id, mime)

    eval_dir = output_dir / "eval_novels"
    if eval_dir.is_dir() and eval_novels_folder_id:
        for p in sorted(eval_dir.glob("*.jsonl.gz")):
            _sync_one(p, eval_novels_folder_id, "application/gzip")

    pkt_dir = output_dir / "neon_audit_packets"
    if pkt_dir.is_dir() and packets_folder_id:
        pkt_paths = sorted(pkt_dir.glob("*.json"))
        up_lock = threading.Lock()

        def _sync_pkt(p: Path) -> None:
            drive.token_store.maybe_reload_token()
            if resume:
                ex = drive.find_file_in_folder(packets_folder_id, p.name)
                if ex is not None and ex.size == p.stat().st_size:
                    with up_lock:
                        skipped.append(p.name)
                    return
            res = drive.upload_file_resumable(p, packets_folder_id, mime_type="application/json")
            with up_lock:
                uploaded.append(f"{res.remote_name} ({res.remote_bytes} B)")

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_sync_pkt, p) for p in pkt_paths]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    return {"uploaded_count": len(uploaded), "skipped_count": len(skipped), "uploaded_sample": uploaded[:20]}


# ---------------------------------------------------------------------------
# Main CLI Orchestration
# ---------------------------------------------------------------------------


def compute_corpus_stats(books: Sequence[NormalizedBook]) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "total_books": len(books),
        "by_language": {},
    }
    for lang in SUPPORTED_LANGUAGES:
        lb = [b for b in books if b.language == lang]
        by_split: dict[str, dict[str, Any]] = {}
        for sp in ("train", "eval"):
            sb = [b for b in lb if b.split == sp]
            by_tier: dict[str, int] = defaultdict(int)
            for b in sb:
                by_tier[b.length_tier] += 1
            by_split[sp] = {
                "books": len(sb),
                "zh_chars": sum(b.zh_chars for b in sb),
                "en_words": sum(b.en_words for b in sb),
                "estimated_tokens": sum(b.estimated_tokens for b in sb),
                "chapters": sum(len(b.chapters) for b in sb),
                "by_tier": dict(sorted(by_tier.items())),
            }
        epics = [
            {
                "book_id": b.book_id,
                "title": b.title,
                "split": b.split,
                "estimated_tokens": b.estimated_tokens,
                "zh_chars": b.zh_chars,
                "en_words": b.en_words,
                "chapters": len(b.chapters),
            }
            for b in lb
            if b.length_tier == "ultra_20m" or b.is_continuous_epic
        ]
        stats["by_language"][lang] = {
            "total_books": len(lb),
            "total_zh_chars": sum(b.zh_chars for b in lb),
            "total_en_words": sum(b.en_words for b in lb),
            "total_estimated_tokens": sum(b.estimated_tokens for b in lb),
            "splits": by_split,
            "epics_20m": epics,
        }
    return stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build StrataQ-NovelBench-20M bilingual corpus (100M+ ZH chars, 100M+ EN words, 2x 20M-tok epics) & Stage-1 DeepSeek QA packets"
    )
    parser.add_argument("--phase", choices=("full", "harvest_only", "stage1_qa_only"), default="full")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--source-manifest-json", default="", help="Optional external JSON overriding VERIFIED_SOURCE_MANIFEST")
    parser.add_argument("--tokenizer-dir", default="", help="Optional lightweight Qwen4 tokenizer JSON dir (no weights)")
    parser.add_argument("--token-file", default="/content/.drive_access_tok")
    parser.add_argument("--drive-novels-folder-id", default="")
    parser.add_argument("--drive-eval-novels-folder-id", default="")
    parser.add_argument("--drive-packets-folder-id", default="")
    parser.add_argument("--drive-user-novels-folder-id", default="")
    parser.add_argument("--target-zh-chars", type=int, default=105_000_000)
    parser.add_argument("--target-en-words", type=int, default=105_000_000)
    parser.add_argument("--epic-min-tokens", type=int, default=20_000_000)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--max-train-episodes", type=int, default=24_000)
    parser.add_argument("--deepseek-key-file", default="")
    parser.add_argument("--deepseek-model", default=DEFAULT_DEEPSEEK_MODEL)
    parser.add_argument("--deepseek-base-url", default=DEFAULT_DEEPSEEK_BASE_URL)
    parser.add_argument("--deepseek-workers", type=int, default=24)
    parser.add_argument("--max-qa-eval-books-per-lang", type=int, default=24, help="Stratified eval books per language for Stage-1 QA (0=all; epics ALWAYS included)")
    parser.add_argument("--max-qa-chapters-per-book", type=int, default=24)
    parser.add_argument("--max-qa-chapters-epic", type=int, default=80)
    parser.add_argument("--cases-per-packet", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-stage1-qa", action="store_true")
    parser.add_argument("--upload-to-drive", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run end-to-end verification locally on CPU using pure stdlib fixtures (0 network, 0 ML deps)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.monotonic()

    if args.dry_run and not args.output_dir:
        tmp_ctx: Any = tempfile.TemporaryDirectory(prefix="strataq_novel20m_dryrun_")
        out_dir = Path(tmp_ctx.name)
    else:
        tmp_ctx = contextlib.nullcontext()
        out_dir = Path(args.output_dir or "/content/work_novel_20m/novels_20m_out")
        out_dir.mkdir(parents=True, exist_ok=True)

    with tmp_ctx:
        tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else None
        tokenizer = NovelTokenizer(tok_dir)

        drive: Any = None
        if not args.dry_run and (args.upload_to_drive or args.drive_user_novels_folder_id):
            if Path(args.token_file).is_file():
                import stage2_real_qwen4_train as s2

                tok_store = s2.DriveTokenStore(token_file=args.token_file, delete_after_read=False)
                drive = s2.DriveRestClient(tok_store)

        books: list[NormalizedBook] = []
        reloaded_eval_only = False
        if args.dry_run:
            books = build_dry_run_fixture_books(tokenizer)
        elif args.phase == "stage1_qa_only":
            # Pull prior split_manifest.json + train_manifest.json + build_summary.json + eval_novels/*.jsonl.gz from Drive
            if drive is not None and args.drive_novels_folder_id:
                for mf_name in ("split_manifest.json", "train_manifest.json", "build_summary.json"):
                    if not (out_dir / mf_name).is_file():
                        rf_m = drive.find_file_in_folder(args.drive_novels_folder_id, mf_name)
                        if rf_m is not None:
                            drive.download_file_ranged(rf_m, out_dir / mf_name, num_streams=1)
            if drive is not None and args.drive_eval_novels_folder_id:
                eval_dir = out_dir / "eval_novels"
                eval_dir.mkdir(parents=True, exist_ok=True)
                for rf in drive.list_folder_recursive(args.drive_eval_novels_folder_id):
                    if rf.name.endswith(".jsonl.gz"):
                        dest = eval_dir / rf.name
                        if not dest.is_file() or dest.stat().st_size != rf.size:
                            drive.download_file_ranged(rf, dest, num_streams=1)
            books = load_eval_books_from_disk(out_dir)
            if books:
                reloaded_eval_only = True
                _log(f"[stage1_qa_only] Reloaded {len(books)} pre-harvested eval novels directly (skipped re-harvest!)")
            else:
                raise RuntimeError("stage1_qa_only requested but no split_manifest.json + eval_novels/*.jsonl.gz found!")
        else:
            manifest: list[dict[str, Any]] = list(VERIFIED_SOURCE_MANIFEST)
            if args.source_manifest_json and Path(args.source_manifest_json).is_file():
                manifest = json.loads(Path(args.source_manifest_json).read_text(encoding="utf-8"))
            if not manifest:
                raise RuntimeError(
                    "VERIFIED_SOURCE_MANIFEST is empty — populate verified open-access/public-domain "
                    "sources or pass --source-manifest-json before running non-dry-run harvest!"
                )
            # Validate every source repo against copyright/quality exclusion list upfront!
            for spec in manifest:
                for rk in ("repo_id", "primary_repo_id", "supplement_repo_id", "tales_repo_id", "wiki_repo_id"):
                    if spec.get(rk):
                        assert_repo_allowed(str(spec[rk]))

            seen_hashes: set[str] = set()
            zh_accum = 0
            en_accum = 0
            for spec in manifest:
                lang = str(spec["language"])
                kind = str(spec["kind"])
                rem = (
                    max(0, int(args.target_zh_chars) - zh_accum)
                    if lang == "zh"
                    else max(0, int(args.target_en_words) - en_accum)
                )
                if rem <= 0 and not spec.get("always_include", False):
                    continue
                try:
                    if kind == "hf_dataset":
                        got = harvest_from_hf_dataset(
                            spec,
                            tokenizer,
                            remaining_volume=max(rem, 10_000_000),
                            seen_hashes=seen_hashes,
                        )
                    elif kind == "hf_chapter_grouped":
                        got = harvest_hf_chapter_grouped(
                            spec,
                            tokenizer,
                            remaining_volume=max(rem, 10_000_000),
                            seen_hashes=seen_hashes,
                        )
                    elif kind == "epic_zh_chronicle":
                        ep = harvest_epic_zh_dynastic_chronicle(
                            spec,
                            tokenizer,
                            epic_min_tokens=int(args.epic_min_tokens),
                        )
                        got = [ep] if ep is not None else []
                    elif kind == "epic_en_scp":
                        ep = harvest_epic_en_scp_universe(
                            spec,
                            tokenizer,
                            epic_min_tokens=int(args.epic_min_tokens),
                        )
                        got = [ep] if ep is not None else []
                    elif kind == "http_url":
                        got = harvest_from_http_urls(spec, tokenizer, seen_hashes=seen_hashes)
                    else:
                        _log(f"Skipping unsupported source kind={kind!r} ({spec.get('source_id')})")
                        continue
                except Exception as src_exc:
                    _log(f"Source {spec.get('source_id')} warn (continuing with remaining sources): {src_exc}")
                    continue
                books.extend(got)
                for b in got:
                    if b.language == "zh":
                        zh_accum += b.zh_chars
                    else:
                        en_accum += b.en_words

            if args.drive_user_novels_folder_id and drive is not None:
                books.extend(
                    harvest_user_novels_from_drive(
                        drive,
                        args.drive_user_novels_folder_id,
                        tokenizer,
                        work_dir=out_dir / "_tmp_drive",
                        seen_hashes=seen_hashes,
                    )
                )

            for lang in SUPPORTED_LANGUAGES:
                books = ensure_continuous_20m_epic(
                    books,
                    lang,
                    epic_min_tokens=int(args.epic_min_tokens),
                    tokenizer=tokenizer,
                )

        # Strict book/author/series disjoint 70/30 split (unless reloaded eval-only)
        if reloaded_eval_only:
            prior_summary: dict[str, Any] = {}
            if (out_dir / "build_summary.json").is_file():
                with contextlib.suppress(Exception):
                    prior_summary = json.loads((out_dir / "build_summary.json").read_text(encoding="utf-8"))
            disjoint_audit = prior_summary.get("disjointness_audit") or {
                "clean": True,
                "reloaded_eval_only": True,
                "eval_books": len(books),
            }
            train_books: list[NormalizedBook] = []
            eval_books = books
            corpus_stats = prior_summary.get("corpus_stats") or compute_corpus_stats(books)
            eval_files = sorted((out_dir / "eval_novels").glob("*.jsonl.gz"))
            train_summary = prior_summary.get("train_corpus_summary") or {}
        else:
            disjoint_audit = assign_disjoint_train_eval_split(
                books,
                train_ratio=float(args.train_ratio),
                seed=int(args.seed),
            )
            train_books = [b for b in books if b.split == "train"]
            eval_books = [b for b in books if b.split == "eval"]

            corpus_stats = compute_corpus_stats(books)
            split_manifest = {
                "schema_version": SCHEMA_VERSION,
                "benchmark": NOVEL_BENCH_NAME,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "dry_run": bool(args.dry_run),
                "disjointness_audit": disjoint_audit,
                "corpus_stats": corpus_stats,
                "books": [b.manifest_entry() for b in books],
            }
            train_manifest = {
                "schema_version": SCHEMA_VERSION,
                "book_ids": sorted(b.book_id for b in train_books),
                "author_ids": sorted({b.author_id for b in train_books}),
                "books": [b.manifest_entry() for b in train_books],
            }
            (out_dir / "split_manifest.json").write_text(
                json.dumps(split_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_dir / "train_manifest.json").write_text(
                json.dumps(train_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_dir / "corpus_stats.json").write_text(
                json.dumps(corpus_stats, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            qa_target_books = select_eval_books_for_stage1_qa(
                eval_books, max_books_per_lang=int(args.max_qa_eval_books_per_lang)
            )
            eval_files = save_eval_novels_jsonl_gz(eval_books, out_dir, per_book_selected=qa_target_books)
        if not reloaded_eval_only:
            train_summary = {}
        if args.phase in ("full", "harvest_only"):
            train_summary = build_novel_train_corpus_gz(
                train_books,
                eval_books,
                tokenizer,
                out_dir / "novel_train_corpus.jsonl.gz",
                max_train_episodes=int(args.max_train_episodes),
                seed=int(args.seed),
            )

        # Stage-1 DeepSeek Bulk QA + Causal State-Change Anchor Packets
        stage1_summary: dict[str, Any] = {}
        run_stage1 = (args.phase in ("full", "stage1_qa_only")) and not args.skip_stage1_qa
        if run_stage1:
            extractor = DeepSeekNovelExtractor(
                api_key_file=args.deepseek_key_file or None,
                base_url=args.deepseek_base_url,
                model=args.deepseek_model,
                cache_path=out_dir / "deepseek_stage1_cache.jsonl",
                dry_run=bool(args.dry_run),
            )
            train_b_ids = sorted(b.book_id for b in train_books)
            train_a_ids = sorted({b.author_id for b in train_books})
            if reloaded_eval_only and (out_dir / "train_manifest.json").is_file():
                with contextlib.suppress(Exception):
                    tm = json.loads((out_dir / "train_manifest.json").read_text(encoding="utf-8"))
                    train_b_ids = sorted(set(tm.get("book_ids") or ()))
                    train_a_ids = sorted(set(tm.get("author_ids") or ()))
            stage1_summary = run_stage1_deepseek_extraction_and_packets(
                eval_books,
                extractor,
                out_dir,
                train_book_ids=train_b_ids,
                train_author_ids=train_a_ids,
                max_workers=int(args.deepseek_workers),
                max_chapters_per_book=int(args.max_qa_chapters_per_book),
                max_chapters_epic=int(args.max_qa_chapters_epic),
                max_books_per_lang=int(args.max_qa_eval_books_per_lang),
                cases_per_packet=int(args.cases_per_packet),
            )

        summary: dict[str, Any] = {
            "ok": True,
            "schema_version": SCHEMA_VERSION,
            "benchmark": NOVEL_BENCH_NAME,
            "mode": "dry_run" if args.dry_run else args.phase,
            "novel_causal_bench_imported": _try_import_novel_causal_bench() is not None,
            "disjointness_audit": disjoint_audit,
            "corpus_stats": corpus_stats,
            "eval_novel_files": len(eval_files),
            "train_corpus_summary": train_summary,
            "stage1_qa_summary": stage1_summary,
            "elapsed_s": round(time.monotonic() - t_all, 2),
        }
        (out_dir / "build_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if not args.dry_run and args.upload_to_drive and drive is not None:
            summary["drive_upload"] = upload_outputs_to_drive(
                drive=drive,
                output_dir=out_dir,
                novels_folder_id=args.drive_novels_folder_id,
                eval_novels_folder_id="" if reloaded_eval_only else args.drive_eval_novels_folder_id,
                packets_folder_id=args.drive_packets_folder_id,
                resume=bool(args.resume),
            )
            (out_dir / "build_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
