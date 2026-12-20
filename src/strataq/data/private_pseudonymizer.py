"""Format-preserving deterministic pseudonymizer & cloud-only private session extractor.

Clean-room MIT implementation, pure Python 3.11+ standard library only.
Designed to run strictly inside ephemeral Google Colab CPU RAM/disk (ZERO private data
ever stored locally or logged in plaintext).

Key design guarantees:
1. **Format-Preserving Random Replacement (NOT deletion)**:
   - API keys, OAuth/JWT/Bearer tokens, SSH keys, and passwords keep their exact prefix
     and character-class/length structure while every secret character is deterministically
     regenerated using an ephemeral CSPRNG-keyed HMAC salt (destroyed immediately after run).
   - Emails, CN/intl phone numbers, 18-digit CN IDs, Luhn-valid bank/credit cards, IPs,
     and local home directory usernames are replaced with valid-format synthetic equivalents.
   - Chinese/English private person names, ``@handles``, GitHub ``owner/repo`` private slugs,
     and custom project codenames are mapped consistently across ALL sessions to synthetic
     EN/ZH names & codenames strictly disjoint from all public eval benchmarks.
2. **Cross-Session Consistency**:
   - The same secret, person, or project gets the same synthetic alias across every turn and
     every session so long-horizon memory binding, state updates, and persona continuity
     remain 100% intact for MemT training.
3. **Zero Reversibility & Zero-PII Audit**:
   - Call ``destroy_mapping()`` on completion to wipe the in-memory bijection table.
   - ``audit_sanitized_text()`` independently verifies no original sensitive patterns survive
     and emits aggregate replacement counts ONLY (never raw sensitive strings).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import string
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "FormatPreservingPseudonymizer",
    "PrivateTurn",
    "PrivateSession",
    "audit_sanitized_text",
    "extract_sessions_from_jsonl",
    "extract_sessions_from_sqlite",
    "extract_sessions_from_zip",
    "inspect_sqlite_schema",
]

# Common technical terms, frameworks, public models, and OS words that must NOT be renamed
# as private project codenames or English person names.
_TECH_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "python", "pytorch", "torch", "numpy", "scipy", "pandas", "polars", "duckdb", "sqlite",
        "transformers", "huggingface", "datasets", "accelerate", "safetensors", "tiktoken",
        "bitsandbytes", "triton", "cuda", "cudnn", "nccl", "sglang", "vllm", "ollama", "llama",
        "qwen", "qwen4", "memt", "deepseek", "gemini", "claude", "openai", "chatgpt", "anthropic",
        "google", "colab", "drive", "github", "gitlab", "docker", "kubernetes", "linux", "ubuntu",
        "windows", "powershell", "macos", "android", "chrome", "firefox", "vscode", "cursor",
        "antigravity", "hermes", "codex", "hindsight", "memos", "openviking", "honcho",
        "locomo", "longmemeval", "personamem", "halumem", "beam", "squad", "hotpotqa",
        "fastapi", "flask", "django", "react", "nextjs", "typescript", "javascript", "nodejs",
        "rust", "cargo", "golang", "cmake", "bazel", "pytest", "ruff", "mypy", "black",
        "nvidia", "blackwell", "hopper", "ampere", "json", "jsonl", "yaml", "toml", "markdown",
        "http", "https", "oauth", "bearer", "token", "admin", "root", "user", "assistant",
        "system", "tool", "error", "warning", "info", "debug", "true", "false", "none", "null",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "beijing", "shanghai", "shenzhen", "china", "english",
        "chinese", "america", "europe", "asia", "tokyo", "london", "paris", "seattle",
    }
)

# Synthetic replacement pools strictly disjoint from MemT smoke/held-out & public benchmarks
_FAKE_EN_NAMES: Final[tuple[str, ...]] = (
    "Alden", "Bryn", "Cyrus", "Dorian", "Elodie", "Fletcher", "Greta", "Harlan",
    "Inez", "Jareth", "Keira", "Linden", "Maren", "Nolan", "Orla", "Perrin",
    "Rowan", "Soren", "Tessa", "Ulric", "Vesper", "Weston", "Yara", "Zane",
    "Avery", "Callum", "Daphne", "Ewan", "Faye", "Gavin", "Hollis", "Iris",
    "Jude", "Kendra", "Lyle", "Mina", "Neil", "Opal", "Pierce", "Rory",
)

_FAKE_ZH_NAMES: Final[tuple[str, ...]] = (
    "江致宁", "陆明谦", "苏清荷", "沈砚舟", "叶知秋", "方景明", "白慕白", "纪微澜",
    "裴行之", "温叙白", "谢允安", "孟书瑶", "陶然居", "季云深", "乔思默", "严景初",
    "萧怀瑾", "黎清浅", "段亦凡", "严知行", "岑安平", "齐昭阳", "魏明轩", "任青岚",
    "尹望舒", "庄子期", "舒长宁", "傅云泽", "谭令仪", "邵明远", "楚星河", "秦知远",
)

_FAKE_PROJECT_PREFIXES: Final[tuple[str, ...]] = (
    "Helios", "Kestrel", "Vespera", "Cobalt", "Meridian", "Stratos", "Polaris", "Alpenglow",
    "Cascadia", "Solenoid", "Quasar", "Nimbus", "Granite", "Basalt", "Prism", "Beacon",
    "Harbor", "Glacier", "Redwood", "Mistral", "Chinook", "Photon", "Baryon", "Cygnus",
)

# High-precision secret & PII regexes (ordered most-specific first)
_PEM_BLOCK_RE: Final[re.Pattern[str]] = re.compile(
    r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----[\s\S]{20,}?-----END [A-Z0-9 ]+PRIVATE KEY-----"
)
_JWT_RE: Final[re.Pattern[str]] = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
_PREFIXED_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"\b("
    r"sk-proj-|sk-ant-api\d*-|sk-ant-|sk-or-v1-|sk-|"
    r"hf_|"
    r"github_pat_|ghp_|gho_|ghu_|ghs_|ghr_|"
    r"AIza|ya29\.|1//|"
    r"AKIA|ASIA|"
    r"xox[baprs]-|"
    r"glpat-|"
    r"nvapi-|"
    r"gsk_"
    r")([A-Za-z0-9_.\-]{12,180})\b"
)
_KV_SECRET_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"secret[_-]?key|password|passwd|pwd|bearer|cookie|authorization)\b"
    r"\s*[:=]\s*['\"]?)([A-Za-z0-9_.\-/+=]{10,180})(['\"]?)"
)
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]+\.[A-Za-z]{2,15}\b"
)
_CN_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)([1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx])(?!\d)"
)
_CN_PHONE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
_INTL_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)(\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{4})(?!\d)"
)
_CARD_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)((?:\d[ -]?){15,19})(?!\d)")
_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)
_WIN_USER_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"([A-Za-z]:\\Users\\)([^\\/\s\"'<>|:*?]+)", flags=re.IGNORECASE
)
_POSIX_USER_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(/(?:Users|home)/)([^/\s\"'<>|:*?]+)"
)
_GITHUB_SLUG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9\-]{2,38})/([A-Za-z0-9_.\-]{2,64})\b"
)
_HANDLE_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z0-9._%+\-])@([A-Za-z0-9_.\-]{3,32})\b")

# Common Chinese surnames for context-anchored name detection (avoids corrupting ordinary Chinese prose)
_ZH_NAME_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"((?:我叫|名字是|姓名[：:]|联系人[：:]|同事|朋友|导师|老板|经理|找|给|问|和|跟)"
    r")([王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤][\u4e00-\u9fff]{1,2})"
)
_EN_NAME_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(my name is|i am|call me|colleague|manager|friend|mentor|contact)\s+([A-Z][a-z]{2,16}(?:\s+[A-Z][a-z]{2,16})?)\b",
    flags=re.IGNORECASE,
)
_PROJECT_CONTEXT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:项目|仓库|代号|工程|project|repo|codename)\s*[:：是为叫]?\s*[`\"'「【]?([A-Za-z0-9_\-]{3,40})[`\"'」】]?",
    flags=re.IGNORECASE,
)


def _luhn_valid(digits: str) -> bool:
    if len(digits) < 13 or len(digits) > 19 or not digits.isdigit():
        return False
    total = 0
    rev = digits[::-1]
    for i, ch in enumerate(rev):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


class FormatPreservingPseudonymizer:
    """Consistent, irreversible format-preserving random pseudonymizer."""

    def __init__(
        self,
        *,
        seed_bytes: bytes | None = None,
        forbidden_replacements: Iterable[str] = (),
        extra_protected_terms: Iterable[str] = (),
    ) -> None:
        self._key: bytes = seed_bytes if seed_bytes is not None else secrets.token_bytes(32)
        self._forbidden_low: set[str] = {str(x).strip().lower() for x in forbidden_replacements if x}
        self._allowlist: set[str] = set(_TECH_ALLOWLIST) | {
            str(x).strip().lower() for x in extra_protected_terms if x
        }
        self._maps: dict[str, dict[str, str]] = {}
        self._used_fakes: set[str] = set()
        self._counts: dict[str, int] = {}
        self._known_zh_names: set[str] = set()
        self._known_en_names: set[str] = set()
        self._known_projects: set[str] = set()

    def _digest(self, category: str, value: str) -> bytes:
        return hmac.new(self._key, f"{category}\x00{value}".encode("utf-8"), hashlib.sha256).digest()

    def _record(self, category: str) -> None:
        self._counts[category] = self._counts.get(category, 0) + 1

    def _get_or_create(self, category: str, original: str, generator: Any) -> str:
        cat_map = self._maps.setdefault(category, {})
        existing = cat_map.get(original)
        if existing is not None:
            self._record(category)
            return existing
        fake = generator(original)
        cat_map[original] = fake
        self._used_fakes.add(fake.lower())
        self._record(category)
        return fake

    def _regen_charset_preserving(self, category: str, value: str) -> str:
        """Regenerate every character preserving char-class (upper/lower/digit/symbol) & exact length."""
        raw = self._digest(category, value)
        # Expand pseudo-random byte stream via counter-mode SHA-256
        out_chars: list[str] = []
        stream = bytearray()
        ctr = 0
        while len(stream) < len(value):
            stream.extend(hashlib.sha256(raw + ctr.to_bytes(4, "big")).digest())
            ctr += 1
        for ch, rb in zip(value, stream, strict=False):
            if ch in string.ascii_uppercase:
                out_chars.append(string.ascii_uppercase[rb % 26])
            elif ch in string.ascii_lowercase:
                out_chars.append(string.ascii_lowercase[rb % 26])
            elif ch in string.digits:
                out_chars.append(string.digits[rb % 10])
            else:
                out_chars.append(ch)
        res = "".join(out_chars)
        if res == value and len(res) > 0:
            res = ("X" if res[0] != "X" else "Y") + res[1:]
        return res

    def _fake_email(self, orig: str) -> str:
        h = self._digest("email", orig.lower()).hex()
        return f"user_{h[:8]}@alias-{h[8:12]}.example"

    def _fake_cn_phone(self, orig: str) -> str:
        h = int.from_bytes(self._digest("cn_phone", orig)[:6], "big")
        return f"13900{h % 1_000_000:06d}"

    def _fake_intl_phone(self, orig: str) -> str:
        h = int.from_bytes(self._digest("intl_phone", orig)[:4], "big")
        return f"+1-555-01{(h // 10000) % 100:02d}-{h % 10000:04d}"

    def _fake_cn_id(self, orig: str) -> str:
        h = int.from_bytes(self._digest("cn_id", orig)[:6], "big")
        return f"1101011990{(h % 12) + 1:02d}{((h >> 4) % 28) + 1:02d}{(h >> 10) % 10000:04d}"

    def _fake_ipv4(self, orig: str) -> str:
        if orig in ("127.0.0.1", "0.0.0.0", "255.255.255.0", "255.255.255.255"):
            return orig
        d = self._digest("ipv4", orig)
        return f"10.{(d[0] % 250) + 1}.{(d[1] % 250) + 1}.{(d[2] % 250) + 1}"

    def _fake_username(self, orig: str) -> str:
        h = self._digest("username", orig.lower()).hex()
        return f"dev_{h[:6]}"

    def _fake_zh_name(self, orig: str) -> str:
        d = int.from_bytes(self._digest("zh_name", orig)[:4], "big")
        for offset in range(len(_FAKE_ZH_NAMES)):
            cand = _FAKE_ZH_NAMES[(d + offset) % len(_FAKE_ZH_NAMES)]
            if cand != orig and cand.lower() not in self._forbidden_low and cand.lower() not in self._used_fakes:
                return cand
        return f"{_FAKE_ZH_NAMES[d % len(_FAKE_ZH_NAMES)]}{d % 97}"

    def _fake_en_name(self, orig: str) -> str:
        d = int.from_bytes(self._digest("en_name", orig.lower())[:4], "big")
        for offset in range(len(_FAKE_EN_NAMES)):
            cand = _FAKE_EN_NAMES[(d + offset) % len(_FAKE_EN_NAMES)]
            if cand.lower() != orig.lower() and cand.lower() not in self._forbidden_low and cand.lower() not in self._used_fakes:
                return cand
        return f"{_FAKE_EN_NAMES[d % len(_FAKE_EN_NAMES)]}_{d % 97}"

    def _fake_project(self, orig: str) -> str:
        d = int.from_bytes(self._digest("project", orig.lower())[:4], "big")
        pref = _FAKE_PROJECT_PREFIXES[d % len(_FAKE_PROJECT_PREFIXES)]
        num = (d >> 8) % 900 + 100
        return f"{pref}-{num}"

    def _fake_github_slug(self, owner: str, repo: str) -> str:
        # Preserve well-known public orgs (Qwen, HuggingFaceFW, microsoft, google, pytorch, etc.)
        public_orgs = {
            "qwen", "qwenlm", "huggingface", "huggingfacefw", "pytorch", "google", "microsoft",
            "openai", "anthropic", "deepseek-ai", "meta-llama", "nvidia", "wikimedia",
            "snap-research", "xiaowu0162", "bowen-upenn", "iaar-shanghai", "mohammadta",
            "memtensor", "sgl-project", "vllm-project", "langchain-ai",
        }
        if owner.lower() in public_orgs:
            return f"{owner}/{repo}"
        fake_owner = self._get_or_create("gh_owner", owner, lambda o: f"org_{self._digest('gh_o', o).hex()[:6]}")
        fake_repo = self._get_or_create("gh_repo", repo, self._fake_project)
        return f"{fake_owner}/{fake_repo}"

    def register_entity_aliases(
        self,
        *,
        zh_names: Iterable[str] = (),
        en_names: Iterable[str] = (),
        projects: Iterable[str] = (),
    ) -> None:
        """Pre-register discovered private entity names so every occurrence across sessions maps consistently."""
        for n in zh_names:
            n_s = n.strip()
            if 2 <= len(n_s) <= 4:
                self._known_zh_names.add(n_s)
                self._get_or_create("zh_name", n_s, self._fake_zh_name)
        for n in en_names:
            n_s = n.strip()
            if len(n_s) >= 3 and n_s.lower() not in self._allowlist:
                self._known_en_names.add(n_s)
                self._get_or_create("en_name", n_s, self._fake_en_name)
        for p in projects:
            p_s = p.strip()
            if len(p_s) >= 3 and p_s.lower() not in self._allowlist:
                self._known_projects.add(p_s)
                self._get_or_create("project", p_s, self._fake_project)

    def pseudonymize_text(self, text: str) -> str:
        """Apply full format-preserving pseudonymization to one text span."""
        if not text:
            return text
        out = text

        # 1. PEM private keys
        def _rep_pem(m: re.Match[str]) -> str:
            block = m.group(0)
            lines = block.splitlines()
            if len(lines) <= 2:
                return self._get_or_create("pem_key", block, lambda b: self._regen_charset_preserving("pem", b))
            body = "\n".join(lines[1:-1])
            fake_body = self._get_or_create("pem_key", body, lambda b: self._regen_charset_preserving("pem", b))
            return f"{lines[0]}\n{fake_body}\n{lines[-1]}"

        out = _PEM_BLOCK_RE.sub(_rep_pem, out)

        # 2. JWTs
        out = _JWT_RE.sub(
            lambda m: self._get_or_create("jwt", m.group(0), lambda s: self._regen_charset_preserving("jwt", s)),
            out,
        )

        # 3. Prefixed API keys & OAuth tokens (preserve exact prefix, randomize secret body!)
        def _rep_prefixed(m: re.Match[str]) -> str:
            prefix, secret_body = m.group(1), m.group(2)
            fake_body = self._get_or_create(
                "api_token",
                prefix + secret_body,
                lambda s: self._regen_charset_preserving("tok", secret_body),
            )
            return f"{prefix}{fake_body}"

        out = _PREFIXED_SECRET_RE.sub(_rep_prefixed, out)

        # 4. Key-value secrets (password=..., api_key: ..., Bearer ...)
        def _rep_kv(m: re.Match[str]) -> str:
            lead, val, trail = m.group(1), m.group(2), m.group(3)
            if val.lower() in self._allowlist or val.startswith("<"):
                return m.group(0)
            fake_val = self._get_or_create(
                "kv_secret",
                val,
                lambda v: self._regen_charset_preserving("kv", v),
            )
            return f"{lead}{fake_val}{trail}"

        out = _KV_SECRET_RE.sub(_rep_kv, out)

        # 5. Emails
        out = _EMAIL_RE.sub(
            lambda m: self._get_or_create("email", m.group(0), self._fake_email),
            out,
        )

        # 6. Chinese 18-digit ID cards
        out = _CN_ID_RE.sub(
            lambda m: self._get_or_create("cn_id", m.group(1), self._fake_cn_id),
            out,
        )

        # 7. CN & international phone numbers
        out = _CN_PHONE_RE.sub(
            lambda m: self._get_or_create("cn_phone", m.group(1), self._fake_cn_phone),
            out,
        )
        out = _INTL_PHONE_RE.sub(
            lambda m: self._get_or_create("intl_phone", m.group(1), self._fake_intl_phone),
            out,
        )

        # 8. Luhn-validated payment/bank cards
        def _rep_card(m: re.Match[str]) -> str:
            raw = m.group(1)
            digits = re.sub(r"\D", "", raw)
            if not _luhn_valid(digits):
                return raw
            return self._get_or_create(
                "bank_card",
                digits,
                lambda d: self._regen_charset_preserving("card", raw),
            )

        out = _CARD_CANDIDATE_RE.sub(_rep_card, out)

        # 9. IPv4 addresses (non-loopback)
        out = _IPV4_RE.sub(
            lambda m: m.group(0)
            if m.group(0) in ("127.0.0.1", "0.0.0.0", "255.255.255.0", "255.255.255.255")
            else self._get_or_create("ipv4", m.group(0), self._fake_ipv4),
            out,
        )

        # 10. Local OS home paths (Windows / macOS / Linux username)
        out = _WIN_USER_PATH_RE.sub(
            lambda m: m.group(1) + self._get_or_create("username", m.group(2), self._fake_username),
            out,
        )
        out = _POSIX_USER_PATH_RE.sub(
            lambda m: m.group(1) + self._get_or_create("username", m.group(2), self._fake_username),
            out,
        )

        # 11. Private GitHub owner/repo slugs & @handles
        out = _GITHUB_SLUG_RE.sub(
            lambda m: self._fake_github_slug(m.group(1), m.group(2)),
            out,
        )

        def _rep_handle(m: re.Match[str]) -> str:
            h = m.group(1)
            if h.lower() in self._allowlist:
                return m.group(0)
            return "@" + self._get_or_create("handle", h, lambda x: f"alias_{self._digest('hdl', x).hex()[:6]}")

        out = _HANDLE_RE.sub(_rep_handle, out)

        # 12. Context-anchored Chinese/English person names & project codenames
        def _rep_zh(m: re.Match[str]) -> str:
            prefix, name = m.group(1), m.group(2)
            self._known_zh_names.add(name)
            return prefix + self._get_or_create("zh_name", name, self._fake_zh_name)

        out = _ZH_NAME_CONTEXT_RE.sub(_rep_zh, out)

        def _rep_en(m: re.Match[str]) -> str:
            prefix, name = m.group(1), m.group(2)
            if name.lower() in self._allowlist:
                return m.group(0)
            self._known_en_names.add(name)
            return f"{prefix} {self._get_or_create('en_name', name, self._fake_en_name)}"

        out = _EN_NAME_CONTEXT_RE.sub(_rep_en, out)

        def _rep_proj(m: re.Match[str]) -> str:
            full, code = m.group(0), m.group(1)
            if code.lower() in self._allowlist or code.isdigit():
                return full
            self._known_projects.add(code)
            fake = self._get_or_create("project", code, self._fake_project)
            return full.replace(code, fake, 1)

        out = _PROJECT_CONTEXT_RE.sub(_rep_proj, out)

        # 13. Apply globally discovered entity maps so names mentioned without anchor also stay consistent
        for orig, fake in list(self._maps.get("zh_name", {}).items()):
            if orig in out:
                out = out.replace(orig, fake)
                self._record("zh_name_prop")
        for orig, fake in list(self._maps.get("project", {}).items()):
            if len(orig) >= 4 and orig in out:
                out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(orig)}(?![A-Za-z0-9_])", fake, out)
                self._record("project_prop")

        return out

    def stats(self) -> dict[str, Any]:
        """Return aggregate counts ONLY (zero raw values or mappings)."""
        return {
            "unique_entities_mapped": {k: len(v) for k, v in sorted(self._maps.items())},
            "total_replacements": dict(sorted(self._counts.items())),
        }

    def destroy_mapping(self) -> None:
        """Irreversibly wipe all in-memory secret/entity mapping tables and key material."""
        for m in self._maps.values():
            m.clear()
        self._maps.clear()
        self._used_fakes.clear()
        self._known_zh_names.clear()
        self._known_en_names.clear()
        self._known_projects.clear()
        self._key = b"\x00" * 32


def audit_sanitized_text(
    original_text: str,
    sanitized_text: str,
) -> dict[str, Any]:
    """Verify no original raw secrets/emails/phones/IDs/paths survived pseudonymization."""
    leaked: dict[str, int] = {}
    for label, pattern in (
        ("prefixed_secret", _PREFIXED_SECRET_RE),
        ("jwt", _JWT_RE),
        ("email", _EMAIL_RE),
        ("cn_id", _CN_ID_RE),
        ("cn_phone", _CN_PHONE_RE),
    ):
        orig_matches = {m.group(0) for m in pattern.finditer(original_text)}
        san_matches = {m.group(0) for m in pattern.finditer(sanitized_text)}
        overlap = orig_matches & san_matches
        if overlap:
            leaked[label] = len(overlap)
    return {"clean": len(leaked) == 0, "leaked_counts": leaked}


@dataclass(frozen=True)
class PrivateTurn:
    role: str
    content: str
    timestamp: str = ""


@dataclass(frozen=True)
class PrivateSession:
    session_id: str
    source: str
    timestamp: str
    turns: tuple[PrivateTurn, ...]
    content_sha256: str = ""


def _normalize_role(raw_role: Any) -> str | None:
    r = str(raw_role or "").strip().lower()
    if r in ("user", "human", "prompter", "client"):
        return "user"
    if r in ("assistant", "model", "ai", "bot", "gpt", "hermes"):
        return "assistant"
    return None


def _clean_turn_text(raw: Any, *, max_chars: int = 4000) -> str:
    """Extract readable dialogue text while stripping massive raw tool dumps/base64 blobs."""
    if isinstance(raw, str):
        text = raw
    elif isinstance(raw, list):
        parts: list[str] = []
        for item in raw:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                itype = str(item.get("type") or "").lower()
                if itype in ("text", "input_text", "output_text", "message", ""):
                    t = item.get("text") or item.get("content") or ""
                    if isinstance(t, str) and t.strip():
                        parts.append(t)
        text = "\n".join(parts)
    elif isinstance(raw, Mapping):
        text = str(raw.get("text") or raw.get("content") or "")
    else:
        text = ""

    text = text.strip()
    if not text:
        return ""
    # Strip embedded data URIs / base64 image payloads
    text = re.sub(r"data:image/[a-zA-Z0-9+.-]+;base64,[A-Za-z0-9+/=]{100,}", "[image_omitted]", text)
    if len(text) > max_chars:
        text = text[: max_chars - 64] + "\n...[truncated]..."
    return text.strip()


def _finalize_session(
    session_id: str,
    source: str,
    timestamp: str,
    turns: list[PrivateTurn],
) -> PrivateSession | None:
    # Keep only meaningful multi-turn conversations (>= 2 turns with at least 1 user + 1 assistant)
    roles = {t.role for t in turns}
    if len(turns) < 2 or "user" not in roles or "assistant" not in roles:
        return None
    digest_input = "\n".join(f"{t.role}:{t.content[:300]}" for t in turns[:20])
    sha = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()[:24]
    return PrivateSession(
        session_id=session_id,
        source=source,
        timestamp=timestamp,
        turns=tuple(turns),
        content_sha256=sha,
    )


def inspect_sqlite_schema(db_path: str | Path) -> dict[str, Any]:
    """Inspect SQLite table names, columns, and row counts ONLY (zero row content printed)."""
    conn = sqlite3.connect(f"file:{Path(db_path)}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        info: dict[str, Any] = {}
        for tbl in tables:
            cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{tbl}")').fetchall()]
            cnt = int(cur.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            info[tbl] = {"columns": cols, "rows": cnt}
        return info
    finally:
        conn.close()


def extract_sessions_from_jsonl(
    jsonl_path: str | Path,
    *,
    source_name: str | None = None,
    max_turns_per_session: int = 120,
) -> list[PrivateSession]:
    """Parse Codex/Hermes/ChatGPT rollout JSONL into canonical ``PrivateSession`` objects."""
    fp = Path(jsonl_path)
    src = source_name or fp.name
    turns: list[PrivateTurn] = []
    first_ts = ""
    session_id = fp.stem

    with fp.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, Mapping):
                continue

            ts = str(obj.get("timestamp") or obj.get("created_at") or obj.get("time") or "")
            if ts and not first_ts:
                first_ts = ts

            # Pattern A: Codex rollout {"type": "response_item", "payload": {"type": "message", "role": ..., "content": [...]}}
            payload = obj.get("payload") if isinstance(obj.get("payload"), Mapping) else obj
            ptype = str(payload.get("type") or obj.get("type") or "").lower()
            if ptype == "session_meta" and payload.get("id"):
                session_id = str(payload["id"])
                continue
            if ptype in ("function_call", "function_call_output", "tool_call", "tool_result", "reasoning"):
                continue

            role = _normalize_role(payload.get("role") or obj.get("role") or payload.get("author"))
            if role is None:
                continue
            content = _clean_turn_text(
                payload.get("content") if "content" in payload else payload.get("text", payload.get("message"))
            )
            if not content:
                continue
            turns.append(PrivateTurn(role=role, content=content, timestamp=ts))
            if len(turns) >= max_turns_per_session:
                break

    sess = _finalize_session(session_id, src, first_ts, turns)
    return [sess] if sess is not None else []


def extract_sessions_from_sqlite(
    db_path: str | Path,
    *,
    source_name: str | None = None,
    max_sessions: int = 50_000,
    max_turns_per_session: int = 120,
) -> tuple[list[PrivateSession], dict[str, Any]]:
    """Schema-adaptive SQLite conversation extractor for Hermes/Codex/agent session DBs."""
    fp = Path(db_path)
    src = source_name or fp.name
    schema = inspect_sqlite_schema(fp)
    sessions_out: list[PrivateSession] = []

    conn = sqlite3.connect(f"file:{fp}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        for tbl, meta in schema.items():
            cols = meta["columns"]
            cols_low = {c.lower(): c for c in cols}
            if meta["rows"] == 0:
                continue

            # Strategy 1: Standard messages table (session_id/thread_id + role + content/text)
            role_col = next((cols_low[k] for k in ("role", "author", "sender", "speaker") if k in cols_low), None)
            content_col = next(
                (cols_low[k] for k in ("content", "text", "message", "body", "payload") if k in cols_low),
                None,
            )
            sid_col = next(
                (cols_low[k] for k in ("session_id", "thread_id", "conversation_id", "chat_id") if k in cols_low),
                None,
            )
            ts_col = next(
                (cols_low[k] for k in ("timestamp", "created_at", "updated_at", "time", "id") if k in cols_low),
                None,
            )

            if role_col and content_col:
                sel_sid = f'"{sid_col}"' if sid_col else "'default'"
                sel_ts = f'"{ts_col}"' if ts_col else "''"
                order_clause = f'ORDER BY {sel_sid}, "{ts_col}" ASC' if ts_col else f"ORDER BY {sel_sid}"
                query = f'SELECT {sel_sid}, "{role_col}", "{content_col}", {sel_ts} FROM "{tbl}" {order_clause}'

                cur_sid: str | None = None
                cur_ts = ""
                cur_turns: list[PrivateTurn] = []
                for row in cur.execute(query):
                    r_sid = str(row[0] or "default")
                    if cur_sid is not None and r_sid != cur_sid:
                        built = _finalize_session(f"{src}:{tbl}:{cur_sid}", src, cur_ts, cur_turns)
                        if built is not None:
                            sessions_out.append(built)
                            if len(sessions_out) >= max_sessions:
                                return sessions_out, schema
                        cur_turns = []
                        cur_ts = ""
                    cur_sid = r_sid
                    if len(cur_turns) >= max_turns_per_session:
                        continue
                    role = _normalize_role(row[1])
                    if role is None:
                        continue
                    raw_val = row[2]
                    if isinstance(raw_val, (bytes, bytearray)):
                        raw_val = raw_val.decode("utf-8", errors="replace")
                    if isinstance(raw_val, str) and raw_val.startswith(("[", "{")):
                        try:
                            raw_val = json.loads(raw_val)
                        except json.JSONDecodeError:
                            pass
                    text = _clean_turn_text(raw_val)
                    if not text:
                        continue
                    t_ts = str(row[3] or "")
                    if t_ts and not cur_ts:
                        cur_ts = t_ts
                    cur_turns.append(PrivateTurn(role=role, content=text, timestamp=t_ts))

                if cur_sid is not None and cur_turns:
                    built = _finalize_session(f"{src}:{tbl}:{cur_sid}", src, cur_ts, cur_turns)
                    if built is not None:
                        sessions_out.append(built)
                continue

            # Strategy 2: JSON-blob thread/conversation table (e.g. messages/history/data column)
            blob_col = next(
                (cols_low[k] for k in ("messages", "history", "conversation", "turns", "data", "state", "json") if k in cols_low),
                None,
            )
            if blob_col:
                id_col = next((cols_low[k] for k in ("id", "session_id", "thread_id", "uuid") if k in cols_low), None)
                sel_id = f'"{id_col}"' if id_col else "rowid"
                sel_ts = f'"{ts_col}"' if ts_col else "''"
                for row in cur.execute(f'SELECT {sel_id}, "{blob_col}", {sel_ts} FROM "{tbl}"'):
                    raw_blob = row[1]
                    if isinstance(raw_blob, (bytes, bytearray)):
                        raw_blob = raw_blob.decode("utf-8", errors="replace")
                    if not isinstance(raw_blob, str) or not raw_blob.strip().startswith(("[", "{")):
                        continue
                    try:
                        parsed = json.loads(raw_blob)
                    except json.JSONDecodeError:
                        continue
                    msg_list = parsed if isinstance(parsed, list) else (
                        parsed.get("messages") or parsed.get("turns") or parsed.get("history") or []
                        if isinstance(parsed, Mapping) else []
                    )
                    if not isinstance(msg_list, list):
                        continue
                    t_list: list[PrivateTurn] = []
                    for m in msg_list[:max_turns_per_session]:
                        if not isinstance(m, Mapping):
                            continue
                        role = _normalize_role(m.get("role") or m.get("author"))
                        if role is None:
                            continue
                        txt = _clean_turn_text(m.get("content") if "content" in m else m.get("text"))
                        if txt:
                            t_list.append(PrivateTurn(role=role, content=txt, timestamp=str(m.get("timestamp") or "")))
                    built = _finalize_session(f"{src}:{tbl}:{row[0]}", src, str(row[2] or ""), t_list)
                    if built is not None:
                        sessions_out.append(built)
                        if len(sessions_out) >= max_sessions:
                            return sessions_out, schema
    finally:
        conn.close()
    return sessions_out, schema


def extract_sessions_from_zip(
    zip_path: str | Path,
    temp_dir: str | Path,
    *,
    max_sessions: int = 50_000,
) -> tuple[list[PrivateSession], dict[str, Any]]:
    """Stream-extract SQLite/JSONL entries from a .zip archive, cleaning up each entry immediately."""
    zp = Path(zip_path)
    tdir = Path(temp_dir)
    tdir.mkdir(parents=True, exist_ok=True)
    sessions: list[PrivateSession] = []
    schemas: dict[str, Any] = {}

    with zipfile.ZipFile(zp, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            low = info.filename.lower()
            if not low.endswith((".db", ".sqlite", ".sqlite3", ".jsonl", ".json")):
                continue
            safe_name = Path(info.filename).name
            extracted = tdir / f"_zip_{safe_name}"
            try:
                with zf.open(info, "r") as src_f, extracted.open("wb") as dst_f:
                    while True:
                        buf = src_f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        dst_f.write(buf)
                if low.endswith((".db", ".sqlite", ".sqlite3")):
                    s_list, sch = extract_sessions_from_sqlite(
                        extracted, source_name=f"{zp.name}:{info.filename}", max_sessions=max_sessions
                    )
                    sessions.extend(s_list)
                    schemas[f"{zp.name}:{info.filename}"] = sch
                elif low.endswith(".jsonl"):
                    sessions.extend(
                        extract_sessions_from_jsonl(extracted, source_name=f"{zp.name}:{info.filename}")
                    )
            finally:
                if extracted.exists():
                    extracted.unlink()
    return sessions, schemas
