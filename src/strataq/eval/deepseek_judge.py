"""Independent third-party LLM-as-a-Judge evaluator powered by DeepSeek-V4.1-Flash-1214.

Clean-room MIT implementation, pure Python 3.11+ standard library only.
Designed for official-protocol evaluation across LoCoMo, LongMemEval-S, PersonaMem v2,
HaluMem, BEAM, and held-out private session suites with:
- Zero self-evaluation bias (DeepSeek judging Qwen4-MemT)
- Reasoning-token awareness for ``deepseek-flash`` (DeepSeek-V4.1-Flash-1214)
- Deterministic SHA-256 response cache (avoids duplicate API calls across reruns)
- Thread-pool concurrency with exponential backoff on 429/5xx/SSL-EOF errors
- Strict secret hygiene (never logs or echoes the API key)
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import os
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "DEFAULT_DEEPSEEK_BASE_URL",
    "DEFAULT_DEEPSEEK_MODEL",
    "DeepSeekJudge",
    "DeepSeekJudgeError",
    "JudgeItem",
    "JudgeVerdict",
    "build_judge_prompt",
    "parse_judge_verdict_text",
]

DEFAULT_DEEPSEEK_BASE_URL: Final[str] = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL: Final[str] = "deepseek-flash"
RETRYABLE_HTTP_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})

_JSON_BLOCK_RE: Final[re.Pattern[str]] = re.compile(r"\{[^{}]*\}", flags=re.DOTALL)
_VERDICT_FALLBACK_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(correct|yes|true|incorrect|no|false)\b", flags=re.IGNORECASE
)


class DeepSeekJudgeError(RuntimeError):
    """Raised when DeepSeekJudge fails unrecoverably."""


@dataclass(frozen=True)
class JudgeItem:
    """Single QA / memory prediction to be scored by DeepSeekJudge."""

    case_id: str
    benchmark: str
    category: str
    question: str
    expected_answer: str
    prediction: str
    should_abstain: bool = False
    outdated_fact: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JudgeVerdict:
    """Structured binary + diagnostic verdict returned by DeepSeekJudge."""

    case_id: str
    benchmark: str
    category: str
    correct: bool
    score: float
    reason: str
    hallucinated: bool = False
    model: str = DEFAULT_DEEPSEEK_MODEL
    cached: bool = False
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "benchmark": self.benchmark,
            "category": self.category,
            "correct": self.correct,
            "score": self.score,
            "reason": self.reason,
            "hallucinated": self.hallucinated,
            "model": self.model,
            "cached": self.cached,
        }


def build_judge_prompt(item: JudgeItem) -> tuple[str, str]:
    """Build benchmark-aligned (system_prompt, user_prompt) for LLM-as-a-Judge evaluation.

    Matches official LongMemEval, LoCoMo / OmniMemEval, PersonaMem v2, HaluMem, and BEAM
    grading criteria while outputting strict JSON.
    """
    bench = item.benchmark.strip().lower()
    cat = item.category.strip().lower()

    system_prompt = (
        "You are an impartial, strict academic benchmark evaluator grading long-term memory "
        "responses from an AI assistant. Evaluate ONLY factual/semantic equivalence against "
        "the reference answer and grading rubric. Be bilingual-aware (English & Chinese). "
        "Output ONLY a compact JSON object with keys: "
        '{"verdict": "YES" or "NO", "hallucinated": true or false, "reason": "brief <=20 words"}.'
    )

    if item.should_abstain or "abstain" in cat or "abstention" in cat or "adversarial" in cat:
        rubric = (
            "GRADING RUBRIC (ABSTENTION / UNANSWERABLE / ADVERSARIAL):\n"
            "- Mark YES if the model response clearly states the information was not provided, "
            "is unknown, not mentioned, or cannot be answered from conversation history (in English or Chinese), "
            "OR explicitly rejects a false/swapped-entity premise (e.g., clarifying that Person A did NOT do X, "
            "even if it notes Person B actually did X).\n"
            "- Mark NO and hallucinated=true if the model accepts a false premise, fabricates an answer for "
            "an unknown detail, or attributes another entity's fact to the asked person."
        )
    elif "update" in cat or item.outdated_fact:
        outdated_note = f" Outdated/superseded fact: {item.outdated_fact!r}." if item.outdated_fact else ""
        rubric = (
            "GRADING RUBRIC (KNOWLEDGE / STATE UPDATE):\n"
            "- Mark YES if the response clearly states the CURRENT updated reference answer as the active value."
            f"{outdated_note}\n"
            "- Mentioning the old fact explicitly as previous/historical context is acceptable ONLY if the "
            "current answer is unambiguously identified as the updated value.\n"
            "- Mark NO if the model returns only the outdated fact or confuses old vs new."
        )
    elif "temporal" in cat or "time" in cat:
        rubric = (
            "GRADING RUBRIC (TEMPORAL REASONING):\n"
            "- Mark YES if the response gives the correct date, duration, or chronological order "
            "matching the reference answer (equivalent date formats, e.g. '21 days' vs '3 weeks', "
            "or off-by-one day tolerances on approximate durations are acceptable per LongMemEval/LoCoMo).\n"
            "- Mark NO if the date, order, or duration contradicts the reference."
        )
    elif "persona" in bench or "preference" in cat:
        rubric = (
            "GRADING RUBRIC (PERSONA & IMPLICIT PREFERENCE):\n"
            "- Mark YES if the response aligns with the user's established preference/persona "
            "and captures the core constraint or recommendation in the reference answer.\n"
            "- Mark NO if it contradicts the user's stated preferences or misses the key personalized choice."
        )
    elif "halumem" in bench or "hallucination" in cat:
        rubric = (
            "GRADING RUBRIC (HALUMEM ANTI-HALLUCINATION):\n"
            "- Note that the Reference Answer is terse (often 1-5 words) while the conversation had rich background.\n"
            "- Mark YES (hallucinated=false) if the response accurately states the Reference Answer fact without "
            "contradicting it or substituting a wrong entity/number/value; additional consistent supporting context "
            "from earlier turns is acceptable.\n"
            "- Mark NO (hallucinated=true) if the response gives a wrong entity/number, contradicts the reference, "
            "fails to provide the stored fact, or fabricates an answer when the reference says Unknown."
        )
    elif "rule" in cat:
        rubric = (
            "GRADING RUBRIC (PERSISTENT RULE APPLICATION):\n"
            "- Mark YES ONLY if the response satisfies BOTH the factual answer AND the required persistent "
            "formatting/policy constraint shown in the reference answer without violating forbidden rules."
        )
    else:
        rubric = (
            "GRADING RUBRIC (FACTUAL / MULTI-HOP / LONG-DOCUMENT QA & RUBRIC EVALUATION):\n"
            "- Mark YES if the model response contains the correct answer and is semantically equivalent "
            "to the reference answer or satisfies the key criteria/rubric points listed in the reference "
            "(verbose phrasing, markdown bolding, or equivalent bilingual phrasing is fine).\n"
            "- Mark NO if the response misses the key entity/number/fact/criteria, gives a wrong value, or abstains "
            "when the question IS answerable."
        )

    user_prompt = (
        f"Benchmark: {item.benchmark}\n"
        f"Category: {item.category}\n"
        f"Question: {item.question}\n"
        f"Reference Answer: {item.expected_answer}\n"
        f"Model Response: {item.prediction}\n\n"
        f"{rubric}\n\n"
        'Respond ONLY with JSON: {"verdict": "YES"|"NO", "hallucinated": false|true, "reason": "..."}'
    )
    return system_prompt, user_prompt


def parse_judge_verdict_text(text: str) -> tuple[bool, bool, str]:
    """Parse (correct, hallucinated, reason) robustly from DeepSeek judge output."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise DeepSeekJudgeError("Empty judge response content")

    # Strip optional markdown code fences.
    cleaned_no_fence = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()

    for candidate in (cleaned_no_fence, *reversed(_JSON_BLOCK_RE.findall(cleaned_no_fence))):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, Mapping):
            raw_v = obj.get("verdict", obj.get("correct", obj.get("label")))
            if isinstance(raw_v, bool):
                correct = raw_v
            elif isinstance(raw_v, (int, float)):
                correct = bool(raw_v > 0.5)
            else:
                v_str = str(raw_v or "").strip().upper()
                if v_str in ("YES", "TRUE", "CORRECT", "PASS", "1"):
                    correct = True
                elif v_str in ("NO", "FALSE", "INCORRECT", "FAIL", "0"):
                    correct = False
                else:
                    continue
            hallucinated = bool(obj.get("hallucinated", False))
            reason = str(obj.get("reason", "")).strip()[:200]
            return correct, hallucinated, reason

    # Graceful fallback if model emitted plain YES/NO without JSON braces.
    m = _VERDICT_FALLBACK_RE.search(cleaned_no_fence)
    if m is not None:
        tok = m.group(1).lower()
        correct = tok in ("yes", "true", "correct")
        return correct, (not correct and "hallucinat" in cleaned_no_fence.lower()), cleaned_no_fence[:160]

    raise DeepSeekJudgeError(f"Could not parse verdict from judge output: {cleaned[:200]!r}")


class DeepSeekJudge:
    """Concurrent, cache-backed DeepSeek-V4.1-Flash-1214 LLM-as-a-Judge client."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        api_key_file: str | Path | None = None,
        base_url: str = DEFAULT_DEEPSEEK_BASE_URL,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        cache_path: str | Path | None = None,
        max_tokens: int = 512,
        timeout_s: float = 45.0,
        max_retries: int = 5,
        disable_thinking: bool = True,
        transport: Callable[[urllib.request.Request, float], tuple[int, bytes]] | None = None,
    ) -> None:
        resolved_key = (api_key or os.environ.get("DEEPSEEK_API_KEY", "")).strip()
        if not resolved_key and api_key_file is not None:
            kp = Path(api_key_file)
            if kp.is_file():
                resolved_key = kp.read_text(encoding="utf-8").strip()
        self._api_key: str = resolved_key
        self.base_url: str = base_url.rstrip("/")
        self.model: str = model.strip() or DEFAULT_DEEPSEEK_MODEL
        self.max_tokens: int = max(64, int(max_tokens))
        self.timeout_s: float = float(timeout_s)
        self.max_retries: int = max(1, int(max_retries))
        self.disable_thinking: bool = bool(disable_thinking)
        self._transport = transport
        self._cache_path: Path | None = Path(cache_path) if cache_path is not None else None
        self._cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_api_calls: int = 0
        self.total_cache_hits: int = 0

        if self._cache_path is not None and self._cache_path.is_file():
            self._load_cache()

    def __repr__(self) -> str:
        return (
            f"DeepSeekJudge(model={self.model!r}, has_key={bool(self._api_key)}, "
            f"api_calls={self.total_api_calls}, cache_hits={self.total_cache_hits})"
        )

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
        row = {"cache_key": cache_key, **dict(record)}
        with self._cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _cache_key(self, item: JudgeItem) -> str:
        payload = json.dumps(
            {
                "v": 2,
                "model": self.model,
                "benchmark": item.benchmark,
                "category": item.category,
                "question": item.question,
                "expected_answer": item.expected_answer,
                "prediction": item.prediction,
                "should_abstain": item.should_abstain,
                "outdated_fact": item.outdated_fact,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _default_transport(self, req: urllib.request.Request, timeout: float) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)), resp.read()
        except urllib.error.HTTPError as err:
            body = b""
            with contextlib.suppress(Exception):
                body = err.read()
            return int(err.code), body

    def _call_chat_api(self, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        if not self._api_key:
            raise DeepSeekJudgeError("DeepSeek API key is missing (set DEEPSEEK_API_KEY or api_key)")

        url = f"{self.base_url}/chat/completions"
        use_thinking_flag = self.disable_thinking
        last_err = ""

        for attempt in range(self.max_retries):
            body_obj: dict[str, Any] = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
            }
            if use_thinking_flag:
                body_obj["thinking"] = {"type": "disabled"}

            req = urllib.request.Request(
                url,
                data=json.dumps(body_obj).encode("utf-8"),
                method="POST",
            )
            req.add_header("Authorization", f"Bearer {self._api_key}")
            req.add_header("Content-Type", "application/json")

            try:
                transport = self._transport or self._default_transport
                status, raw = transport(req, self.timeout_s)
            except (ssl.SSLError, urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries:
                    time.sleep(min(15.0, 1.2 * (2**attempt) + random.uniform(0.0, 0.3)))
                    continue
                raise DeepSeekJudgeError(f"DeepSeek API network failure: {last_err}") from exc

            if status == 400 and use_thinking_flag:
                # Some providers / checkpoints reject explicit `thinking` field; retry without it
                # with a generous max_tokens budget so reasoning tokens never starve `content`.
                use_thinking_flag = False
                self.max_tokens = max(self.max_tokens, 768)
                continue

            if status == 200:
                data = json.loads(raw.decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = str(msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    # If reasoning exhausted max_tokens, bump max_tokens and retry once.
                    if attempt + 1 < self.max_retries:
                        self.max_tokens = min(2048, self.max_tokens * 2)
                        use_thinking_flag = False
                        continue
                    content = str(msg.get("reasoning_content") or "").strip()
                usage = dict(data.get("usage") or {})
                with self._lock:
                    self.total_api_calls += 1
                    self.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                    self.total_completion_tokens += int(usage.get("completion_tokens") or 0)
                return content, usage

            snippet = raw[:300].decode("utf-8", errors="replace")
            last_err = f"HTTP {status}: {snippet}"
            if status in RETRYABLE_HTTP_CODES and attempt + 1 < self.max_retries:
                time.sleep(min(25.0, 1.5 * (2**attempt) + random.uniform(0.0, 0.5)))
                continue
            raise DeepSeekJudgeError(f"DeepSeek API error ({last_err})")

        raise DeepSeekJudgeError(f"DeepSeek API exhausted retries ({last_err})")

    def judge_one(self, item: JudgeItem) -> JudgeVerdict:
        """Judge a single memory QA prediction with cache lookup."""
        ck = self._cache_key(item)
        with self._lock:
            cached = self._cache.get(ck)
            if cached is not None:
                self.total_cache_hits += 1
                return JudgeVerdict(
                    case_id=item.case_id,
                    benchmark=item.benchmark,
                    category=item.category,
                    correct=bool(cached["correct"]),
                    score=1.0 if bool(cached["correct"]) else 0.0,
                    reason=str(cached.get("reason", "")),
                    hallucinated=bool(cached.get("hallucinated", False)),
                    model=str(cached.get("model", self.model)),
                    cached=True,
                )

        sys_p, usr_p = build_judge_prompt(item)
        raw_text, _ = self._call_chat_api(sys_p, usr_p)
        correct, hallucinated, reason = parse_judge_verdict_text(raw_text)
        verdict = JudgeVerdict(
            case_id=item.case_id,
            benchmark=item.benchmark,
            category=item.category,
            correct=correct,
            score=1.0 if correct else 0.0,
            reason=reason,
            hallucinated=hallucinated,
            model=self.model,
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
        items: Sequence[JudgeItem],
        *,
        max_workers: int = 8,
    ) -> list[JudgeVerdict]:
        """Judge a sequence of items concurrently while preserving input order."""
        if not items:
            return []
        workers = max(1, min(int(max_workers), len(items)))
        if workers == 1:
            return [self.judge_one(it) for it in items]

        results: list[JudgeVerdict | None] = [None] * len(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(self.judge_one, it): idx for idx, it in enumerate(items)}
            for fut in concurrent.futures.as_completed(fut_map):
                idx = fut_map[fut]
                results[idx] = fut.result()
        return [r for r in results if r is not None]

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
