"""Dual Qwen4 tokenizer resolver, ChatML formatter, and ReDoS-safe O(N) response parser.

Clean-room MIT implementation supporting both Hugging Face `tokenizer-compat/` (zero
`trust_remote_code`, zero `tiktoken`) and root `Qwen4Tokenizer` (`encoding_qwen4.py` + `tiktoken`),
plus deterministic `reasoning_effort`, `<think>...</think>`, and `<tool_call>` parsing.
Pure Python 3.11+ stdlib at import time (lazy `transformers`/`tiktoken` only in `load_hf_tokenizer`).
"""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from strataq.snapshot import hash_tokenizer_template

if TYPE_CHECKING:
    from strataq.config import MemTQwen4Config

__all__ = [
    "ENDOFTEXT_TOKEN",
    "IM_END_TOKEN",
    "IM_START_TOKEN",
    "QWEN4_BOS_TOKEN_ID",
    "QWEN4_EOS_TOKEN_IDS",
    "QWEN4_PAD_TOKEN_ID",
    "THINK_CLOSE_TAG",
    "THINK_OPEN_TAG",
    "TOOL_CALL_CLOSE_TAG",
    "TOOL_CALL_OPEN_TAG",
    "TOOL_RESPONSE_CLOSE_TAG",
    "TOOL_RESPONSE_OPEN_TAG",
    "VALID_MESSAGE_ROLES",
    "VALID_REASONING_EFFORTS",
    "ParsedResponse",
    "Qwen4ChatAdapter",
    "TokenizerError",
    "TokenizerSource",
    "ToolCall",
    "load_hf_tokenizer",
    "resolve_tokenizer_source",
    "validate_qwen4_eos_token_ids",
]

QWEN4_EOS_TOKEN_IDS: Final[tuple[int, int]] = (248_046, 248_044)
QWEN4_BOS_TOKEN_ID: Final[int] = 248_044
QWEN4_PAD_TOKEN_ID: Final[int] = 248_044
VALID_REASONING_EFFORTS: Final[tuple[str, ...]] = ("xhigh", "high", "low", "off")
VALID_MESSAGE_ROLES: Final[frozenset[str]] = frozenset({"system", "user", "assistant", "tool"})

IM_START_TOKEN: Final[str] = "<|im_start|>"
IM_END_TOKEN: Final[str] = "<|im_end|>"
ENDOFTEXT_TOKEN: Final[str] = "<|endoftext|>"
THINK_OPEN_TAG: Final[str] = "<think>"
THINK_CLOSE_TAG: Final[str] = "</think>"
TOOL_CALL_OPEN_TAG: Final[str] = "<tool_call>"
TOOL_CALL_CLOSE_TAG: Final[str] = "</tool_call>"
TOOL_RESPONSE_OPEN_TAG: Final[str] = "<tool_response>"
TOOL_RESPONSE_CLOSE_TAG: Final[str] = "</tool_response>"

_UNSET: Final[object] = object()
_HUB_REPO_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$"
)


class TokenizerError(ValueError):
    """Raised on invalid Qwen4 tokenizer source, formatting arguments, or EOS configuration."""


@dataclass(frozen=True, slots=True)
class ToolCall:
    """Structured tool invocation parsed from a Qwen4 `<tool_call>` block."""

    name: str
    arguments: dict[str, Any]
    raw: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": dict(self.arguments), "raw": self.raw}


@dataclass(frozen=True, slots=True)
class ParsedResponse:
    """Structured Qwen4 assistant output separating thinking, final content, and tool calls."""

    thinking: str | None
    content: str
    tool_calls: tuple[ToolCall, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "thinking": self.thinking,
            "content": self.content,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
        }


@dataclass(frozen=True, slots=True)
class TokenizerSource:
    """Resolved Qwen4 tokenizer location, remote-code requirement, and chat template SHA-256."""

    path: Path
    mode: str  # "tokenizer_compat" | "root_tiktoken" | "root_standard"
    trust_remote_code: bool
    requires_tiktoken: bool
    chat_template_path: Path | None
    chat_template_sha256: str
    repo_id: str | None = None
    subfolder: str | None = None


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise TokenizerError(f"Duplicate JSON key in tokenizer config: {key!r}")
        out[key] = val
    return out


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise TokenizerError(f"Invalid non-standard JSON constant: {token!r}")


def _load_json_dict(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise TokenizerError(f"Failed reading JSON file {path}: {exc}") from exc
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except TokenizerError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise TokenizerError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise TokenizerError(f"Expected JSON object in {path}, got {type(parsed).__name__}")
    return parsed


def _has_standard_tokenizer_files(directory: Path) -> bool:
    return any(
        (directory / fname).is_file()
        for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    )


def _dir_requires_remote_code(directory: Path) -> bool:
    if (directory / "encoding_qwen4.py").is_file():
        return True
    tc_path = directory / "tokenizer_config.json"
    if tc_path.is_file():
        tc = _load_json_dict(tc_path)
        auto_map = tc.get("auto_map")
        if isinstance(auto_map, Mapping) and len(auto_map) > 0:
            return True
        if tc.get("tokenizer_class") == "Qwen4Tokenizer":
            return True
    return False


def _resolve_template_hash(
    directory: Path,
    *,
    fallback_code_file: Path | None = None,
) -> tuple[Path | None, str]:
    jinja_path = directory / "chat_template.jinja"
    if jinja_path.is_file():
        try:
            text = jinja_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise TokenizerError(f"Failed reading chat template {jinja_path}: {exc}") from exc
        return jinja_path, hash_tokenizer_template(text)

    tc_path = directory / "tokenizer_config.json"
    if tc_path.is_file():
        tc = _load_json_dict(tc_path)
        ct = tc.get("chat_template")
        if isinstance(ct, str) and ct != "":
            return tc_path, hash_tokenizer_template(ct)
        if isinstance(ct, list) and len(ct) > 0:
            canonical = json.dumps(ct, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            return tc_path, hash_tokenizer_template(canonical)

    if fallback_code_file is not None and fallback_code_file.is_file():
        try:
            code_text = fallback_code_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise TokenizerError(
                f"Failed reading tokenizer file {fallback_code_file}: {exc}"
            ) from exc
        return fallback_code_file, hash_tokenizer_template(code_text)

    return None, ""


def resolve_tokenizer_source(
    model_dir: str | Path,
    allow_remote_code: bool = False,
) -> TokenizerSource:
    """Resolve Qwen4 dual tokenizer source (auto-preferring tokenizer-compat/ when remote code disallowed)."""
    if not isinstance(allow_remote_code, bool):
        raise TokenizerError(
            f"allow_remote_code must be a strict bool, got {allow_remote_code!r}"
        )
    if not isinstance(model_dir, (str, Path)):
        raise TokenizerError(f"model_dir must be str or Path, got {type(model_dir).__name__}")
    raw_str = str(model_dir).strip()
    if not raw_str:
        raise TokenizerError("model_dir must be a non-empty path or Hugging Face repo ID")

    path = Path(raw_str)
    if path.exists():
        if not path.is_dir():
            raise TokenizerError(f"model_dir must be a directory, not a file: {path}")

        compat_dir = path / "tokenizer-compat"
        has_compat = compat_dir.is_dir() and _has_standard_tokenizer_files(compat_dir)

        if not allow_remote_code:
            if has_compat:
                if _dir_requires_remote_code(compat_dir):
                    raise TokenizerError(
                        f"tokenizer-compat directory {compat_dir} unexpectedly requires remote code"
                    )
                ct_path, ct_sha = _resolve_template_hash(compat_dir)
                return TokenizerSource(
                    path=compat_dir,
                    mode="tokenizer_compat",
                    trust_remote_code=False,
                    requires_tiktoken=False,
                    chat_template_path=ct_path,
                    chat_template_sha256=ct_sha,
                )
            root_has_std = _has_standard_tokenizer_files(path)
            root_needs_remote = _dir_requires_remote_code(path)
            if root_has_std and not root_needs_remote:
                ct_path, ct_sha = _resolve_template_hash(path)
                mode = "tokenizer_compat" if path.name == "tokenizer-compat" else "root_standard"
                return TokenizerSource(
                    path=path,
                    mode=mode,
                    trust_remote_code=False,
                    requires_tiktoken=False,
                    chat_template_path=ct_path,
                    chat_template_sha256=ct_sha,
                )
            if root_needs_remote:
                raise TokenizerError(
                    f"Root Qwen4 tokenizer in {path} (encoding_qwen4.py / Qwen4Tokenizer) "
                    "requires trust_remote_code=True and tiktoken, and no 'tokenizer-compat/' "
                    "fallback directory was found. Provide 'tokenizer-compat/' or set "
                    "allow_remote_code=True."
                )
            raise TokenizerError(f"No Qwen4 tokenizer files found in {path}")

        # allow_remote_code is True
        root_has_std = _has_standard_tokenizer_files(path)
        root_needs_remote = _dir_requires_remote_code(path)
        if root_needs_remote:
            ct_path, ct_sha = _resolve_template_hash(
                path, fallback_code_file=path / "encoding_qwen4.py"
            )
            return TokenizerSource(
                path=path,
                mode="root_tiktoken",
                trust_remote_code=True,
                requires_tiktoken=True,
                chat_template_path=ct_path,
                chat_template_sha256=ct_sha,
            )
        if has_compat and not _dir_requires_remote_code(compat_dir):
            ct_path, ct_sha = _resolve_template_hash(compat_dir)
            return TokenizerSource(
                path=compat_dir,
                mode="tokenizer_compat",
                trust_remote_code=False,
                requires_tiktoken=False,
                chat_template_path=ct_path,
                chat_template_sha256=ct_sha,
            )
        if root_has_std:
            ct_path, ct_sha = _resolve_template_hash(path)
            mode = "tokenizer_compat" if path.name == "tokenizer-compat" else "root_standard"
            return TokenizerSource(
                path=path,
                mode=mode,
                trust_remote_code=False,
                requires_tiktoken=False,
                chat_template_path=ct_path,
                chat_template_sha256=ct_sha,
            )
        raise TokenizerError(f"No Qwen4 tokenizer files found in {path}")

    # Non-existent local path vs Hugging Face Hub repo ID descriptor.
    if (
        isinstance(model_dir, str)
        and ".." not in raw_str
        and _HUB_REPO_RE.fullmatch(raw_str) is not None
    ):
        if not allow_remote_code:
            return TokenizerSource(
                path=Path(raw_str) / "tokenizer-compat",
                mode="tokenizer_compat",
                trust_remote_code=False,
                requires_tiktoken=False,
                chat_template_path=None,
                chat_template_sha256="",
                repo_id=raw_str,
                subfolder="tokenizer-compat",
            )
        return TokenizerSource(
            path=Path(raw_str),
            mode="root_tiktoken",
            trust_remote_code=True,
            requires_tiktoken=True,
            chat_template_path=None,
            chat_template_sha256="",
            repo_id=raw_str,
            subfolder=None,
        )

    raise TokenizerError(f"Tokenizer directory does not exist: {model_dir!r}")


def load_hf_tokenizer(
    model_dir: str | Path,
    *,
    allow_remote_code: bool = False,
    **kwargs: Any,
) -> Any:
    """Lazily load a Hugging Face tokenizer from the resolved Qwen4 source."""
    source = resolve_tokenizer_source(model_dir, allow_remote_code=allow_remote_code)
    try:
        transformers = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "Hugging Face transformers is required for load_hf_tokenizer. "
            "Install optional dependencies with: pip install 'strataq[torch]'"
        ) from exc

    if source.requires_tiktoken:
        try:
            importlib.import_module("tiktoken")
        except ImportError as exc:
            raise ImportError(
                "Root Qwen4Tokenizer requires the 'tiktoken' package. Install with "
                "`pip install tiktoken` or set allow_remote_code=False to use 'tokenizer-compat/'."
            ) from exc

    load_kwargs = dict(kwargs)
    load_kwargs["trust_remote_code"] = source.trust_remote_code
    if source.repo_id is not None:
        if source.subfolder is not None:
            load_kwargs.setdefault("subfolder", source.subfolder)
        return transformers.AutoTokenizer.from_pretrained(source.repo_id, **load_kwargs)
    return transformers.AutoTokenizer.from_pretrained(str(source.path), **load_kwargs)


def validate_qwen4_eos_token_ids(eos_token_ids: Sequence[int]) -> tuple[int, int]:
    """Validate canonical Qwen4-35B-A3B EOS token IDs `(248046, 248044)`."""
    if isinstance(eos_token_ids, (str, bytes)) or not isinstance(eos_token_ids, Sequence):
        raise TokenizerError(
            f"eos_token_ids must be a sequence of ints, got {eos_token_ids!r}"
        )
    coerced: list[int] = []
    for elem in eos_token_ids:
        if not _is_strict_int(elem) or elem < 0:
            raise TokenizerError(
                f"eos_token_ids entries must be non-negative ints (not bool), got {elem!r}"
            )
        coerced.append(int(elem))
    if tuple(coerced) != QWEN4_EOS_TOKEN_IDS:
        raise TokenizerError(
            f"Canonical Qwen4 EOS token IDs must be {QWEN4_EOS_TOKEN_IDS}, got {tuple(coerced)}"
        )
    return QWEN4_EOS_TOKEN_IDS


def _validate_eos_sequence(eos_token_ids: Sequence[int], *, strict_qwen4: bool) -> tuple[int, ...]:
    if strict_qwen4:
        return validate_qwen4_eos_token_ids(eos_token_ids)
    if isinstance(eos_token_ids, (str, bytes)) or not isinstance(eos_token_ids, Sequence):
        raise TokenizerError(
            f"eos_token_ids must be a non-empty sequence of ints, got {eos_token_ids!r}"
        )
    if len(eos_token_ids) == 0:
        raise TokenizerError("eos_token_ids must be non-empty")
    out: list[int] = []
    seen: set[int] = set()
    for elem in eos_token_ids:
        if not _is_strict_int(elem) or elem < 0:
            raise TokenizerError(
                f"eos_token_ids entries must be non-negative ints (not bool), got {elem!r}"
            )
        iv = int(elem)
        if iv in seen:
            raise TokenizerError(f"Duplicate EOS token ID {iv} in eos_token_ids")
        seen.add(iv)
        out.append(iv)
    return tuple(out)


def _strip_trailing_eos_tokens(text: str) -> str:
    s = text
    while True:
        stripped = s.rstrip()
        if stripped.endswith(IM_END_TOKEN):
            s = stripped[: -len(IM_END_TOKEN)]
            continue
        if stripped.endswith(ENDOFTEXT_TOKEN):
            s = stripped[: -len(ENDOFTEXT_TOKEN)]
            continue
        return s


def _extract_think_blocks_linear(text: str) -> tuple[str | None, str]:
    """Strict O(N) linear str.find scanner extracting `<think>...</think>` spans with depth tracking."""
    open_len = len(THINK_OPEN_TAG)
    close_len = len(THINK_CLOSE_TAG)
    n = len(text)
    pos = 0
    cursor = 0
    depth = 0
    block_start = 0
    saw_think = False
    think_blocks: list[str] = []
    outside_parts: list[str] = []

    next_open = text.find(THINK_OPEN_TAG, 0)
    next_close = text.find(THINK_CLOSE_TAG, 0)

    while pos < n:
        if next_open != -1 and next_open < pos:
            next_open = text.find(THINK_OPEN_TAG, pos)
        if next_close != -1 and next_close < pos:
            next_close = text.find(THINK_CLOSE_TAG, pos)

        if next_open == -1 and next_close == -1:
            break

        # Pick earliest tag strictly.
        if next_open != -1 and (next_close == -1 or next_open < next_close):
            if depth == 0:
                if next_open > cursor:
                    outside_parts.append(text[cursor:next_open])
                saw_think = True
                depth = 1
                block_start = next_open + open_len
            else:
                depth += 1
            pos = next_open + open_len
        else:
            # Close tag comes first.
            if depth == 0:
                # Orphan </think>: treat preceding span since cursor as thinking.
                saw_think = True
                think_blocks.append(text[cursor:next_close])
                cursor = next_close + close_len
            else:
                depth -= 1
                if depth == 0:
                    think_blocks.append(text[block_start:next_close])
                    cursor = next_close + close_len
            pos = next_close + close_len

    if depth > 0:
        # Unclosed <think> at EOF: capture remainder as thinking without dropping it.
        think_blocks.append(text[block_start:])
    elif cursor < n:
        outside_parts.append(text[cursor:])

    if not saw_think:
        return None, "".join(outside_parts)

    non_empty = [blk.strip() for blk in think_blocks if blk.strip()]
    thinking = "\n\n".join(non_empty) if non_empty else ""
    return thinking, "".join(outside_parts)


def _unwrap_single_newline_pair(raw: str) -> str:
    """Strip at most one leading newline and one trailing newline, preserving indentation."""
    s = raw
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


def _parse_param_value(raw_val: str) -> Any:
    unwrapped = _unwrap_single_newline_pair(raw_val)
    candidate = unwrapped.strip()
    if candidate == "":
        return unwrapped
    try:
        return json.loads(candidate, parse_constant=_reject_nonfinite_json_constant)
    except (json.JSONDecodeError, TokenizerError, ValueError):
        return unwrapped


def _parse_xml_tool_call(inner: str, raw_block: str) -> ToolCall | None:
    fn_open = inner.find("<function=")
    if fn_open == -1:
        return None
    name_start = fn_open + len("<function=")
    name_end = inner.find(">", name_start)
    if name_end == -1:
        return None
    fn_name = inner[name_start:name_end].strip()
    if not fn_name or "<" in fn_name or ">" in fn_name or "\n" in fn_name or "\r" in fn_name:
        return None

    fn_close = inner.find("</function>", name_end + 1)
    if fn_close == -1:
        return None

    # Reject unexpected trailing non-whitespace outside <function>...</function>
    if inner[:fn_open].strip() or inner[fn_close + len("</function>") :].strip():
        return None

    body = inner[name_end + 1 : fn_close]
    args: dict[str, Any] = {}
    pos = 0
    body_len = len(body)

    while pos < body_len:
        p_open = body.find("<parameter=", pos)
        if p_open == -1:
            if body[pos:].strip():
                return None
            break
        if body[pos:p_open].strip():
            return None
        key_start = p_open + len("<parameter=")
        key_end = body.find(">", key_start)
        if key_end == -1:
            return None
        key = body[key_start:key_end].strip()
        if not key or "<" in key or ">" in key or "\n" in key or "\r" in key:
            return None
        p_close = body.find("</parameter>", key_end + 1)
        if p_close == -1:
            return None
        if body.find("<parameter=", key_end + 1, p_close) != -1:
            return None
        val_raw = body[key_end + 1 : p_close]
        args[key] = _parse_param_value(val_raw)
        pos = p_close + len("</parameter>")

    return ToolCall(name=fn_name, arguments=args, raw=raw_block)


def _parse_json_tool_call(inner: str, raw_block: str) -> ToolCall | None:
    stripped = inner.strip()
    if not stripped.startswith("{"):
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_nonfinite_json_constant,
        )
    except (json.JSONDecodeError, TokenizerError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    name = parsed.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = parsed.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(
                raw_args,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_nonfinite_json_constant,
            )
        except (json.JSONDecodeError, TokenizerError, ValueError):
            return None
    if not isinstance(raw_args, dict):
        return None
    return ToolCall(name=name.strip(), arguments=dict(raw_args), raw=raw_block)


def _extract_tool_calls_linear(outside_text: str) -> tuple[str, tuple[ToolCall, ...]]:
    """Strict O(N) linear str.find scanner extracting `<tool_call>...</tool_call>` blocks."""
    open_len = len(TOOL_CALL_OPEN_TAG)
    close_len = len(TOOL_CALL_CLOSE_TAG)
    n = len(outside_text)
    pos = 0
    content_parts: list[str] = []
    calls: list[ToolCall] = []

    next_open_cached = outside_text.find(TOOL_CALL_OPEN_TAG, 0)
    next_close_cached = outside_text.find(TOOL_CALL_CLOSE_TAG, 0)

    while pos < n:
        if next_open_cached != -1 and next_open_cached < pos:
            next_open_cached = outside_text.find(TOOL_CALL_OPEN_TAG, pos)
        open_idx = next_open_cached
        if open_idx == -1:
            content_parts.append(outside_text[pos:])
            break

        open_end = open_idx + open_len
        if next_close_cached != -1 and next_close_cached < open_end:
            next_close_cached = outside_text.find(TOOL_CALL_CLOSE_TAG, open_end)
        close_idx = next_close_cached
        if close_idx == -1:
            # Unclosed <tool_call>: preserve remainder in content and stop in O(1).
            content_parts.append(outside_text[pos:])
            break

        # Bound search strictly to [open_end, close_idx) so each character is scanned at most twice.
        next_open = outside_text.find(TOOL_CALL_OPEN_TAG, open_end, close_idx)
        if next_open != -1:
            # Nested/unclosed opening tag before close: treat outer opening as literal text.
            content_parts.append(outside_text[pos:next_open])
            pos = next_open
            next_open_cached = next_open
            continue

        raw_block = outside_text[open_idx : close_idx + close_len]
        inner = outside_text[open_end:close_idx]
        parsed_call = _parse_xml_tool_call(inner, raw_block)
        if parsed_call is None:
            parsed_call = _parse_json_tool_call(inner, raw_block)

        if parsed_call is not None:
            content_parts.append(outside_text[pos:open_idx])
            calls.append(parsed_call)
        else:
            # Malformed tool call: never emit broken ToolCall, retain literal text.
            content_parts.append(outside_text[pos : close_idx + close_len])

        pos = close_idx + close_len

    return "".join(content_parts).strip(), tuple(calls)


def _serialize_tool_call_xml(call: Mapping[str, Any]) -> str:
    if "function" in call and isinstance(call["function"], Mapping):
        fn_obj = call["function"]
        fn_name = fn_obj.get("name")
        raw_args = fn_obj.get("arguments", {})
    else:
        fn_name = call.get("name")
        raw_args = call.get("arguments", {})

    if not isinstance(fn_name, str) or not fn_name.strip():
        raise TokenizerError(f"Tool call requires non-empty string 'name', got {fn_name!r}")

    if isinstance(raw_args, str):
        try:
            args_dict = json.loads(raw_args, parse_constant=_reject_nonfinite_json_constant)
        except (json.JSONDecodeError, TokenizerError, ValueError) as exc:
            raise TokenizerError(
                f"Tool call {fn_name!r} has invalid JSON string arguments: {exc}"
            ) from exc
    elif isinstance(raw_args, Mapping):
        args_dict = dict(raw_args)
    else:
        raise TokenizerError(
            f"Tool call {fn_name!r} arguments must be a mapping or JSON object string"
        )
    if not isinstance(args_dict, Mapping):
        raise TokenizerError(f"Tool call {fn_name!r} arguments must decode to an object")

    lines = [TOOL_CALL_OPEN_TAG, f"<function={fn_name.strip()}>"]
    for key, val in args_dict.items():
        if not isinstance(key, str) or not key.strip():
            raise TokenizerError(f"Tool call parameter name must be non-empty str, got {key!r}")
        if isinstance(val, str):
            val_str = val
        else:
            val_str = json.dumps(val, ensure_ascii=False, allow_nan=False)
        lines.append(f"<parameter={key.strip()}>\n{val_str}\n</parameter>")
    lines.append("</function>")
    lines.append(TOOL_CALL_CLOSE_TAG)
    return "\n".join(lines)


class Qwen4ChatAdapter:
    """Qwen4-35B-A3B ChatML formatter, dual-tokenizer bridge, and O(N) response parser."""

    resolve_tokenizer_source = staticmethod(resolve_tokenizer_source)

    def __init__(
        self,
        *,
        eos_token_ids: Sequence[int] = QWEN4_EOS_TOKEN_IDS,
        default_reasoning_effort: str = "high",
        preserve_thinking: bool = True,
        chat_template: str | None = None,
        chat_template_sha256: str | None = None,
        tokenizer: Any | None = None,
        vocab_size: int = 248_320,
        strict_qwen4_eos: bool = False,
    ) -> None:
        if not isinstance(strict_qwen4_eos, bool):
            raise TokenizerError(
                f"strict_qwen4_eos must be bool, got {strict_qwen4_eos!r}"
            )
        if not isinstance(preserve_thinking, bool):
            raise TokenizerError(
                f"preserve_thinking must be bool, got {preserve_thinking!r}"
            )
        if (
            not isinstance(default_reasoning_effort, str)
            or default_reasoning_effort not in VALID_REASONING_EFFORTS
        ):
            raise TokenizerError(
                f"default_reasoning_effort must be one of {VALID_REASONING_EFFORTS}, "
                f"got {default_reasoning_effort!r}"
            )
        if not _is_strict_int(vocab_size) or vocab_size < 300:
            raise TokenizerError(f"vocab_size must be an integer >= 300, got {vocab_size!r}")

        self._eos_token_ids: tuple[int, ...] = _validate_eos_sequence(
            eos_token_ids, strict_qwen4=strict_qwen4_eos
        )
        self.default_reasoning_effort: str = default_reasoning_effort
        self.preserve_thinking: bool = preserve_thinking
        self.tokenizer: Any | None = tokenizer
        self.vocab_size: int = int(vocab_size)

        if chat_template is not None:
            if not isinstance(chat_template, str):
                raise TokenizerError(
                    f"chat_template must be str or None, got {type(chat_template).__name__}"
                )
            computed = hash_tokenizer_template(chat_template)
            if chat_template_sha256 is not None and chat_template_sha256 != computed:
                raise TokenizerError(
                    f"chat_template_sha256 mismatch: provided {chat_template_sha256!r} != "
                    f"computed {computed!r}"
                )
            self._chat_template_sha256: str = computed
        elif chat_template_sha256 is not None:
            if not isinstance(chat_template_sha256, str):
                raise TokenizerError(
                    f"chat_template_sha256 must be str, got {type(chat_template_sha256).__name__}"
                )
            self._chat_template_sha256 = chat_template_sha256
        elif tokenizer is not None and isinstance(getattr(tokenizer, "chat_template", None), str):
            self._chat_template_sha256 = hash_tokenizer_template(tokenizer.chat_template)
        else:
            self._chat_template_sha256 = ""

        # Build lossless pure-Python fallback token ID table strictly disjoint from EOS IDs.
        self._im_end_id: int = self._eos_token_ids[0]
        reserved: set[int] = set(self._eos_token_ids)
        if len(self._eos_token_ids) >= 2:
            self._endoftext_id: int = self._eos_token_ids[-1]
        else:
            cand_eot = 248_044 if (self.vocab_size > 248_044 and 248_044 not in reserved) else 2
            while cand_eot in reserved:
                cand_eot += 1
            self._endoftext_id = cand_eot
            reserved.add(cand_eot)

        if self.vocab_size > 248_045 and 248_045 not in reserved:
            self._im_start_id: int = 248_045
        else:
            cand_start = 3
            while cand_start in reserved:
                cand_start += 1
            self._im_start_id = cand_start
        reserved.add(self._im_start_id)

        # Pick contiguous 256-slot byte block disjoint from reserved special IDs.
        byte_base = 32
        if any(byte_base <= rid < byte_base + 256 for rid in reserved):
            byte_base = 0
            while byte_base + 256 <= self.vocab_size and any(
                byte_base <= rid < byte_base + 256 for rid in reserved
            ):
                byte_base += 1
            if byte_base + 256 > self.vocab_size:
                raise TokenizerError(
                    f"Cannot allocate 256 disjoint byte tokens within vocab_size={self.vocab_size}"
                )
        self._byte_offset: int = byte_base
        self._special_id_to_token: dict[int, str] = {
            self._im_start_id: IM_START_TOKEN,
            self._im_end_id: IM_END_TOKEN,
            self._endoftext_id: ENDOFTEXT_TOKEN,
        }
        self._special_tokens_ordered: tuple[tuple[str, int], ...] = (
            (IM_START_TOKEN, self._im_start_id),
            (IM_END_TOKEN, self._im_end_id),
            (ENDOFTEXT_TOKEN, self._endoftext_id),
        )

    @classmethod
    def from_source(
        cls,
        source: TokenizerSource,
        **kwargs: Any,
    ) -> Qwen4ChatAdapter:
        """Create Qwen4ChatAdapter bound to a resolved TokenizerSource template SHA-256."""
        if not isinstance(source, TokenizerSource):
            raise TokenizerError(
                f"source must be TokenizerSource, got {type(source).__name__}"
            )
        kwargs.setdefault("chat_template_sha256", source.chat_template_sha256)
        return cls(**kwargs)

    @classmethod
    def from_config(
        cls,
        config: MemTQwen4Config,
        **kwargs: Any,
    ) -> Qwen4ChatAdapter:
        """Create Qwen4ChatAdapter bound to MemTQwen4Config EOS token IDs and vocab_size."""
        kwargs.setdefault("eos_token_ids", config.backbone.eos_token_id)
        kwargs.setdefault("vocab_size", config.backbone.vocab_size)
        return cls(**kwargs)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        return self._eos_token_ids

    @property
    def is_canonical_qwen4_eos(self) -> bool:
        return self._eos_token_ids == QWEN4_EOS_TOKEN_IDS

    @property
    def chat_template_sha256(self) -> str:
        return self._chat_template_sha256

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs using HF tokenizer if bound, else lossless UTF-8+special codec."""
        if not isinstance(text, str):
            raise TokenizerError(f"text must be str, got {type(text).__name__}")
        if self.tokenizer is not None:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
            return [int(tid) for tid in encoded]

        ids: list[int] = []
        pattern = getattr(self, "_special_token_re", None)
        if pattern is None:
            if self._special_tokens_ordered:
                tok_map = dict(self._special_tokens_ordered)
                pattern = re.compile(
                    "|".join(re.escape(tok) for tok, _ in self._special_tokens_ordered)
                )
            else:
                tok_map = {}
            self._special_token_re = pattern
            self._special_token_id_map = tok_map
        else:
            tok_map = self._special_token_id_map

        if pattern is None:
            for b in text.encode("utf-8"):
                ids.append(self._byte_offset + b)
            return ids

        pos = 0
        for match in pattern.finditer(text):
            start, end = match.span()
            if start > pos:
                for b in text[pos:start].encode("utf-8"):
                    ids.append(self._byte_offset + b)
            ids.append(tok_map[match.group(0)])
            pos = end
        if pos < len(text):
            for b in text[pos:].encode("utf-8"):
                ids.append(self._byte_offset + b)
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = False,
    ) -> str:
        """Decode token IDs using HF tokenizer if bound, else lossless pure-Python decoder."""
        if not isinstance(skip_special_tokens, bool):
            raise TokenizerError(
                f"skip_special_tokens must be bool, got {skip_special_tokens!r}"
            )
        if isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, Sequence):
            raise TokenizerError(
                f"token_ids must be a sequence of ints, got {type(token_ids).__name__}"
            )
        if self.tokenizer is not None:
            decoded: str = str(
                self.tokenizer.decode(
                    list(token_ids), skip_special_tokens=skip_special_tokens
                )
            )
            return decoded

        parts: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_tid in token_ids:
            if not _is_strict_int(raw_tid):
                raise TokenizerError(f"token_ids must contain strict ints, got {raw_tid!r}")
            tid = int(raw_tid)
            if tid in self._special_id_to_token:
                _flush_bytes()
                if not skip_special_tokens:
                    parts.append(self._special_id_to_token[tid])
            elif self._byte_offset <= tid < self._byte_offset + 256:
                byte_buf.append(tid - self._byte_offset)
            else:
                _flush_bytes()
                if not skip_special_tokens:
                    parts.append(f"<|tok_{tid}|>")
        _flush_bytes()
        return "".join(parts)

    def format_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        reasoning_effort: Any = _UNSET,
        preserve_thinking: Any = _UNSET,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Format chat messages into Qwen4 ChatML with explicit reasoning_effort and tools."""
        if reasoning_effort is _UNSET:
            effort = self.default_reasoning_effort
        else:
            if (
                not isinstance(reasoning_effort, str)
                or reasoning_effort not in VALID_REASONING_EFFORTS
            ):
                raise TokenizerError(
                    f"reasoning_effort must be one of {VALID_REASONING_EFFORTS}, "
                    f"got {reasoning_effort!r}"
                )
            effort = reasoning_effort

        if preserve_thinking is _UNSET:
            keep_thinking = self.preserve_thinking
        else:
            if not isinstance(preserve_thinking, bool):
                raise TokenizerError(
                    f"preserve_thinking must be a strict bool, got {preserve_thinking!r}"
                )
            keep_thinking = preserve_thinking

        if not isinstance(add_generation_prompt, bool):
            raise TokenizerError(
                f"add_generation_prompt must be a strict bool, got {add_generation_prompt!r}"
            )

        if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
            raise TokenizerError(
                f"messages must be a sequence of mappings, got {type(messages).__name__}"
            )

        validated_msgs: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, Mapping):
                raise TokenizerError(
                    f"messages[{idx}] must be a mapping, got {type(msg).__name__}"
                )
            role = msg.get("role")
            if not isinstance(role, str) or role not in VALID_MESSAGE_ROLES:
                raise TokenizerError(
                    f"messages[{idx}]['role'] must be one of {sorted(VALID_MESSAGE_ROLES)}, "
                    f"got {role!r}"
                )
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            if content is None:
                if role == "assistant" and tool_calls:
                    content_str = ""
                else:
                    raise TokenizerError(
                        f"messages[{idx}]['content'] must be str (None only allowed on assistant "
                        "messages with tool_calls)"
                    )
            elif isinstance(content, str):
                content_str = content
            else:
                raise TokenizerError(
                    f"messages[{idx}]['content'] must be str, got {type(content).__name__}"
                )

            thinking_val: str | None = None
            for tkey in ("thinking", "reasoning_content"):
                if tkey in msg and msg[tkey] is not None:
                    if not isinstance(msg[tkey], str):
                        raise TokenizerError(
                            f"messages[{idx}][{tkey!r}] must be str or None, "
                            f"got {type(msg[tkey]).__name__}"
                        )
                    if thinking_val is None:
                        thinking_val = msg[tkey]

            if tool_calls is not None:
                if isinstance(tool_calls, (str, bytes)) or not isinstance(tool_calls, Sequence):
                    raise TokenizerError(f"messages[{idx}]['tool_calls'] must be a sequence")
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        raise TokenizerError(
                            f"messages[{idx}]['tool_calls'] entries must be mappings"
                        )

            validated_msgs.append(
                {
                    "role": role,
                    "content": content_str,
                    "thinking": thinking_val,
                    "tool_calls": tool_calls,
                }
            )

        tools_block = ""
        if tools is not None:
            if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
                raise TokenizerError("tools must be a sequence of tool schema mappings or None")
            if len(tools) > 0:
                serialized_tools: list[str] = []
                for t_idx, tool in enumerate(tools):
                    if not isinstance(tool, Mapping):
                        raise TokenizerError(f"tools[{t_idx}] must be a mapping")
                    fn_name = tool.get("name")
                    if fn_name is None and isinstance(tool.get("function"), Mapping):
                        fn_name = tool["function"].get("name")
                    if not isinstance(fn_name, str) or not fn_name.strip():
                        raise TokenizerError(
                            f"tools[{t_idx}] must specify a non-empty string function name"
                        )
                    serialized_tools.append(
                        json.dumps(dict(tool), ensure_ascii=False, allow_nan=False)
                    )
                tools_json = "\n".join(serialized_tools)
                tools_block = (
                    "\n\n# Tools\n\n"
                    "You may call functions inside <tool_call>...</tool_call> XML tags:\n"
                    "<tools>\n"
                    f"{tools_json}\n"
                    "</tools>\n"
                    "Format each call as:\n"
                    "<tool_call>\n"
                    "<function=example_function>\n"
                    "<parameter=example_param>\nvalue\n</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )

        directive = f"Reasoning effort is set to {effort}."
        chunks: list[str] = []
        start_idx = 0

        if validated_msgs and validated_msgs[0]["role"] == "system":
            sys_body = validated_msgs[0]["content"]
            if directive in sys_body:
                merged_sys = sys_body
            elif sys_body:
                merged_sys = f"{directive}\n\n{sys_body}"
            else:
                merged_sys = directive
            start_idx = 1
        else:
            merged_sys = directive

        merged_sys = f"{merged_sys}{tools_block}"
        chunks.append(f"{IM_START_TOKEN}system\n{merged_sys}{IM_END_TOKEN}\n")

        idx = start_idx
        total = len(validated_msgs)
        while idx < total:
            msg = validated_msgs[idx]
            role = msg["role"]

            if role == "tool":
                tool_responses: list[str] = []
                while idx < total and validated_msgs[idx]["role"] == "tool":
                    t_content = validated_msgs[idx]["content"]
                    tool_responses.append(
                        f"{TOOL_RESPONSE_OPEN_TAG}\n{t_content}\n{TOOL_RESPONSE_CLOSE_TAG}"
                    )
                    idx += 1
                joined_tools = "\n".join(tool_responses)
                chunks.append(f"{IM_START_TOKEN}user\n{joined_tools}{IM_END_TOKEN}\n")
                continue

            if role == "assistant":
                body = msg["content"]
                explicit_think: str | None = msg["thinking"]
                if not keep_thinking:
                    _, stripped_body = _extract_think_blocks_linear(body)
                    body = stripped_body.lstrip("\r\n")
                else:
                    if (
                        explicit_think
                        and THINK_OPEN_TAG not in body
                        and THINK_CLOSE_TAG not in body
                    ):
                        body = (
                            f"{THINK_OPEN_TAG}\n{explicit_think}\n{THINK_CLOSE_TAG}\n{body}"
                            if body
                            else f"{THINK_OPEN_TAG}\n{explicit_think}\n{THINK_CLOSE_TAG}"
                        )
                tc_list = msg["tool_calls"]
                if tc_list:
                    tc_str = "\n".join(_serialize_tool_call_xml(tc) for tc in tc_list)
                    body = f"{body}\n{tc_str}" if body else tc_str
                chunks.append(f"{IM_START_TOKEN}assistant\n{body}{IM_END_TOKEN}\n")
                idx += 1
                continue

            # user or secondary system message
            chunks.append(f"{IM_START_TOKEN}{role}\n{msg['content']}{IM_END_TOKEN}\n")
            idx += 1

        if add_generation_prompt:
            if effort == "off":
                chunks.append(
                    f"{IM_START_TOKEN}assistant\n{THINK_OPEN_TAG}\n{THINK_CLOSE_TAG}\n"
                )
            else:
                chunks.append(f"{IM_START_TOKEN}assistant\n")

        return "".join(chunks)

    def parse_response(self, text: str) -> ParsedResponse:
        """Parse assistant output in strict O(N) linear time (zero ReDoS backtracking).

        `<tool_call>` blocks inside `<think>...</think>` are NEVER extracted as tool calls.
        """
        if not isinstance(text, str):
            raise TokenizerError(f"response text must be str, got {type(text).__name__}")
        cleaned = _strip_trailing_eos_tokens(text)
        thinking, outside_text = _extract_think_blocks_linear(cleaned)
        content, tool_calls = _extract_tool_calls_linear(outside_text)
        return ParsedResponse(thinking=thinking, content=content, tool_calls=tool_calls)
