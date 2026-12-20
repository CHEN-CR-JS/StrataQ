"""Pure-Python unit tests for M2 Feature F8: Dual Qwen4 Tokenizer, ChatML & O(N) Parser."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from strataq.config import StrataQConfig
from strataq.snapshot import hash_tokenizer_template
from strataq.tokenizer import (
    ENDOFTEXT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    QWEN4_BOS_TOKEN_ID,
    QWEN4_EOS_TOKEN_IDS,
    QWEN4_PAD_TOKEN_ID,
    VALID_REASONING_EFFORTS,
    ParsedResponse,
    Qwen4ChatAdapter,
    TokenizerError,
    TokenizerSource,
    ToolCall,
    load_hf_tokenizer,
    resolve_tokenizer_source,
    validate_qwen4_eos_token_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Constants & EOS Validation
# ---------------------------------------------------------------------------


def test_qwen4_special_token_constants() -> None:
    assert QWEN4_EOS_TOKEN_IDS == (248_046, 248_044)
    assert QWEN4_BOS_TOKEN_ID == 248_044
    assert QWEN4_PAD_TOKEN_ID == 248_044
    assert VALID_REASONING_EFFORTS == ("xhigh", "high", "low", "off")


def test_validate_qwen4_eos_token_ids_valid_and_invalid() -> None:
    assert validate_qwen4_eos_token_ids([248_046, 248_044]) == (248_046, 248_044)
    assert validate_qwen4_eos_token_ids((248_046, 248_044)) == (248_046, 248_044)

    for bad in (
        [248_044, 248_046],
        [248_046],
        [1, 2],
        [True, 248_044],
        "248046",
        [],
    ):
        with pytest.raises(TokenizerError):
            validate_qwen4_eos_token_ids(bad)  # type: ignore[arg-type]


def test_adapter_eos_strict_vs_synthetic() -> None:
    canon = Qwen4ChatAdapter(strict_qwen4_eos=True)
    assert canon.eos_token_ids == (248_046, 248_044)
    assert canon.is_canonical_qwen4_eos is True

    with pytest.raises(TokenizerError):
        Qwen4ChatAdapter(eos_token_ids=(1, 2), vocab_size=1024, strict_qwen4_eos=True)

    tiny_cfg = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    tiny_adapter = Qwen4ChatAdapter.from_config(tiny_cfg)
    assert tiny_adapter.eos_token_ids == (1, 2)
    assert tiny_adapter.is_canonical_qwen4_eos is False

    for bad_eos in ([], [1, 1], [True, 2], [-1, 2], "12"):
        with pytest.raises(TokenizerError):
            Qwen4ChatAdapter(eos_token_ids=bad_eos)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Dual Tokenizer Source Resolution (`tokenizer-compat/` vs Root `tiktoken`)
# ---------------------------------------------------------------------------


def test_resolve_source_prefers_compat_when_remote_disallowed(tmp_path: Path) -> None:
    root = tmp_path / "Qwen4-35B-A3B"
    compat = root / "tokenizer-compat"
    compat.mkdir(parents=True)

    (root / "encoding_qwen4.py").write_text("# root tiktoken code\n", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen4Tokenizer", "auto_map": {"AutoTokenizer": "a"}}),
        encoding="utf-8",
    )
    compat_tmpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    (compat / "tokenizer.json").write_text("{}", encoding="utf-8")
    (compat / "chat_template.jinja").write_text(compat_tmpl, encoding="utf-8")

    src_compat = resolve_tokenizer_source(root, allow_remote_code=False)
    assert src_compat.path == compat
    assert src_compat.mode == "tokenizer_compat"
    assert src_compat.trust_remote_code is False
    assert src_compat.requires_tiktoken is False
    assert src_compat.chat_template_path == compat / "chat_template.jinja"
    assert src_compat.chat_template_sha256 == hash_tokenizer_template(compat_tmpl)

    src_root = resolve_tokenizer_source(root, allow_remote_code=True)
    assert src_root.path == root
    assert src_root.mode == "root_tiktoken"
    assert src_root.trust_remote_code is True
    assert src_root.requires_tiktoken is True
    assert src_root.chat_template_path == root / "encoding_qwen4.py"
    assert src_root.chat_template_sha256 == hash_tokenizer_template("# root tiktoken code\n")


def test_resolve_source_root_only_requires_remote_code(tmp_path: Path) -> None:
    root = tmp_path / "root_only"
    root.mkdir()
    (root / "encoding_qwen4.py").write_text("class Qwen4Tokenizer: pass\n", encoding="utf-8")

    with pytest.raises(TokenizerError, match="tokenizer-compat"):
        resolve_tokenizer_source(root, allow_remote_code=False)

    src = resolve_tokenizer_source(root, allow_remote_code=True)
    assert src.mode == "root_tiktoken"
    assert src.trust_remote_code is True
    assert src.requires_tiktoken is True


def test_resolve_source_auto_map_only_detected_as_remote_code(tmp_path: Path) -> None:
    root = tmp_path / "auto_map_only"
    root.mkdir()
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {"AutoTokenizer": ["encoding_qwen4.Qwen4Tokenizer", None]},
                "chat_template": "TEMPLATE_V1",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(root, allow_remote_code=False)

    src = resolve_tokenizer_source(root, allow_remote_code=True)
    assert src.mode == "root_tiktoken"
    assert src.chat_template_sha256 == hash_tokenizer_template("TEMPLATE_V1")


def test_resolve_source_list_chat_template_in_tokenizer_config(tmp_path: Path) -> None:
    d = tmp_path / "std_dir"
    d.mkdir()
    ct_list = [{"name": "default", "template": "{{ content }}"}]
    (d / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "chat_template": ct_list}),
        encoding="utf-8",
    )

    src = resolve_tokenizer_source(d, allow_remote_code=False)
    assert src.mode == "root_standard"
    assert src.trust_remote_code is False
    expected_canonical = json.dumps(
        ct_list, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    assert src.chat_template_sha256 == hash_tokenizer_template(expected_canonical)


def test_resolve_source_hub_repo_id() -> None:
    src_safe = resolve_tokenizer_source("Qwen/Qwen4-35B-A3B", allow_remote_code=False)
    assert src_safe.mode == "tokenizer_compat"
    assert src_safe.trust_remote_code is False
    assert src_safe.requires_tiktoken is False
    assert src_safe.repo_id == "Qwen/Qwen4-35B-A3B"
    assert src_safe.subfolder == "tokenizer-compat"

    src_remote = resolve_tokenizer_source("Qwen/Qwen4-35B-A3B", allow_remote_code=True)
    assert src_remote.mode == "root_tiktoken"
    assert src_remote.trust_remote_code is True
    assert src_remote.requires_tiktoken is True
    assert src_remote.repo_id == "Qwen/Qwen4-35B-A3B"
    assert src_remote.subfolder is None


def test_resolve_source_invalid_inputs(tmp_path: Path) -> None:
    # Non-bool allow_remote_code
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source("Qwen/Qwen4-35B-A3B", allow_remote_code="false")  # type: ignore[arg-type]
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source("Qwen/Qwen4-35B-A3B", allow_remote_code=1)  # type: ignore[arg-type]

    # Missing paths, traversal, file instead of dir, empty dir
    for bad in ("", "   ", str(tmp_path / "missing"), "./missing", "../escape/repo", 123, None):
        with pytest.raises(TokenizerError):
            resolve_tokenizer_source(bad)  # type: ignore[arg-type]

    f = tmp_path / "file.txt"
    f.write_text("hi", encoding="utf-8")
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(f)

    empty = tmp_path / "empty_dir"
    empty.mkdir()
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(empty)

    # Corrupt JSON & duplicate keys & non-UTF-8
    bad_json = tmp_path / "bad_json"
    bad_json.mkdir()
    (bad_json / "tokenizer_config.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(bad_json)

    dup_json = tmp_path / "dup_json"
    dup_json.mkdir()
    (dup_json / "tokenizer_config.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(dup_json)

    bad_utf8 = tmp_path / "bad_utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "chat_template.jinja").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(TokenizerError):
        resolve_tokenizer_source(bad_utf8)


def test_adapter_from_source_and_template_sha_mismatch() -> None:
    src = TokenizerSource(
        path=Path("Qwen/Qwen4-35B-A3B/tokenizer-compat"),
        mode="tokenizer_compat",
        trust_remote_code=False,
        requires_tiktoken=False,
        chat_template_path=None,
        chat_template_sha256="a" * 64,
    )
    adapter = Qwen4ChatAdapter.from_source(src)
    assert adapter.chat_template_sha256 == "a" * 64

    default_adapter = Qwen4ChatAdapter()
    assert default_adapter.chat_template_sha256 == ""

    with pytest.raises(TokenizerError):
        Qwen4ChatAdapter(chat_template="hello", chat_template_sha256="0" * 64)


def test_load_hf_tokenizer_missing_transformers_raises_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="transformers"):
        load_hf_tokenizer("Qwen/Qwen4-35B-A3B", allow_remote_code=False)


# ---------------------------------------------------------------------------
# 3. ChatML Formatting, `reasoning_effort`, `_UNSET` Sentinel, Tools & Codec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("effort", VALID_REASONING_EFFORTS)
def test_format_messages_all_reasoning_efforts(effort: str) -> None:
    adapter = Qwen4ChatAdapter()
    out = adapter.format_messages(
        [{"role": "user", "content": "Hello"}],
        reasoning_effort=effort,
        add_generation_prompt=True,
    )
    assert f"Reasoning effort is set to {effort}." in out
    assert f"{IM_START_TOKEN}user\nHello{IM_END_TOKEN}\n" in out
    if effort == "off":
        assert out.endswith(f"{IM_START_TOKEN}assistant\n<think>\n</think>\n")
    else:
        assert out.endswith(f"{IM_START_TOKEN}assistant\n")


def test_format_messages_off_without_generation_prompt() -> None:
    adapter = Qwen4ChatAdapter()
    out = adapter.format_messages(
        [{"role": "user", "content": "Hi"}],
        reasoning_effort="off",
        add_generation_prompt=False,
    )
    assert "Reasoning effort is set to off." in out
    assert not out.endswith("<think>\n</think>\n")


@pytest.mark.parametrize("bad_effort", [None, True, False, 1, "", "medium", "HIGH", "none"])
def test_format_messages_rejects_invalid_reasoning_effort_including_explicit_none(
    bad_effort: Any,
) -> None:
    adapter = Qwen4ChatAdapter()
    with pytest.raises(TokenizerError):
        adapter.format_messages(
            [{"role": "user", "content": "Hi"}],
            reasoning_effort=bad_effort,
        )


def test_format_messages_rejects_non_bool_flags() -> None:
    adapter = Qwen4ChatAdapter()
    with pytest.raises(TokenizerError):
        adapter.format_messages([{"role": "user", "content": "Hi"}], preserve_thinking=None)
    with pytest.raises(TokenizerError):
        adapter.format_messages([{"role": "user", "content": "Hi"}], preserve_thinking=1)
    with pytest.raises(TokenizerError):
        adapter.format_messages([{"role": "user", "content": "Hi"}], add_generation_prompt=1)  # type: ignore[arg-type]


def test_format_messages_system_merge_and_deduplication() -> None:
    adapter = Qwen4ChatAdapter()
    merged = adapter.format_messages(
        [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "Hi"},
        ],
        reasoning_effort="low",
    )
    assert merged.startswith(
        f"{IM_START_TOKEN}system\nReasoning effort is set to low.\n\nYou are concise.{IM_END_TOKEN}\n"
    )

    already = adapter.format_messages(
        [
            {"role": "system", "content": "Reasoning effort is set to low.\nStay brief."},
            {"role": "user", "content": "Hi"},
        ],
        reasoning_effort="low",
    )
    assert already.count("Reasoning effort is set to low.") == 1


def test_format_messages_preserve_thinking_true_vs_false() -> None:
    adapter = Qwen4ChatAdapter()
    msgs = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "<think>secret chain</think>\nAnswer 1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "Answer 2", "thinking": "explicit thought"},
    ]

    kept = adapter.format_messages(msgs, preserve_thinking=True, add_generation_prompt=False)
    assert "secret chain" in kept
    assert "<think>\nexplicit thought\n</think>\nAnswer 2" in kept

    stripped = adapter.format_messages(msgs, preserve_thinking=False, add_generation_prompt=False)
    assert "secret chain" not in stripped
    assert "explicit thought" not in stripped
    assert "Answer 1" in stripped
    assert "Answer 2" in stripped


def test_format_messages_tools_and_tool_responses() -> None:
    adapter = Qwen4ChatAdapter()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_pet",
                "description": "Look up pet name",
                "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
            },
        }
    ]
    msgs = [
        {"role": "user", "content": "Find pet 7"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": "lookup_pet", "arguments": {"id": 7}}],
        },
        {"role": "tool", "content": '{"name": "memmy"}'},
        {"role": "tool", "content": '{"age": 2}'},
    ]
    formatted = adapter.format_messages(msgs, tools=tools, add_generation_prompt=True)
    assert "<tools>" in formatted
    assert "lookup_pet" in formatted
    assert "<function=lookup_pet>" in formatted
    assert "<parameter=id>\n7\n</parameter>" in formatted
    # Consecutive tool messages are grouped inside a single user turn.
    assert formatted.count("<tool_response>") == 2
    assert (
        f"{IM_START_TOKEN}user\n<tool_response>\n"
        '{"name": "memmy"}\n</tool_response>\n'
        '<tool_response>\n{"age": 2}\n</tool_response>'
        f"{IM_END_TOKEN}\n"
    ) in formatted


def test_fallback_encode_decode_lossless_and_eos_mapping() -> None:
    canon = Qwen4ChatAdapter()
    samples = [
        "Hello, Qwen4-35B-A3B!",
        "中文测试：参数化记忆 MemT-1.0 🐱✨",
        f"{IM_START_TOKEN}user\nHi{IM_END_TOKEN}{ENDOFTEXT_TOKEN}",
    ]
    for s in samples:
        ids = canon.encode(s)
        assert canon.decode(ids, skip_special_tokens=False) == s
    im_end_ids = canon.encode(IM_END_TOKEN)
    assert im_end_ids == [248_046]
    eot_ids = canon.encode(ENDOFTEXT_TOKEN)
    assert eot_ids == [248_044]
    assert canon.decode(canon.encode(f"A{IM_END_TOKEN}B"), skip_special_tokens=True) == "AB"

    # Tiny synthetic config (eos=(1, 2), vocab_size=1024)
    tiny_cfg = StrataQConfig.from_json_file(
        REPO_ROOT / "configs" / "qwen4_tiny_synthetic_strataq.json"
    )
    tiny = Qwen4ChatAdapter.from_config(tiny_cfg)
    ids = tiny.encode(f"{IM_START_TOKEN}hello{IM_END_TOKEN}{ENDOFTEXT_TOKEN}")
    assert all(0 <= tid < tiny_cfg.backbone.vocab_size for tid in ids)
    assert ids[-2:] == [1, 2]
    assert tiny.decode(ids, skip_special_tokens=False) == (
        f"{IM_START_TOKEN}hello{IM_END_TOKEN}{ENDOFTEXT_TOKEN}"
    )


# ---------------------------------------------------------------------------
# 4. O(N) Linear `parse_response` & ReDoS Security Stress Tests
# ---------------------------------------------------------------------------


def test_parse_response_plain_and_standard_think() -> None:
    adapter = Qwen4ChatAdapter()

    plain = adapter.parse_response("The kitten is named memmy.<|im_end|><|endoftext|>")
    assert plain == ParsedResponse(thinking=None, content="The kitten is named memmy.", tool_calls=())

    with_think = adapter.parse_response(
        "  <think>\nLine 1\nLine 2\n</think>\n\nFinal answer.<|im_end|>"
    )
    assert with_think.thinking == "Line 1\nLine 2"
    assert with_think.content == "Final answer."
    assert with_think.tool_calls == ()

    empty_think = adapter.parse_response("<think>\n</think>\nHello")
    assert empty_think.thinking == ""
    assert empty_think.content == "Hello"


def test_parse_response_unclosed_orphan_multiple_and_nested_think() -> None:
    adapter = Qwen4ChatAdapter()

    unclosed = adapter.parse_response("<think>still reasoning without close")
    assert unclosed.thinking == "still reasoning without close"
    assert unclosed.content == ""

    orphan = adapter.parse_response("implicit thought</think>Final text")
    assert orphan.thinking == "implicit thought"
    assert orphan.content == "Final text"

    multiple = adapter.parse_response("<think>First</think>Hello <think>Second</think>World")
    assert multiple.thinking == "First\n\nSecond"
    assert multiple.content == "Hello World"

    nested = adapter.parse_response(
        "<think>outer <think>inner</think> tail</think>Visible"
    )
    assert nested.thinking == "outer <think>inner</think> tail"
    assert nested.content == "Visible"


def test_parse_response_tool_call_inside_think_never_executed() -> None:
    adapter = Qwen4ChatAdapter()
    raw = (
        "<think>\n"
        "Maybe I should call:\n"
        "<tool_call>\n<function=delete_database>\n"
        "<parameter=force>\ntrue\n</parameter>\n</function>\n</tool_call>\n"
        "No, definitely do not!\n"
        "</think>\n"
        "Safe response."
    )
    parsed = adapter.parse_response(raw)
    assert parsed.tool_calls == ()
    assert parsed.content == "Safe response."
    assert parsed.thinking is not None and "delete_database" in parsed.thinking


def test_parse_response_xml_tool_calls_types_indentation_and_nonfinite() -> None:
    adapter = Qwen4ChatAdapter()
    raw = (
        "<think>checking</think>\n"
        "Running code:\n"
        "<tool_call>\n"
        "<function=run_py>\n"
        "<parameter=code>\n"
        "    def f():\n"
        "        return 1\n"
        "</parameter>\n"
        "<parameter=count>\n42\n</parameter>\n"
        "<parameter=ratio>\n3.5\n</parameter>\n"
        "<parameter=flag>\ntrue\n</parameter>\n"
        "<parameter=empty>\nnull\n</parameter>\n"
        "<parameter=items>\n[1, 2, 3]\n</parameter>\n"
        "<parameter=bad_nan>\nNaN\n</parameter>\n"
        "<parameter=bad_inf>\nInfinity\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=ping>\n"
        "<parameter=host>\nlocalhost\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = adapter.parse_response(raw)
    assert parsed.thinking == "checking"
    assert parsed.content == "Running code:"
    assert len(parsed.tool_calls) == 2

    tc0 = parsed.tool_calls[0]
    assert isinstance(tc0, ToolCall)
    assert tc0.name == "run_py"
    # Preserves exact leading 4-space indentation in multiline string!
    assert tc0.arguments["code"] == "    def f():\n        return 1"
    assert tc0.arguments["count"] == 42
    assert tc0.arguments["ratio"] == 3.5
    assert tc0.arguments["flag"] is True
    assert tc0.arguments["empty"] is None
    assert tc0.arguments["items"] == [1, 2, 3]
    # Non-finite JSON constants are NEVER parsed as float NaN/Inf!
    assert tc0.arguments["bad_nan"] == "NaN"
    assert isinstance(tc0.arguments["bad_nan"], str)
    assert tc0.arguments["bad_inf"] == "Infinity"
    assert isinstance(tc0.arguments["bad_inf"], str)

    tc1 = parsed.tool_calls[1]
    assert tc1.name == "ping"
    assert tc1.arguments == {"host": "localhost"}


def test_parse_response_json_tool_call_and_malformed_blocks() -> None:
    adapter = Qwen4ChatAdapter()

    json_tc = adapter.parse_response(
        '<tool_call>{"name": "search", "arguments": {"q": "memt", "k": 5}}</tool_call>'
    )
    assert len(json_tc.tool_calls) == 1
    assert json_tc.tool_calls[0].name == "search"
    assert json_tc.tool_calls[0].arguments == {"q": "memt", "k": 5}
    assert json_tc.content == ""

    # Non-finite JSON inside tool_call is rejected cleanly without raising.
    bad_json_nan = adapter.parse_response(
        '<tool_call>{"name": "search", "arguments": {"x": NaN}}</tool_call>'
    )
    assert bad_json_nan.tool_calls == ()
    assert "<tool_call>" in bad_json_nan.content

    # Unclosed / malformed / empty function name / nested tool_call
    for broken in (
        "<tool_call><function=f><parameter=x>1",
        "<tool_call><function=></function></tool_call>",
        "<tool_call><function=f><parameter=x>1</function></tool_call>",
        "<tool_call>not valid xml or json</tool_call>",
    ):
        parsed = adapter.parse_response(broken)
        assert parsed.tool_calls == ()
        assert broken in parsed.content

    nested_recovers = adapter.parse_response(
        "<tool_call>broken outer <tool_call><function=ok><parameter=a>1</parameter></function></tool_call>"
    )
    assert len(nested_recovers.tool_calls) == 1
    assert nested_recovers.tool_calls[0].name == "ok"
    assert nested_recovers.tool_calls[0].arguments == {"a": 1}


def test_parse_response_linear_time_redos_stress() -> None:
    adapter = Qwen4ChatAdapter()
    adversarial_inputs = [
        "<think>" * 20_000,
        "</think>" * 20_000,
        "<think>" * 20_000 + "</think>",
        "<tool_call><function=f><parameter=k>" * 10_000,
        "<tool_call>" * 20_000,
        "<tool_call>" * 20_000 + "</tool_call>",
    ]
    for payload in adversarial_inputs:
        t0 = time.perf_counter()
        res = adapter.parse_response(payload)
        elapsed = time.perf_counter() - t0
        assert isinstance(res, ParsedResponse)
        assert elapsed < 0.5, f"ReDoS regression: took {elapsed:.3f}s"
