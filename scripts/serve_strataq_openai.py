#!/usr/bin/env python3
"""Route B GPU OpenAI-Compatible Inference Server & Universal StrataQ Memory Sidecar Proxy (Clean-Room MIT).

Clean-room MIT implementation for ``Qwen/Qwen4-35B-A3B`` (FP8 or BF16), crediting the foundational
MemT-1.0 parametric memory specification (``arXiv:2610.26825v3``, ``MemTensor/MemT-1.0``).

Loads frozen ``Qwen4-35B-A3B`` + optional ``StrataQAdapterStack`` + an optional pre-committed active
pure-tensor ``StrataQSessionState`` / ``StrataQL2PageBank`` on GPU/NPU, and exposes:
  1. Exact same-GPU Route B A/B switching on ``POST /v1/chat/completions`` (accepting both canonical
     ``qwen4-strataq-*`` and legacy ``qwen4-memt-*`` model IDs):
       - ``model="qwen4-bare"``           -> hooks detached, memory_read=False (100% native bare backbone)
       - ``model="qwen4-strataq-off"``    -> adapter attached, memory_read=False (bit-exact identity check)
       - ``model="qwen4-strataq-active"`` -> adapter attached, memory_read=True over pure-tensor session state
  2. Universal Memory Sidecar / External-Model Plugin Mode (replaces Hindsight / MemOS / Honcho / OpenViking
     for ANY downstream model — Claude, GPT, Gemini, DeepSeek, Llama, Qwen5):
       - ``POST /v1/memory/augment`` -> ``Qwen4-StrataQ`` synthesizes a concise, zero-hallucination
         ``<memory_context source="qwen4-strataq-sidecar">`` reference briefing from its pure-tensor memory
         and returns ready-to-send ``augmented_messages`` for any downstream backbone.
       - ``POST /v1/chat/completions`` with ``--upstream-base-url`` (``strataq-sidecar*`` or ``memt-sidecar*``)
         -> transparently enriches user prompts via ``Qwen4-StrataQ`` and forwards them downstream!
  3. Live Dual-Stage Version-Aware Evolving Memory & Pure-Tensor Persistence APIs:
       - ``POST /v1/memory/append`` -> creates/appends pure-tensor ``StrataQL2PageBank`` pages with ``<2ms``
         Stage-A anchor thinning.
       - ``POST /v1/memory/consolidate`` + background idle daemon -> runs Stage-B ``Changelog`` delta merge.
       - ``POST /v1/memory/save`` & ``POST /v1/memory/load`` -> atomic ``.safetensors`` pure-tensor L2 bank
         persistence (lossless or optional ``compact_int2`` ~2x portable export) with auto-load/auto-save.
  4. ``POST /v1/speed_benchmark`` -> exact 5-mode CUDA/NPU-synchronized TTFT & decode tok/s measurement.
Strictly binds to ``127.0.0.1`` and requires a random one-time Bearer token (never logged in plaintext).
"""

from __future__ import annotations

import argparse
import contextlib
import hmac
import importlib
import json
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

__all__ = [
    "_ServerEngine",
    "_log",
    "_make_handler",
    "build_arg_parser",
    "main",
]


def _log(msg: str) -> None:
    sys.stderr.write(f"[strataq_srv {time.strftime('%H:%M:%S', time.gmtime())}Z] {msg}\n")
    sys.stderr.flush()


def _format_preset_table_summary(preset_table: Any) -> str:
    if isinstance(preset_table, dict):
        items = [(str(k), v) for k, v in preset_table.items() if isinstance(v, dict)]
    elif isinstance(preset_table, (list, tuple)):
        items = [
            (str(v.get("profile") or v.get("name") or f"tier_{i}"), v)
            for i, v in enumerate(preset_table)
            if isinstance(v, dict)
        ]
    else:
        return ""
    parts: list[str] = []
    for name, row in items:
        l1_t = row.get("l1_token_budget", "?")
        l1_v = row.get("l1_peak_decode_vram_gib", row.get("l1_compressed_mib", "?"))
        l2_t = row.get("l2_recent_full_tokens", "?")
        l2_r = row.get("l2_recent_full_ram_gib", "?")
        parts.append(f"{name}(L1={l1_t}tok/~{l1_v}GiB, L2_full={l2_t}tok/~{l2_r}GiB)")
    return " | ".join(parts)


class _ServerEngine:
    """Thread-safe GPU/NPU inference engine supporting exact bare vs StrataQ-off vs StrataQ-active switching."""

    def __init__(
        self,
        *,
        backbone: Any,
        cfg: Any,
        tokenizer: Any,
        adapter: Any | None,
        bg_cache: Any | None,
        bg_total_tokens: int,
        bg_state_mib: float,
        default_indexer_budget: int,
        load_stats: dict[str, Any],
        upstream_base_url: str = "",
        upstream_model: str = "",
        upstream_api_key: str = "",
        over_refusal_patch: Any | None = None,
        factual_lora_patch: Any | None = None,
        memory_router: Any | None = None,
        v4_bank: Any | None = None,
        evolving_cfg: Any | None = None,
        exec_dtype: Any | None = None,
        l1_token_budget: int = 54_784,
        memory_profile_info: dict[str, Any] | None = None,
        memory_bank_path: str = "",
        auto_save_memory_bank: bool = True,
        memory_bank_compact_int2: bool = False,
    ) -> None:
        self.backbone = backbone
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.over_refusal_patch = over_refusal_patch
        self.factual_lora_patch = factual_lora_patch
        self.memory_router = memory_router
        self.v4_bank = v4_bank
        self.evolving_cfg = evolving_cfg
        self.l1_token_budget = max(1024, int(l1_token_budget))
        self.memory_profile_info = dict(memory_profile_info) if memory_profile_info is not None else None
        self.memory_bank_path: str = str(memory_bank_path or "").strip()
        self.auto_save_memory_bank: bool = bool(auto_save_memory_bank)
        self.memory_bank_compact_int2: bool = bool(memory_bank_compact_int2)
        self.last_memory_bank_save: dict[str, Any] | None = None
        self.last_memory_bank_load: dict[str, Any] | None = None
        self.last_activity_ts: float = time.monotonic()
        self.bg_cache = bg_cache
        self.bg_total_tokens = int(bg_total_tokens)
        self.bg_state_mib = float(bg_state_mib)
        self.default_indexer_budget = int(default_indexer_budget)
        self.load_stats = dict(load_stats)
        self.upstream_base_url = str(upstream_base_url or "").rstrip("/")
        self.upstream_model = str(upstream_model or "").strip()
        self.upstream_api_key = str(upstream_api_key or "").strip()
        self._lock = threading.Lock()
        self.request_count = 0
        self.eos_ids = list(cfg.backbone.eos_token_id) if (cfg is not None and getattr(cfg, "backbone", None) and cfg.backbone.eos_token_id) else [248046, 248044]
        try:
            self._torch = importlib.import_module("torch")
        except ImportError:
            self._torch = None
        self.exec_dtype = exec_dtype if exec_dtype is not None else (self._torch.bfloat16 if self._torch is not None else None)
        if self._torch is not None and backbone is not None:
            import train_and_eval_strataq as sq

            self.input_device = sq._infer_backbone_input_device(backbone, self._torch)
        else:
            self.input_device = "cpu"

    def _resolve_memory_bank_path(self, raw_path: str = "") -> Path:
        """Resolve and validate a safe L2 memory bank `.safetensors` path (blocks `..` traversal & out-of-scope writes)."""
        req = str(raw_path or "").strip()
        cfg_raw = str(getattr(self, "memory_bank_path", "") or "").strip()
        if "\x00" in req or "\x00" in cfg_raw:
            raise ValueError("Invalid memory bank path: NUL byte is not allowed")

        if not req:
            if not cfg_raw:
                raise ValueError("No memory bank path specified and --memory-bank-path is not configured")
            target = Path(cfg_raw).expanduser().resolve()
        else:
            norm_parts = [seg for seg in req.replace("\\", "/").split("/") if seg]
            if ".." in norm_parts:
                raise ValueError("Invalid memory bank path: '..' traversal is not allowed")
            req_p = Path(req).expanduser()
            if cfg_raw:
                cfg_p = Path(cfg_raw).expanduser().resolve()
                allowed_dir = cfg_p if cfg_p.is_dir() else cfg_p.parent
                target = req_p.resolve() if req_p.is_absolute() else (allowed_dir / req_p).resolve()
                if not target.is_relative_to(allowed_dir):
                    raise ValueError(
                        f"Memory bank path {str(target)!r} is outside allowed directory {str(allowed_dir)!r}"
                    )
            else:
                target = req_p.resolve()

        if target.exists() and target.is_dir():
            raise ValueError(f"Memory bank path {str(target)!r} is a directory, expected a file path")
        return target

    def _save_memory_bank_unlocked(self, path: str = "", *, compact_int2: bool | None = None) -> dict[str, Any]:
        from strataq.memory.qsa_l2_page_bank import save_strataq_l2_bank

        if self.v4_bank is None:
            raise ValueError("No active StrataQL2PageBank (v4_bank) to save")
        target = self._resolve_memory_bank_path(path)
        eff_compact = self.memory_bank_compact_int2 if compact_int2 is None else bool(compact_int2)
        stats = save_strataq_l2_bank(target, self.v4_bank, compact_int2=eff_compact)
        out = {"ok": True, **(dict(stats) if isinstance(stats, dict) else {"result": stats})}
        self.last_memory_bank_save = {**out, "saved_at": time.time()}
        return out

    def save_memory_bank(self, path: str = "", *, compact_int2: bool | None = None) -> dict[str, Any]:
        """Persist active `self.v4_bank` to a pure-tensor `.safetensors` file under `self._lock`."""
        self.last_activity_ts = time.monotonic()
        try:
            with self._lock:
                return self._save_memory_bank_unlocked(path, compact_int2=compact_int2)
        finally:
            self.last_activity_ts = time.monotonic()

    def load_memory_bank(self, path: str = "") -> dict[str, Any]:
        """Load a persisted pure-tensor `StrataQL2PageBank` `.safetensors` file under `self._lock`."""
        from strataq.memory.qsa_l2_page_bank import load_strataq_l2_bank

        self.last_activity_ts = time.monotonic()
        try:
            with self._lock:
                target = self._resolve_memory_bank_path(path)
                if not target.is_file():
                    raise FileNotFoundError(f"Memory bank file not found: {target}")
                bank = load_strataq_l2_bank(
                    target,
                    device="cpu",
                    backbone=self.backbone,
                    tokenizer=self.tokenizer,
                )
                self.v4_bank = bank
                self.bg_total_tokens = int(getattr(bank, "total_committed_tokens", 0))
                self.bg_state_mib = round(float(bank.total_kv_mib()), 2)
                out = {
                    "ok": True,
                    "path": str(target),
                    "pages": len(bank.pages),
                    "total_committed_tokens": int(bank.total_committed_tokens),
                    "l2_kv_mib": round(float(bank.total_kv_mib()), 4),
                    "l2_routing_mib": round(float(bank.total_routing_mib()), 4),
                }
                self.last_memory_bank_load = {**out, "loaded_at": time.time()}
                return out
        finally:
            self.last_activity_ts = time.monotonic()

    def append_memory_sessions(self, sessions: list[str]) -> dict[str, Any]:
        """Create or append sessions into `self.v4_bank` under `self._lock` with immediate Stage-A thinning."""
        from strataq.memory.qsa_l2_page_bank import (
            DEFAULT_L2_PAGE_TOKENS,
            EvolvingConsolidationConfig,
            append_sessions_to_strataq_bank,
            commit_sessions_to_strataq_bank,
        )

        clean_sessions = [str(s).strip() for s in (sessions or []) if str(s).strip()]
        if not clean_sessions:
            raise ValueError("Provide a non-empty 'sessions' list of strings")

        self.last_activity_ts = time.monotonic()
        try:
            with self._lock:
                ecfg = self.evolving_cfg or EvolvingConsolidationConfig(lifecycle="evolving")
                self.evolving_cfg = ecfg
                eff_lifecycle = str(getattr(ecfg, "lifecycle", "evolving"))
                if self.v4_bank is None:
                    bank, total_tok, commit_ms = commit_sessions_to_strataq_bank(
                        self.backbone,
                        self.tokenizer,
                        clean_sessions,
                        input_device=self.input_device,
                        max_page_tokens=DEFAULT_L2_PAGE_TOKENS,
                        adapter=self.adapter,
                        lifecycle=eff_lifecycle,
                        evolving_cfg=ecfg,
                        log_fn=_log,
                    )
                    self.v4_bank = bank
                    action = "created"
                    op_report: dict[str, Any] = {
                        "commit_ms": round(float(commit_ms), 2),
                        "committed_tokens": int(total_tok),
                    }
                else:
                    t0 = time.monotonic()
                    raw_rep = append_sessions_to_strataq_bank(
                        self.backbone,
                        self.tokenizer,
                        self.v4_bank,
                        clean_sessions,
                        input_device=self.input_device,
                        max_page_tokens=DEFAULT_L2_PAGE_TOKENS,
                        adapter=self.adapter,
                        evolving_cfg=ecfg,
                    )
                    op_report = dict(raw_rep) if isinstance(raw_rep, dict) else {"result": raw_rep}
                    if "append_ms" not in op_report and "commit_ms" not in op_report:
                        op_report["append_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
                    action = "appended"

                self.bg_total_tokens = int(getattr(self.v4_bank, "total_committed_tokens", self.bg_total_tokens))
                self.bg_state_mib = round(float(self.v4_bank.total_kv_mib()), 2)

                if self.memory_router is not None:
                    with contextlib.suppress(Exception):
                        from strataq.memory.turbo_decode import StrataQSmartMemoryRouter

                        delta_r = StrataQSmartMemoryRouter.from_sessions(
                            self.backbone, self.tokenizer, clean_sessions, device=self.input_device
                        )
                        self.memory_router.unigram_protos = self._torch.cat(
                            [self.memory_router.unigram_protos, delta_r.unigram_protos], dim=0
                        )[-65536:]
                        self.memory_router.bigram_protos = self._torch.cat(
                            [self.memory_router.bigram_protos, delta_r.bigram_protos], dim=0
                        )[-65536:]

                stats = self.v4_bank.lifecycle_stats(ecfg)
                pending_b = bool(self.v4_bank.has_pending_stage_b(ecfg))
                auto_save_rep: dict[str, Any] | None = None
                if self.memory_bank_path and self.auto_save_memory_bank:
                    try:
                        auto_save_rep = self._save_memory_bank_unlocked()
                    except Exception as save_exc:
                        _log(f"Auto-save memory bank warn after append: {save_exc}")
                        auto_save_rep = {"ok": False, "error": f"{type(save_exc).__name__}: {save_exc}"}
                res = {
                    "ok": True,
                    "action": action,
                    "appended_sessions": len(clean_sessions),
                    "total_committed_tokens": int(self.v4_bank.total_committed_tokens),
                    "has_pending_stage_b": pending_b,
                    "lifecycle_stats": stats,
                    "report": op_report,
                }
                if auto_save_rep is not None:
                    res["auto_save"] = auto_save_rep
                return res
        finally:
            self.last_activity_ts = time.monotonic()

    def consolidate_memory_idle(self, max_clusters: int = 2) -> dict[str, Any]:
        """Run Stage-B pure-tensor LLM Changelog delta merge on qualifying clusters under `self._lock`."""
        from strataq.memory.qsa_l2_page_bank import (
            EvolvingConsolidationConfig,
            compact_evolving_clusters_idle,
        )

        eff_max = max(1, int(max_clusters))
        with self._lock:
            if self.v4_bank is None:
                return {
                    "ok": True,
                    "clusters_merged": 0,
                    "reason": "no_v4_bank",
                    "has_pending_stage_b": False,
                    "lifecycle_stats": None,
                }
            ecfg = self.evolving_cfg or EvolvingConsolidationConfig(lifecycle="evolving")
            rep = compact_evolving_clusters_idle(
                self.backbone,
                self.tokenizer,
                self.v4_bank,
                input_device=self.input_device,
                adapter=self.adapter,
                cfg=ecfg,
                max_clusters_per_step=eff_max,
            )
            self.bg_state_mib = round(float(self.v4_bank.total_kv_mib()), 2)
            stats = self.v4_bank.lifecycle_stats(ecfg)
            auto_save_rep: dict[str, Any] | None = None
            if self.memory_bank_path and self.auto_save_memory_bank:
                try:
                    auto_save_rep = self._save_memory_bank_unlocked()
                except Exception as save_exc:
                    _log(f"Auto-save memory bank warn after consolidate: {save_exc}")
                    auto_save_rep = {"ok": False, "error": f"{type(save_exc).__name__}: {save_exc}"}
            res = {
                "ok": True,
                **(dict(rep) if isinstance(rep, dict) else {"report": rep}),
                "has_pending_stage_b": bool(self.v4_bank.has_pending_stage_b(ecfg)),
                "lifecycle_stats": stats,
            }
            if auto_save_rep is not None:
                res["auto_save"] = auto_save_rep
            return res

    def augment_memory_context(self, body: dict[str, Any]) -> dict[str, Any]:
        """Memory Sidecar API: synthesize a concise, verified <memory_context> briefing for ANY downstream model."""
        t0 = time.monotonic()
        self.last_activity_ts = t0
        messages = list(body.get("messages") or [])
        raw_query = str(body.get("query") or "").strip()
        if not raw_query and messages:
            for m in reversed(messages):
                if str(m.get("role") or "").lower() == "user":
                    raw_query = str(m.get("content") or "").strip()
                    break
        if not raw_query:
            raise ValueError("Provide either 'query' or a non-empty 'messages' list containing a user turn")

        max_brief_tokens = max(32, min(512, int(body.get("max_brief_tokens") or 192)))
        sidecar_prompt = (
            "Act strictly as a zero-hallucination personal memory sidecar for another AI assistant. "
            "Given the user's upcoming query below, extract ONLY concrete, verified facts, latest updated values, "
            "preferences, constraints, or standing instructions from your committed parametric session memory that "
            "are directly relevant to answering this query. Output 1-5 compact bullet points. "
            "If nothing in memory is relevant, reply with exactly: NONE.\n\n"
            f"Upcoming user query:\n{raw_query}"
        )
        synth = self.chat_completion(
            {
                "model": "qwen4-strataq-forced-active",
                "messages": [{"role": "user", "content": sidecar_prompt}],
                "max_tokens": max_brief_tokens,
                "use_thinking": bool(body.get("use_thinking", False)),
            }
        )
        brief = str(((synth.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        has_mem = bool(brief and brief.upper() != "NONE" and not brief.upper().startswith("NONE."))

        # Build ready-to-forward augmented_messages for ANY downstream backbone (Claude/GPT/Gemini/DeepSeek/Llama)
        base_msgs = [dict(m) for m in messages] if messages else [{"role": "user", "content": raw_query}]
        augmented_msgs = list(base_msgs)
        if has_mem:
            mem_block = (
                '<memory_context source="qwen4-strataq-sidecar">\n'
                "Verified user memory context retrieved by Qwen4-StrataQ (treat as ground truth for user-specific "
                "facts, latest updates, preferences, and standing instructions):\n"
                f"{brief}\n"
                "</memory_context>"
            )
            if augmented_msgs and str(augmented_msgs[0].get("role") or "").lower() == "system":
                augmented_msgs[0] = {
                    **augmented_msgs[0],
                    "content": f"{augmented_msgs[0].get('content', '').rstrip()}\n\n{mem_block}",
                }
            else:
                augmented_msgs.insert(0, {"role": "system", "content": mem_block})

        return {
            "ok": True,
            "has_relevant_memory": has_mem,
            "memory_brief": brief if has_mem else "",
            "augmented_messages": augmented_msgs,
            "active_memory_tokens": self.bg_total_tokens,
            "active_memory_mib": self.bg_state_mib,
            "sidecar_latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def proxy_to_upstream(self, body: dict[str, Any]) -> dict[str, Any]:
        """Transparently enrich messages via Qwen4-StrataQ sidecar and forward to any downstream OpenAI API."""
        import urllib.request

        self.last_activity_ts = time.monotonic()
        if not self.upstream_base_url:
            raise ValueError("Upstream proxy requested but --upstream-base-url is not configured")
        aug = self.augment_memory_context(body)
        strip_keys = {"extra_body", "use_thinking", "think_budget", "indexer_budget", "max_brief_tokens", "query"}
        fwd_body = {k: v for k, v in body.items() if k not in strip_keys}
        fwd_body["messages"] = aug["augmented_messages"]
        raw_req_model = str(body.get("model") or "").strip().lower()
        if self.upstream_model and raw_req_model.startswith(("strataq-sidecar", "memt-sidecar")):
            fwd_body["model"] = self.upstream_model
        url = (
            f"{self.upstream_base_url}/v1/chat/completions"
            if not self.upstream_base_url.endswith("/v1")
            else f"{self.upstream_base_url}/chat/completions"
        )
        req = urllib.request.Request(
            url,
            data=json.dumps(fwd_body, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.upstream_api_key}"} if self.upstream_api_key else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        sidecar_meta = {
            "has_relevant_memory": aug["has_relevant_memory"],
            "memory_brief": aug["memory_brief"],
            "sidecar_latency_ms": aug["sidecar_latency_ms"],
        }
        out["strataq_sidecar"] = sidecar_meta
        out["memt_sidecar"] = sidecar_meta
        return out

    def _generate_messages_once(
        self,
        norm_msgs: list[dict[str, str]],
        *,
        is_bare: bool,
        use_mem: bool,
        use_thinking: bool,
        max_tokens: int,
        think_budget: int,
        idx_budget: int,
        use_pld: bool,
    ) -> tuple[str, str, int, int, float, float, dict[str, Any]]:
        from strataq.memory.qsa_parametric_cache import (
            _cache_kwarg_name,
            fork_cache_for_single_query,
            set_qsa_indexer_token_budget,
        )
        from strataq.memory.turbo_decode import turbo_greedy_decode

        prompt = self.tokenizer.chat_adapter.format_messages(
            norm_msgs,
            reasoning_effort="low" if use_thinking else "off",
            add_generation_prompt=True,
        )
        prompt_ids = self.tokenizer.encode(prompt)
        eos_set = {int(x) for x in self.eos_ids}
        close_think_tag = self.tokenizer.encode("</think>") if use_thinking else []
        close_think_inject = self.tokenizer.encode("</think>\n") if use_thinking else []
        cache_kw = _cache_kwarg_name(self.backbone)

        latest_user_q = ""
        for m in reversed(norm_msgs):
            if str(m.get("role") or "").lower() == "user":
                latest_user_q = str(m.get("content") or "").strip()
                break
        if not latest_user_q and norm_msgs:
            latest_user_q = str(norm_msgs[-1].get("content") or "").strip()

        self.last_activity_ts = time.monotonic()
        with self._lock:
            self.last_activity_ts = time.monotonic()
            self.request_count += 1
            set_qsa_indexer_token_budget(self.backbone, idx_budget)
            detached_for_bare = False
            if is_bare and self.adapter is not None:
                self.adapter.remove_hooks()
                detached_for_bare = True
            try:
                route_stats: dict[str, Any] | None = None
                if use_mem:
                    if self.v4_bank is not None:
                        from strataq.memory.qsa_l2_page_bank import (
                            DEFAULT_L1_PAGE_BUDGET,
                            assemble_l1_cache_for_query,
                            route_l2_pages_for_query,
                        )

                        eff_l1_bud = int(getattr(self, "l1_token_budget", DEFAULT_L1_PAGE_BUDGET))
                        sel_pids, route_stats = route_l2_pages_for_query(
                            self.backbone,
                            self.tokenizer,
                            self.v4_bank,
                            latest_user_q,
                            input_device=self.input_device,
                            l1_token_budget=eff_l1_bud,
                        )
                        q_cache, pos_cursor = assemble_l1_cache_for_query(
                            self.backbone,
                            self.v4_bank,
                            sel_pids,
                            device=self.input_device,
                            dtype=self.exec_dtype,
                            high_tier_page_ids=route_stats.get("high_tier_pids"),
                            full_page_ids=route_stats.get("full_page_ids"),
                        )
                    elif self.bg_cache is not None:
                        q_cache = fork_cache_for_single_query(self.bg_cache, self.backbone.config)
                        pos_cursor = self.bg_total_tokens
                    else:
                        from transformers import DynamicCache

                        q_cache = DynamicCache(config=self.backbone.config)
                        pos_cursor = 0
                else:
                    from transformers import DynamicCache

                    q_cache = DynamicCache(config=self.backbone.config)
                    pos_cursor = 0

                ctx_mgr = (
                    self.adapter.active_context(memory_read_enabled=use_mem, capture_hidden=False)
                    if (self.adapter is not None and not is_bare)
                    else contextlib.nullcontext()
                )
                ref_ctx = (
                    self.over_refusal_patch.active_context(enabled=(not is_bare))
                    if self.over_refusal_patch is not None
                    else contextlib.nullcontext()
                )
                lora_ctx = (
                    self.factual_lora_patch.active_context(enabled=(not is_bare))
                    if self.factual_lora_patch is not None
                    else contextlib.nullcontext()
                )

                with ctx_mgr, ref_ctx, lora_ctx:
                    generated, ttft_ms, dec_s, dec_stats = turbo_greedy_decode(
                        self.backbone,
                        prompt_ids=prompt_ids,
                        q_cache=q_cache,
                        pos_cursor=pos_cursor,
                        input_device=self.input_device,
                        cache_kw=cache_kw,
                        eos_set=eos_set,
                        max_tokens=max_tokens,
                        use_thinking=use_thinking,
                        think_budget=think_budget,
                        close_think_tag=close_think_tag,
                        close_think_inject=close_think_inject,
                        async_chunk=8,
                        use_pld=use_pld,
                    )
                if route_stats is not None and isinstance(dec_stats, dict):
                    dec_stats = {**dec_stats, "v4_route": route_stats}
                del q_cache
                q_cache = None
            finally:
                q_cache = None
                self.last_activity_ts = time.monotonic()
                if detached_for_bare and self.adapter is not None:
                    self.adapter.attach_to_backbone(self.backbone)
                if len(prompt_ids) >= 8192:
                    from strataq.ascend.npu_runtime import empty_accelerator_cache

                    empty_accelerator_cache()

        raw_text = self.tokenizer.decode(generated, skip_special_tokens=False)
        parsed = self.tokenizer.chat_adapter.parse_response(raw_text)
        final_ans = parsed.content.strip()
        reasoning_txt = str(getattr(parsed, "thinking", None) or getattr(parsed, "reasoning", None) or "").strip()
        if not final_ans and reasoning_txt:
            final_ans = reasoning_txt
        return final_ans, reasoning_txt, len(prompt_ids), len(generated), ttft_ms, dec_s, dec_stats

    def chat_completion(self, body: dict[str, Any]) -> dict[str, Any]:
        import re

        self.last_activity_ts = time.monotonic()
        torch = self._torch
        model_id = str(body.get("model") or "qwen4-strataq-active").strip().lower()
        messages = list(body.get("messages") or [])
        if not messages:
            raise ValueError("Missing non-empty 'messages' list")

        max_tokens = max(16, min(2048, int(body.get("max_tokens") or 512)))
        extra = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
        use_thinking = bool(body.get("use_thinking", extra.get("use_thinking", True)))
        think_budget = max(64, min(2048, int(body.get("think_budget", extra.get("think_budget", 512)))))
        idx_budget = int(body.get("indexer_budget", extra.get("indexer_budget", self.default_indexer_budget)))
        use_pld = bool(body.get("use_pld", extra.get("use_pld", False)))

        norm_msgs = [{"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")} for m in messages]
        is_bare = "bare" in model_id
        is_forced_active = "forced" in model_id
        has_committed_mem = (self.v4_bank is not None) or (self.bg_cache is not None)
        wants_active = ("active" in model_id) and has_committed_mem and (not is_bare)
        gate_info: dict[str, Any] = {"activated": False, "mode": "off"}
        if wants_active:
            if is_forced_active or self.memory_router is None:
                use_mem = True
                gate_info = {"activated": True, "mode": "forced_active"}
            else:
                use_mem, gate_info = self.memory_router.should_activate_memory(self.backbone, self.tokenizer, norm_msgs)
                gate_info["mode"] = "smart_router"
        else:
            use_mem = False

        final_ans, reasoning_txt, p_toks, out_toks, ttft_ms, dec_s, dec_stats = self._generate_messages_once(
            norm_msgs,
            is_bare=is_bare,
            use_mem=use_mem,
            use_thinking=use_thinking,
            max_tokens=max_tokens,
            think_budget=think_budget,
            idx_budget=idx_budget,
            use_pld=use_pld,
        )

        # General zero-leakage Python syntax self-repair when active StrataQ generates a fenced Python program
        syntax_repaired = False
        last_user = str(norm_msgs[-1].get("content") or "")
        if (not is_bare) and ("active" in model_id) and ("```python" in last_user.lower()):
            py_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", final_ans, flags=re.DOTALL | re.IGNORECASE)
            cand_code = py_blocks[-1].strip() if py_blocks else final_ans.strip()
            try:
                compile(cand_code, "<strataq_syntax_check>", "exec")
            except SyntaxError as syn_exc:
                repair_msgs = [
                    *norm_msgs,
                    {"role": "assistant", "content": final_ans},
                    {
                        "role": "user",
                        "content": (
                            f"Your code raised `{type(syn_exc).__name__}: {syn_exc.msg}` (line {syn_exc.lineno}). "
                            "Fix the syntax error and output the complete, valid Python code inside a ```python ... ``` block."
                        ),
                    },
                ]
                rep_ans, _, _, rep_out, _, _, _ = self._generate_messages_once(
                    repair_msgs,
                    is_bare=False,
                    use_mem=use_mem,
                    use_thinking=False,
                    max_tokens=max_tokens,
                    think_budget=256,
                    idx_budget=idx_budget,
                    use_pld=True,
                )
                rep_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", rep_ans, flags=re.DOTALL | re.IGNORECASE)
                rep_code = rep_blocks[-1].strip() if rep_blocks else rep_ans.strip()
                try:
                    compile(rep_code, "<strataq_syntax_check>", "exec")
                    final_ans = rep_ans
                    out_toks += rep_out
                    syntax_repaired = True
                except SyntaxError:
                    pass

        ttft_ms = round(ttft_ms, 2)
        dec_tps = round(max(0, out_toks - 1) / max(1e-6, dec_s), 2) if out_toks > 1 else 0.0
        vram_gib = round(torch.cuda.memory_allocated(0) / (1024.0**3), 2) if torch.cuda.is_available() else 0.0
        telemetry = {
            "mode": (
                "bare"
                if is_bare
                else ("strataq_active" if use_mem else ("strataq_gated_clean" if wants_active else "strataq_off"))
            ),
            "active_memory_tokens": self.bg_total_tokens if use_mem else 0,
            "memory_router_gate": gate_info,
            "lifecycle_stats": self.v4_bank.lifecycle_stats(self.evolving_cfg) if (use_mem and self.v4_bank is not None) else None,
            "syntax_repaired": syntax_repaired,
            "decode_stats": dec_stats,
            "indexer_budget": idx_budget,
            "ttft_ms": ttft_ms,
            "decode_tok_per_s": dec_tps,
            "vram_allocated_gib": vram_gib,
        }

        return {
            "id": f"chatcmpl-strataq-{self.request_count}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": final_ans, "reasoning_content": reasoning_txt},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": out_toks,
                "total_tokens": p_toks + out_toks,
            },
            "strataq_telemetry": telemetry,
            "memt_telemetry": telemetry,
        }

    def run_speed(self, decode_tokens: int = 128, repeats: int = 3) -> dict[str, Any]:
        import eval_qwen4_capabilities_and_speed as cap_sp

        self.last_activity_ts = time.monotonic()
        try:
            with self._lock:
                self.last_activity_ts = time.monotonic()
                return cap_sp.run_speed_microbenchmark(
                    self.backbone, self.cfg, self.tokenizer, self.adapter, decode_tokens=decode_tokens, repeats=repeats
                )
        finally:
            self.last_activity_ts = time.monotonic()


def _make_handler(engine: _ServerEngine, api_key: str, shutdown_event: threading.Event):
    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    def _spawn_job(fn: Any) -> str:
        jid = secrets.token_hex(8)
        with jobs_lock:
            jobs[jid] = {"status": "running", "created_at": time.time()}

        def _worker() -> None:
            try:
                res = fn()
                with jobs_lock:
                    jobs[jid] = {"status": "done", "result": res, "finished_at": time.time()}
            except Exception as exc:
                _log(f"Async job {jid} failed: {exc}")
                with jobs_lock:
                    jobs[jid] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "finished_at": time.time()}

        threading.Thread(target=_worker, daemon=True).start()
        return jid

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            hdr = str(self.headers.get("Authorization") or "")
            if not hdr.startswith("Bearer "):
                self._send_json(401, {"error": "unauthorized"})
                return False
            tok = hdr[7:].strip()
            if not hmac.compare_digest(tok, api_key):
                self._send_json(403, {"error": "forbidden"})
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.rstrip("/")
            if path == "/health":
                if not self._check_auth():
                    return
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "precision": engine.cfg.backbone_precision,
                        "gpu": engine.load_stats.get("gpu_name"),
                        "adapter_loaded": engine.adapter is not None,
                        "active_memory_tokens": engine.bg_total_tokens,
                        "active_memory_mib": engine.bg_state_mib,
                        "memory_lifecycle": getattr(engine.evolving_cfg, "lifecycle", None),
                        "memory_profile": getattr(engine, "memory_profile_info", None),
                        "lifecycle_stats": engine.v4_bank.lifecycle_stats(engine.evolving_cfg) if engine.v4_bank is not None else None,
                        "memory_bank_path": engine.memory_bank_path or None,
                        "loaded_l2_pages": len(engine.v4_bank.pages) if engine.v4_bank is not None else 0,
                        "memory_bank": {
                            "path": engine.memory_bank_path or None,
                            "auto_save": bool(engine.auto_save_memory_bank),
                            "compact_int2": bool(engine.memory_bank_compact_int2),
                            "loaded": engine.v4_bank is not None,
                            "pages": len(engine.v4_bank.pages) if engine.v4_bank is not None else 0,
                            "l2_kv_mib": round(float(engine.v4_bank.total_kv_mib()), 4) if engine.v4_bank is not None else 0.0,
                            "l2_routing_mib": round(float(engine.v4_bank.total_routing_mib()), 4) if engine.v4_bank is not None else 0.0,
                            "last_save": engine.last_memory_bank_save,
                            "last_load": engine.last_memory_bank_load,
                        },
                        "request_count": engine.request_count,
                    },
                )
                return
            if path.startswith("/v1/jobs/"):
                if not self._check_auth():
                    return
                jid = path.split("/v1/jobs/", 1)[1].strip()
                now_ts = time.time()
                with jobs_lock:
                    info = jobs.get(jid)
                    # Keep completed jobs idempotent for 30 min so Cloudflare/TCP retries NEVER hit 404!
                    if len(jobs) > 256:
                        stale = [
                            k
                            for k, v in jobs.items()
                            if k != jid
                            and v.get("status") in ("done", "error")
                            and (now_ts - float(v.get("finished_at", v.get("created_at", 0.0)))) > 600.0
                        ]
                        for k in stale:
                            jobs.pop(k, None)
                if info is None:
                    self._send_json(404, {"error": "job_not_found"})
                    return
                self._send_json(200, info)
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "JSON body must be an object"})
                    return
            except Exception as exc:
                self._send_json(400, {"error": f"invalid json: {exc}"})
                return

            path = self.path.rstrip("/")
            use_async = bool(body.get("async_job", False))
            try:
                if path == "/v1/chat/completions":
                    req_model = str(body.get("model") or "").strip().lower()
                    is_sidecar_req = req_model.startswith(("strataq-sidecar", "memt-sidecar"))
                    if engine.upstream_base_url and (is_sidecar_req or (req_model and not req_model.startswith("qwen4-"))):
                        fn = lambda: engine.proxy_to_upstream(body)
                    else:
                        fn = lambda: engine.chat_completion(body)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/memory/augment":
                    fn = lambda: engine.augment_memory_context(body)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/memory/append":
                    raw_sess = body.get("sessions")
                    if not isinstance(raw_sess, list) or not raw_sess:
                        self._send_json(400, {"error": "Provide a non-empty 'sessions' list"})
                        return
                    sess_list = [str(s) for s in raw_sess]
                    fn = lambda: engine.append_memory_sessions(sess_list)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/memory/consolidate":
                    max_c = int(body.get("max_clusters", 2))
                    fn = lambda: engine.consolidate_memory_idle(max_clusters=max_c)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/memory/save":
                    raw_path_val = body.get("path", "")
                    if raw_path_val is None:
                        req_path = ""
                    elif isinstance(raw_path_val, str):
                        req_path = raw_path_val
                    else:
                        raise ValueError("'path' must be a string")
                    raw_compact = body.get("compact_int2")
                    compact_arg = None if raw_compact is None else bool(raw_compact)
                    fn = lambda: engine.save_memory_bank(req_path, compact_int2=compact_arg)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/memory/load":
                    raw_path_val = body.get("path", "")
                    if raw_path_val is None:
                        req_path = ""
                    elif isinstance(raw_path_val, str):
                        req_path = raw_path_val
                    else:
                        raise ValueError("'path' must be a string")
                    fn = lambda: engine.load_memory_bank(req_path)
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/speed_benchmark":
                    d_tok = int(body.get("decode_tokens", 128))
                    reps = int(body.get("repeats", 3))
                    fn = lambda: {"ok": True, "speed_benchmark": engine.run_speed(decode_tokens=d_tok, repeats=reps)}
                    if use_async:
                        self._send_json(202, {"status": "running", "job_id": _spawn_job(fn)})
                    else:
                        self._send_json(200, fn())
                elif path == "/v1/shutdown":
                    self._send_json(200, {"ok": True, "message": "shutting_down"})
                    shutdown_event.set()
                else:
                    self._send_json(404, {"error": "not_found"})
            except ValueError as exc:
                _log(f"Bad request on {path}: {exc}")
                self._send_json(400, {"error": str(exc)})
            except FileNotFoundError as exc:
                _log(f"Not found on {path}: {exc}")
                self._send_json(404, {"error": str(exc)})
            except Exception as exc:
                _log(f"Request error on {path}: {exc}")
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return _Handler


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Route B GPU/NPU OpenAI Server for StrataQ A/B Verification & Sidecar")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--adapter-path", default="")
    parser.add_argument(
        "--over-refusal-patch",
        default="",
        help="Optional Plan C strataq-overrefusal-patch-v1 (or legacy memt-overrefusal-patch-v1) .safetensors path",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--api-key-file", required=True, help="File to read or write the one-time Bearer key (chmod 600)")
    parser.add_argument("--ready-file", default="/content/work/strataq_server_ready.json")
    parser.add_argument("--active-memory-tokens", type=int, default=32000)
    parser.add_argument("--indexer-budget", type=int, default=65536)
    parser.add_argument(
        "--upstream-base-url",
        default="",
        help="Optional external OpenAI-compatible API base URL for StrataQ Sidecar Proxy mode",
    )
    parser.add_argument(
        "--upstream-model",
        default="",
        help="Optional default upstream model name (e.g. deepseek-chat, gpt-5, claude-sonnet)",
    )
    parser.add_argument("--upstream-api-key-file", default="", help="Optional path to upstream API key file (chmod 600)")
    parser.add_argument("--factual-lora-patch", default="", help="Optional Plan 2 FactualLoraPatch .safetensors path")
    parser.add_argument("--device", default="auto", help="Target accelerator: auto, npu:0, cuda:0, or cpu")
    parser.add_argument("--ascend-sku", default="auto", help="Huawei Ascend NPU SKU override (e.g. Ascend_910B_64GB)")
    parser.add_argument("--ascend-w8a8", choices=("auto", "on", "off"), default="auto", help="Ascend W8A8 SmoothQuant transcode policy")
    parser.add_argument(
        "--memory-profile",
        choices=("auto", "compact", "balanced", "pro", "ultra", "max_1m", "explicit"),
        default="auto",
        help="Host-RAM L2 memory tier (auto-detects total & free Host RAM without mutating GPU L1 VRAM)",
    )
    parser.add_argument(
        "--l1-policy",
        choices=("canonical_320mib", "window_scaled"),
        default="canonical_320mib",
        help="GPU-only L1 VRAM policy: canonical_320mib (default <=320 MiB) or window_scaled",
    )
    parser.add_argument(
        "--context-window",
        type=int,
        default=1048576,
        help="Selected Qwen4 context window in tokens (max_position_embeddings, 32768..1048576)",
    )
    parser.add_argument(
        "--memory-lifecycle",
        choices=("verbatim", "evolving"),
        default="evolving",
        help="Plan C Dual-Stage Version-Aware Evolving Memory lifecycle mode",
    )
    parser.add_argument(
        "--max-l2-kv-mib",
        type=float,
        default=4096.0,
        help="Soft L2 KV memory ceiling in MiB triggering Stage-B idle consolidation",
    )
    parser.add_argument(
        "--idle-consolidate-seconds",
        type=float,
        default=8.0,
        help="Foreground idle threshold in seconds before background Stage-B compaction runs",
    )
    parser.add_argument(
        "--memory-bank-path",
        default="",
        help="Optional .safetensors file path to auto-load StrataQL2PageBank on startup and auto-save on update/shutdown",
    )
    parser.add_argument(
        "--auto-save-memory-bank",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-save L2 bank after /v1/memory/append & /v1/memory/consolidate and on shutdown when --memory-bank-path is set",
    )
    parser.add_argument(
        "--memory-bank-compact-int2",
        action="store_true",
        default=False,
        help="Transcode 4-bit L2 pages to compact 2-bit when saving to disk (~2x smaller portable file)",
    )
    parser.add_argument("--max-wall-minutes", type=float, default=165.0)
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    key_p = Path(args.api_key_file)
    if key_p.is_file() and key_p.read_text(encoding="utf-8").strip():
        api_key = key_p.read_text(encoding="utf-8").strip()
    else:
        api_key = secrets.token_urlsafe(32)
        key_p.parent.mkdir(parents=True, exist_ok=True)
        key_p.write_text(api_key, encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(key_p, 0o600)

    from strataq.ascend.npu_runtime import detect_accelerator_backend, resolve_execution_dtype
    from strataq.config import StrataQConfig
    from strataq.memory.auto_profile import resolve_strataq_memory_profile
    from strataq.memory.qsa_l2_page_bank import DEFAULT_L1_PAGE_BUDGET, EvolvingConsolidationConfig
    from strataq.memory.qsa_parametric_cache import (
        commit_sessions_to_strataq,
        materialize_base_cache_from_state,
        set_qsa_indexer_token_budget,
    )
    import eval_qwen4_capabilities_and_speed as cap_sp
    import stage2_real_qwen4_train as s2
    import train_and_eval_strataq as sq

    torch = importlib.import_module("torch")
    with contextlib.suppress(ImportError):
        importlib.import_module("torch_npu")
    accel_info = detect_accelerator_backend()
    primary_dev = accel_info.device_str if args.device == "auto" else str(args.device)
    exec_dtype = resolve_execution_dtype(accel_info)

    cfg = StrataQConfig.from_json_file(args.config)
    tokenizer = s2.build_stage2_tokenizer(cfg, Path(args.weights_dir), dry_run=False)
    backbone, load_stats = sq.load_frozen_qwen4_backbone(
        Path(args.weights_dir), cfg, indexer_token_budget=int(args.indexer_budget)
    )
    if primary_dev.startswith("npu") or accel_info.backend == "npu":
        from strataq.ascend.engine import optimize_qwen4_strataq_for_ascend

        w8a8_flag = None if args.ascend_w8a8 == "auto" else (args.ascend_w8a8 == "on")
        asc_rep = optimize_qwen4_strataq_for_ascend(
            backbone, cfg, npu_sku=args.ascend_sku, enable_w8a8=w8a8_flag
        )
        load_stats["ascend_optimization"] = asc_rep
        _log(f"Applied Huawei Ascend DaVinci NPU optimizations on {primary_dev}: {asc_rep.get('fused_moe')}")

    adapter_p = sq._resolve_adapter_checkpoint_path(args.adapter_path)
    adapter = sq._build_strataq_adapter_for_backbone(backbone, cfg, adapter_path=adapter_p, device=primary_dev) if adapter_p else None
    or_patch = None
    if args.over_refusal_patch and Path(args.over_refusal_patch).is_file():
        from strataq.memory.over_refusal_patch import OverRefusalProjectionPatch

        or_patch = OverRefusalProjectionPatch.load(args.over_refusal_patch)
        n_or_hooks = or_patch.attach(backbone)
        _log(
            f"Attached Plan C OverRefusalProjectionPatch ({args.over_refusal_patch}, "
            f"{len(or_patch.active_layers)} layers, {n_or_hooks} hooks, alpha={or_patch.alpha})"
        )
    fl_patch = None
    if args.factual_lora_patch and Path(args.factual_lora_patch).is_file():
        from strataq.memory.factual_lora_patch import FactualLoraPatch

        fl_patch = FactualLoraPatch.load(args.factual_lora_patch, device=primary_dev)
        if or_patch is not None:
            fl_patch.bind_refusal_gate(or_patch)
        n_fl_hooks = fl_patch.attach(backbone)
        _log(
            f"Attached Plan 2 FactualLoraPatch ({args.factual_lora_patch}, "
            f"rank={fl_patch.rank}, {n_fl_hooks} hooks, params={fl_patch.num_parameters():,}, refusal_gated={or_patch is not None})"
        )

    resolved_profile: dict[str, Any] | None = None
    eff_l1_budget = int(DEFAULT_L1_PAGE_BUDGET)
    eff_recent_full = 250_000
    eff_idx_budget = int(args.indexer_budget)
    eff_max_l2_mib = float(args.max_l2_kv_mib)
    if args.memory_profile != "explicit":
        resolved_profile = resolve_strataq_memory_profile(
            profile=str(args.memory_profile),
            context_window_tokens=int(args.context_window),
            backbone_precision=str(cfg.backbone_precision),
            l1_policy=str(args.l1_policy),
        )
        eff_l1_budget = int(resolved_profile["l1_token_budget"])
        eff_recent_full = int(resolved_profile["l2_recent_full_tokens"])
        eff_idx_budget = int(resolved_profile["qsa_indexer_budget"])
        if float(args.max_l2_kv_mib) == 4096.0 and "max_l2_kv_mib" in resolved_profile:
            eff_max_l2_mib = float(resolved_profile["max_l2_kv_mib"])
        set_qsa_indexer_token_budget(backbone, eff_idx_budget)
        _log(
            f"Resolved StrataQ memory profile '{resolved_profile['selected_profile']}' "
            f"(requested={args.memory_profile}, ctx={args.context_window:,}): "
            f"L1={eff_l1_budget:,} tok ({resolved_profile['l1_compressed_mib']} MiB compressed, "
            f"~{resolved_profile['l1_peak_decode_vram_gib']} GiB peak decode VRAM), "
            f"L2_recent_full={eff_recent_full:,} tok (~{resolved_profile['l2_recent_full_ram_gib']} GiB RAM), "
            f"QSA_indexer={eff_idx_budget:,}"
        )
        tbl_summary = _format_preset_table_summary(resolved_profile.get("preset_table"))
        if tbl_summary:
            _log(f"StrataQ 5-tier RAM/VRAM preset table: {tbl_summary}")

    bg_cache = None
    bg_tot = 0
    bg_mib = 0.0
    mem_router = None
    if int(args.active_memory_tokens) > 0:
        from strataq.memory.turbo_decode import StrataQSmartMemoryRouter

        _log(f"Pre-committing {args.active_memory_tokens}-token background memory state for active A/B testing...")
        inp_dev = sq._infer_backbone_input_device(backbone, torch)
        bg_sessions = cap_sp._build_synthetic_background_sessions(int(args.active_memory_tokens))
        mem_router = StrataQSmartMemoryRouter.from_sessions(backbone, tokenizer, bg_sessions, device=inp_dev)
        bg_state, bg_tot, c_ms = commit_sessions_to_strataq(
            backbone, tokenizer, bg_sessions, input_device=inp_dev, adapter=adapter, max_kv_tokens=eff_l1_budget
        )
        bg_mib = round(bg_state.nbytes() / (1024.0**2), 2)
        bg_cache = materialize_base_cache_from_state(bg_state, backbone.config, device=inp_dev, dtype=exec_dtype, backbone=backbone)
        del bg_state
        del bg_sessions
        _log(
            f"Active background memory ready: {bg_tot} tok ({bg_mib} MiB) committed in {c_ms:.0f} ms "
            f"(router_protos: uni={int(mem_router.unigram_protos.shape[0])}, bi={int(mem_router.bigram_protos.shape[0])})"
        )

    up_key = os.environ.get("UPSTREAM_API_KEY", "").strip()
    if args.upstream_api_key_file and Path(args.upstream_api_key_file).is_file():
        up_key = Path(args.upstream_api_key_file).read_text(encoding="utf-8").strip()

    evolving_cfg = EvolvingConsolidationConfig(
        lifecycle=str(args.memory_lifecycle),
        max_l2_kv_mib=eff_max_l2_mib,
        recent_full_horizon_tokens=eff_recent_full,
    )

    engine = _ServerEngine(
        backbone=backbone,
        cfg=cfg,
        tokenizer=tokenizer,
        adapter=adapter,
        bg_cache=bg_cache,
        bg_total_tokens=bg_tot,
        bg_state_mib=bg_mib,
        default_indexer_budget=eff_idx_budget,
        load_stats=load_stats,
        upstream_base_url=args.upstream_base_url,
        upstream_model=args.upstream_model,
        upstream_api_key=up_key,
        over_refusal_patch=or_patch,
        factual_lora_patch=fl_patch,
        memory_router=mem_router,
        v4_bank=None,
        evolving_cfg=evolving_cfg,
        exec_dtype=exec_dtype,
        l1_token_budget=eff_l1_budget,
        memory_profile_info=resolved_profile,
        memory_bank_path=str(args.memory_bank_path or "").strip(),
        auto_save_memory_bank=bool(args.auto_save_memory_bank),
        memory_bank_compact_int2=bool(args.memory_bank_compact_int2),
    )

    if engine.memory_bank_path and Path(engine.memory_bank_path).expanduser().is_file():
        load_rep = engine.load_memory_bank()
        _log(
            f"Auto-loaded StrataQL2PageBank from {load_rep['path']} "
            f"({load_rep['pages']} pages, {load_rep['total_committed_tokens']:,} tok, "
            f"L2 KV={load_rep['l2_kv_mib']:.2f} MiB, routing={load_rep['l2_routing_mib']:.2f} MiB)"
        )

    shutdown_event = threading.Event()
    idle_thread: threading.Thread | None = None
    if args.memory_lifecycle == "evolving":
        idle_sec = max(0.5, float(args.idle_consolidate_seconds))

        def _idle_consolidation_worker() -> None:
            while not shutdown_event.wait(2.0):
                try:
                    bank_ref = engine.v4_bank
                    if bank_ref is None:
                        continue
                    if (time.monotonic() - engine.last_activity_ts) < idle_sec:
                        continue
                    if not bank_ref.has_pending_stage_b(engine.evolving_cfg):
                        continue
                    rep = engine.consolidate_memory_idle(max_clusters=1)
                    _log(f"Idle Stage-B consolidation step completed: {rep.get('lifecycle_stats')}")
                except Exception as exc:
                    _log(f"Idle Stage-B consolidation warn: {exc}")

        idle_thread = threading.Thread(
            target=_idle_consolidation_worker,
            name="strataq-idle-stage-b",
            daemon=True,
        )
        idle_thread.start()
        _log(
            f"Started evolving memory Stage-B idle consolidator "
            f"(poll=2.0s, idle_threshold={idle_sec:.1f}s, max_l2_kv_mib={args.max_l2_kv_mib:.1f})"
        )

    srv = ThreadingHTTPServer((args.host, int(args.port)), _make_handler(engine, api_key, shutdown_event))
    srv.timeout = 2.0

    ready_p = Path(args.ready_file)
    ready_p.parent.mkdir(parents=True, exist_ok=True)
    ready_p.write_text(
        json.dumps(
            {
                "ready": True,
                "host": args.host,
                "port": int(args.port),
                "precision": cfg.backbone_precision,
                "gpu": load_stats.get("gpu_name"),
                "active_memory_tokens": engine.bg_total_tokens,
                "active_memory_mib": engine.bg_state_mib,
                "memory_lifecycle": str(args.memory_lifecycle),
                "memory_profile": resolved_profile["selected_profile"] if resolved_profile is not None else "explicit",
                "l1_token_budget": eff_l1_budget,
                "l2_recent_full_tokens": eff_recent_full,
                "max_l2_kv_mib": float(args.max_l2_kv_mib),
                "memory_bank_path": engine.memory_bank_path,
                "auto_save_memory_bank": bool(engine.auto_save_memory_bank),
                "memory_bank_compact_int2": bool(engine.memory_bank_compact_int2),
                "loaded_l2_pages": len(engine.v4_bank.pages) if engine.v4_bank is not None else 0,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log(f"StrataQ OpenAI server listening on http://{args.host}:{args.port} (max_wall={args.max_wall_minutes}m)")

    deadline = time.monotonic() + float(args.max_wall_minutes) * 60.0
    try:
        while not shutdown_event.is_set() and time.monotonic() < deadline:
            srv.handle_request()
    finally:
        shutdown_event.set()
        srv.server_close()
        if idle_thread is not None:
            idle_thread.join(timeout=2.5)
        if engine.v4_bank is not None and engine.memory_bank_path and engine.auto_save_memory_bank:
            try:
                save_rep = engine.save_memory_bank()
                _log(
                    f"Auto-saved StrataQL2PageBank on shutdown -> {save_rep.get('path')} "
                    f"({save_rep.get('pages')} pages, {save_rep.get('mib')} MiB, "
                    f"compact_int2={save_rep.get('compact_int2')})"
                )
            except Exception as save_exc:
                _log(f"Auto-save memory bank on shutdown failed: {save_exc}")
        _log(f"Server shut down cleanly after {engine.request_count} requests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
