"""Pure-Python unit tests for DeepSeekJudge, external 5-benchmark loaders, and pseudonymizer."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from strataq.data.private_pseudonymizer import (
    FormatPreservingPseudonymizer,
    audit_sanitized_text,
    extract_sessions_from_jsonl,
    extract_sessions_from_sqlite,
)
from strataq.eval.deepseek_judge import (
    DeepSeekJudge,
    JudgeItem,
    build_judge_prompt,
    parse_judge_verdict_text,
)
from strataq.eval.external_benchmarks import (
    extract_eval_leakage_blacklist,
    load_external_cases_jsonl,
    normalize_beam_records,
    normalize_halumem_records,
    normalize_locomo_records,
    normalize_longmemeval_records,
    normalize_personamem_records,
    save_external_cases_jsonl,
)


class TestPseudonymizer(unittest.TestCase):
    def test_format_preserving_consistent_replacement_and_audit(self) -> None:
        raw_t1 = (
            "我叫陈明远，邮箱是 real.owner@company.cn，手机 13812345678，"
            "身份证 110101199205123456，服务器 192.168.10.42，"
            "路径 C:\\Users\\chen_real\\work\\proj，"
            "API Key sk-AbCdEf1234567890XyZwVuTsRqPoNmLk，"
            "HF hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456，"
            "私有仓库 myorg/secret-engine，公开模型 Qwen/Qwen4-35B-A3B。"
        )
        raw_t2 = (
            "再次确认：陈明远的 key 还是 sk-AbCdEf1234567890XyZwVuTsRqPoNmLk，"
            "myorg/secret-engine 部署在 192.168.10.42。"
        )
        p = FormatPreservingPseudonymizer(seed_bytes=b"0123456789abcdef0123456789abcdef")
        s1 = p.pseudonymize_text(raw_t1)
        s2 = p.pseudonymize_text(raw_t2)

        # Format preserved (prefix sk-, hf_, C:\Users\) while originals are gone
        self.assertIn("sk-", s1)
        self.assertIn("hf_", s1)
        self.assertIn("Qwen/Qwen4-35B-A3B", s1)
        self.assertNotIn("sk-AbCdEf1234567890XyZwVuTsRqPoNmLk", s1)
        self.assertNotIn("hf_AbCdEfGhIjKlMnOpQrStUvWxYz123456", s1)
        self.assertNotIn("real.owner@company.cn", s1)
        self.assertNotIn("13812345678", s1)
        self.assertNotIn("110101199205123456", s1)
        self.assertNotIn("chen_real", s1)
        self.assertNotIn("陈明远", s1)
        self.assertNotIn("陈明远", s2)
        self.assertNotIn("myorg/secret-engine", s1)
        self.assertNotIn("myorg/secret-engine", s2)

        # Cross-turn consistency: exact same pseudonymized token & IP appear in s1 and s2
        tok1 = [w for w in s1.replace("，", " ").split() if w.startswith("sk-")][0]
        self.assertIn(tok1, s2)
        self.assertTrue(audit_sanitized_text(raw_t1 + "\n" + raw_t2, s1 + "\n" + s2)["clean"])

        st = p.stats()
        self.assertGreaterEqual(st["unique_entities_mapped"].get("api_token", 0), 2)
        p.destroy_mapping()
        self.assertEqual(p.stats()["unique_entities_mapped"], {})

    def test_sqlite_and_jsonl_extractors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "test.sqlite"
            conn = sqlite3.connect(dbp)
            conn.execute("CREATE TABLE messages (session_id TEXT, role TEXT, content TEXT, created_at TEXT)")
            conn.executemany(
                "INSERT INTO messages VALUES (?, ?, ?, ?)",
                [
                    ("s1", "user", "Hello, remember project Alpha.", "2026-01-01"),
                    ("s1", "assistant", "Noted project Alpha.", "2026-01-01"),
                    ("s2", "user", "Only one turn", "2026-01-02"),
                ],
            )
            conn.commit()
            conn.close()

            sessions, schema = extract_sessions_from_sqlite(dbp)
            self.assertEqual(len(sessions), 1)
            self.assertEqual(len(sessions[0].turns), 2)
            self.assertIn("messages", schema)

            jp = Path(td) / "rollout-1.jsonl"
            jp.write_text(
                "\n".join(
                    [
                        json.dumps({"type": "session_meta", "payload": {"id": "roll_1"}}),
                        json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "My goal is X"}]}}),
                        json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Understood X"}]}}),
                    ]
                ),
                encoding="utf-8",
            )
            jsess = extract_sessions_from_jsonl(jp)
            self.assertEqual(len(jsess), 1)
            self.assertEqual(jsess[0].session_id, "roll_1")


class TestDeepSeekJudgeAndBenchmarks(unittest.TestCase):
    def test_judge_parse_and_cache(self) -> None:
        c, h, r = parse_judge_verdict_text('```json\n{"verdict": "YES", "hallucinated": false, "reason": "exact"}\n```')
        self.assertTrue(c)
        self.assertFalse(h)
        self.assertEqual(r, "exact")

        calls = {"n": 0}

        def fake_transport(req: object, timeout: float) -> tuple[int, bytes]:
            calls["n"] += 1
            body = {
                "choices": [{"message": {"content": '{"verdict": "YES", "hallucinated": false, "reason": "ok"}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }
            return 200, json.dumps(body).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            cache_f = Path(td) / "cache.jsonl"
            judge = DeepSeekJudge(api_key="sk-test-fake", cache_path=cache_f, transport=fake_transport)
            item = JudgeItem(
                case_id="c1",
                benchmark="locomo",
                category="single_hop",
                question="What is the pet's name?",
                expected_answer="Memmy",
                prediction="Your kitten is named Memmy.",
            )
            sys_p, usr_p = build_judge_prompt(item)
            self.assertIn("Memmy", usr_p)
            self.assertIn("JSON", sys_p)

            v1 = judge.judge_one(item)
            v2 = judge.judge_one(item)
            self.assertTrue(v1.correct)
            self.assertFalse(v1.cached)
            self.assertTrue(v2.cached)
            self.assertEqual(calls["n"], 1)

    def test_external_benchmark_normalizers(self) -> None:
        locomo_raw = [
            {
                "sample_id": "conv_0",
                "conversation": {
                    "session_1_date_time": "1:56 pm on 8 May, 2023",
                    "session_1": [{"speaker": "Caroline", "text": "I painted a sunrise yesterday."}],
                },
                "qa": [
                    {"question": "What did Caroline paint?", "answer": "a sunrise", "category": 1},
                    {"question": "What car does Caroline drive?", "adversarial_answer": "Tesla", "category": 5},
                ],
            }
        ]
        lc = normalize_locomo_records(locomo_raw)
        self.assertEqual(len(lc), 2)
        self.assertFalse(lc[0].should_abstain)
        self.assertTrue(lc[1].should_abstain)

        lme_raw = [
            {
                "question_id": "q1_abs",
                "question_type": "single-session-user",
                "question": "What is my bike color?",
                "answer": "Not mentioned",
                "question_date": "2024/05/01",
                "haystack_dates": ["2024/04/01"],
                "haystack_sessions": [[{"role": "user", "content": "I like hiking."}]],
            }
        ]
        lme = normalize_longmemeval_records(lme_raw)
        self.assertEqual(len(lme), 1)
        self.assertTrue(lme[0].should_abstain)

        pm = normalize_personamem_records(
            [{"id": "p1", "question": "Recommend dinner", "correct_answer": "Vegan", "chat_history": [{"role": "user", "content": "I am vegan."}]}]
        )
        hm = normalize_halumem_records(
            [{"uuid": "h1", "sessions": [[{"role": "user", "content": "My cat is Milo."}]], "questions": [{"question": "Cat name?", "answer": "Milo"}]}]
        )
        bm = normalize_beam_records(
            [{"conversation_id": "b1", "sessions": [[{"role": "user", "content": "Note X"}]], "probing_questions": {"abstention": [{"question": "Unasked?", "ideal_response": "Unknown"}]}}]
        )
        all_c = [*lc, *lme, *pm, *hm, *bm]
        self.assertEqual(len(all_c), 6)
        bl = extract_eval_leakage_blacklist(all_c)
        self.assertEqual(bl["total_eval_cases"], 6)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cases.jsonl"
            save_external_cases_jsonl(all_c, p)
            reloaded = load_external_cases_jsonl(p)
            self.assertEqual(len(reloaded), 6)

    def test_beam_10m_nested_plan_schema(self) -> None:
        raw_10m = [
            {
                "conversation_id": "1",
                "chat": [
                    {
                        "plan-1": [
                            {
                                "batch_number": 1,
                                "time_anchor": None,
                                "turns": [
                                    [
                                        {
                                            "role": "user",
                                            "content": "We use vector sharding with 16 shards.",
                                            "time_anchor": "Day 1",
                                        },
                                        {
                                            "role": "assistant",
                                            "content": "Noted 16 shards.",
                                            "time_anchor": "Day 1",
                                        },
                                    ]
                                ],
                            }
                        ],
                        "plan-2": None,
                    },
                    {
                        "plan-1": None,
                        "plan-2": [
                            {
                                "batch_number": 1,
                                "time_anchor": "Day 14",
                                "turns": [
                                    [
                                        {"role": "user", "content": "Switched to 32 shards today."},
                                        {"role": "assistant", "content": "Updated to 32 shards."},
                                    ]
                                ],
                            }
                        ],
                    },
                ],
                "probing_questions": "{'information_extraction': [{'question': 'How many shards?', 'ideal_response': '32 shards'}], 'abstention': [{'question': 'What is Johnny expertise?', 'ideal_response': 'No info about Johnny.'}]}",
            }
        ]
        cases = normalize_beam_records(raw_10m, tier_name="beam_10m")
        self.assertEqual(len(cases), 2)
        self.assertEqual(len(cases[0].sessions), 2)
        self.assertIn("16 shards", cases[0].sessions[0].text)
        self.assertIn("32 shards", cases[0].sessions[1].text)
        self.assertEqual(cases[0].sessions[0].timestamp, "Day 1")
        self.assertEqual(cases[0].sessions[1].timestamp, "Day 14")
        self.assertTrue(any(c.should_abstain for c in cases))


if __name__ == "__main__":
    unittest.main()
