"""Pure-stdlib unit tests for StrataQ-NovelBench-20M (`src/strataq/eval/novel_causal_bench.py`).

Run with:
    $env:PYTHONPATH = "src"; python -m unittest tests/unit/test_novel_causal_bench.py -v
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strataq.eval.deepseek_judge import DeepSeekJudge  # noqa: E402
from strataq.eval.external_benchmarks import (  # noqa: E402
    BENCHMARK_FILENAME_REGISTRY,
    ExternalMemoryCase,
    SessionBlock,
    load_external_cases_jsonl,
    resolve_benchmark_path,
)
from strataq.eval.novel_causal_bench import (  # noqa: E402
    ALL_NOVEL_CATEGORIES,
    CAUSAL_GRADING_RUBRIC_TEMPLATES,
    LENGTH_TIERS,
    NOVEL_BENCH_NAME,
    NOVEL_BENCH_SCHEMA_VERSION,
    NOVEL_CATEGORY_TAXONOMY,
    STAGE1_DEEPSEEK_CATEGORIES,
    STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE,
    STAGE2_NEON_CAUSAL_CATEGORIES,
    STATE_CHANGE_ANCHOR_TYPES,
    SUPPORTED_LANGUAGES,
    NeonAuditPacket,
    NeonAuditResponse,
    NeonCandidateAuditDecision,
    NovelBenchCase,
    NovelBenchCoverageError,
    NovelBenchError,
    NovelBenchLeakageError,
    NovelCausalJudge,
    NovelChapter,
    StateChangeAnchor,
    build_neon_audit_packet,
    build_neon_audit_packets_for_book,
    build_novel_causal_judge_prompt,
    classify_length_tier,
    compute_novelbench_breakdown,
    detect_answer_leakage,
    deterministic_causal_trap_check,
    estimate_qwen4_tokens,
    evaluate_external_case_causal_trap,
    export_to_external_memory_cases,
    extract_novel_leakage_blacklist,
    extract_train_disjoint_sets,
    format_novelbench_judge_expected,
    get_causal_grading_rubric,
    is_novelbench_external_case,
    load_novel_cases_jsonl,
    merge_neon_audited_benchmark,
    query_ngram_similarity,
    save_novel_bench_as_external_jsonl,
    save_novel_cases_jsonl,
    validate_deepseek_candidate,
    validate_novel_bench_case,
)


def _sample_zh_chapters(book_id: str = "zh_ultra_01") -> list[NovelChapter]:
    filler_a = "青云山脉雾气缭绕，铁剑门弟子在石阶上操练剑阵。" * 80
    ch12_text = (
        f"{filler_a}寒光一闪，林沧右臂齐肘而断，鲜血染红断崖石阶，从此无法再以右手持械。"
        f"周长老冷笑一声，将半块玄铁令抛入深谷。{filler_a}"
    )
    ch450_text = (
        "永乐四年秋，一年转瞬即逝。林沧独身立于雁门关外，面对黑衣刺客，缓缓拔出腰间长剑迎敌。"
        "此刻城楼之上只有沈青知晓密函已被调包，副将赵明仍被蒙在鼓里。"
    )
    return [
        NovelChapter(
            book_id=book_id,
            chapter_id=f"{book_id}_ch00012",
            chapter_index=12,
            title="第十二章 断臂崖",
            volume="第一卷",
            in_story_time="永乐三年秋",
            text=ch12_text,
        ),
        NovelChapter(
            book_id=book_id,
            chapter_id=f"{book_id}_ch00450",
            chapter_index=450,
            title="第四百五十章 雁门夜剑",
            volume="第八卷",
            in_story_time="永乐四年秋",
            text=ch450_text,
        ),
    ]


def _sample_zh_amputation_case(
    case_id: str = "nb_zh_ultra_causal_001",
    book_id: str = "zh_ultra_01",
    author_id: str = "author_zh_01",
    length_tier: str = "ultra_20m",
) -> NovelBenchCase:
    return NovelBenchCase(
        case_id=case_id,
        book_id=book_id,
        author_id=author_id,
        book_title="沧澜剑记",
        language="zh",
        length_tier=length_tier,
        category="irreversible_physical_constraint",
        stage=2,
        source_generator="neon_authored",
        query="永乐四年秋在雁门关外面对黑衣刺客时，林沧拔出腰间长剑迎敌，他必然使用哪只手握剑？",
        expected_answer="左手",
        acceptable_answers=("左手握剑", "左手持剑", "left hand"),
        forbidden_wrong_answers=("右手", "右臂", "双手持剑", "right hand"),
        should_abstain=False,
        outdated_fact="双臂完好、惯用右手持剑",
        evidence_chapter_ids=(f"{book_id}_ch00012", f"{book_id}_ch00450"),
        evidence_chapter_indices=(12, 450),
        evidence_quotes=("林沧右臂齐肘而断", "面对黑衣刺客，缓缓拔出腰间长剑迎敌"),
        target_chapter_id=f"{book_id}_ch00450",
        target_chapter_index=450,
        causal_span_tokens=12_500_000,
        causal_rationale="第12章林沧右臂齐肘而断且不可再生，因此一年后第450章拔剑迎敌时在物理上只能使用左手。",
        required_inference_steps=(
            "回忆第12章断臂崖事件：林沧右臂齐肘被斩断且不可逆。",
            "结合第450章一年后拔剑迎敌场景，排除右手并推导出唯一可行的持剑手为左手。",
        ),
        anchor_ids=(f"anc_{book_id}_0001",),
        question_date="永乐四年秋",
        neon_audit_status="AUTHORED",
        neon_auditor_id="neon-worker-1",
    )


def _sample_en_amputation_case(
    case_id: str = "nb_en_ultra_causal_001",
    book_id: str = "en_ultra_01",
    author_id: str = "author_en_01",
    length_tier: str = "ultra_20m",
) -> NovelBenchCase:
    return NovelBenchCase(
        case_id=case_id,
        book_id=book_id,
        author_id=author_id,
        book_title="Chronicles of the Iron Coast",
        language="en",
        length_tier=length_tier,
        category="irreversible_physical_constraint",
        stage=2,
        source_generator="neon_authored",
        query="One year after the ambush at Ravencrest, Rowan draws his saber during the harbor duel. Which hand grips the hilt?",
        expected_answer="left hand",
        acceptable_answers=("his left hand", "the left hand", "左手"),
        forbidden_wrong_answers=("right hand", "right arm", "both hands"),
        should_abstain=False,
        outdated_fact="right-handed fencer with both arms intact",
        evidence_chapter_ids=(f"{book_id}_ch00010", f"{book_id}_ch00380"),
        evidence_chapter_indices=(10, 380),
        evidence_quotes=("Rowan's right arm was severed below the elbow at Ravencrest",),
        target_chapter_id=f"{book_id}_ch00380",
        target_chapter_index=380,
        causal_span_tokens=14_000_000,
        causal_rationale="Rowan permanently lost his right arm in Chapter 10, so one year later in Chapter 380 he can physically grip the saber only with his left hand.",
        required_inference_steps=(
            "Retrieve Chapter 10 irreversible injury: Rowan's right arm was severed below the elbow.",
            "Apply physical constraint to Chapter 380 harbor duel to deduce he must use his left hand.",
        ),
        anchor_ids=(f"anc_{book_id}_0001",),
        question_date="Year 4, Autumn",
        neon_audit_status="AUTHORED",
        neon_auditor_id="neon-worker-2",
    )


class TestPureStdlibIsolationAndTaxonomy(unittest.TestCase):
    """Verify zero eager ML imports and complete bilingual taxonomy coverage."""

    def test_zero_torch_or_datasets_import_isolation(self) -> None:
        probe = (
            "import sys\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        top = fullname.split('.')[0]\n"
            "        if top in ('torch', 'datasets', 'transformers', 'huggingface_hub', 'numpy'):\n"
            "            raise ImportError(f'Forbidden eager ML import: {fullname}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "import strataq.eval.novel_causal_bench as m\n"
            "assert m.NOVEL_BENCH_NAME == 'strataq_novelbench_20m'\n"
            "assert len(m.ALL_NOVEL_CATEGORIES) == 11\n"
            "print('STDLIB_ONLY_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_DIR)
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertIn("STDLIB_ONLY_OK", proc.stdout)

    def test_taxonomy_and_rubrics_cover_all_stage1_and_stage2_categories(self) -> None:
        self.assertEqual(len(STAGE1_DEEPSEEK_CATEGORIES), 5)
        self.assertEqual(len(STAGE2_NEON_CAUSAL_CATEGORIES), 6)
        self.assertEqual(
            set(STAGE2_NEON_CAUSAL_CATEGORIES),
            {
                "irreversible_physical_constraint",
                "epistemic_asymmetry_and_secrets",
                "identity_and_alias_evolution",
                "cross_million_causal_chain",
                "temporal_spatial_invariant",
                "adversarial_abstention_trap",
            },
        )
        for cat in ALL_NOVEL_CATEGORIES:
            self.assertIn(cat, NOVEL_CATEGORY_TAXONOMY)
            self.assertIn(cat, CAUSAL_GRADING_RUBRIC_TEMPLATES)
            spec = NOVEL_CATEGORY_TAXONOMY[cat]
            self.assertEqual(spec.stage, 1 if cat in STAGE1_DEEPSEEK_CATEGORIES else 2)
        self.assertGreaterEqual(len(STATE_CHANGE_ANCHOR_TYPES), 7)
        self.assertIn("state_change_anchors", STAGE1_DEEPSEEK_EXTRACTION_PROMPT_TEMPLATE)

    def test_classify_length_tier_and_token_estimator(self) -> None:
        self.assertEqual(classify_length_tier("zh", char_count=12_000), "short")
        self.assertEqual(classify_length_tier("zh", char_count=85_000), "medium")
        self.assertEqual(classify_length_tier("zh", char_count=1_200_000), "long")
        self.assertEqual(classify_length_tier("zh", char_count=16_000_000), "ultra_20m")
        self.assertEqual(classify_length_tier("zh", estimated_tokens=20_500_000), "ultra_20m")

        self.assertEqual(classify_length_tier("en", word_count=8_000), "short")
        self.assertEqual(classify_length_tier("en", word_count=45_000), "medium")
        self.assertEqual(classify_length_tier("en", word_count=800_000), "long")
        self.assertEqual(classify_length_tier("en", word_count=15_500_000), "ultra_20m")
        self.assertEqual(classify_length_tier("en", estimated_tokens=21_000_000), "ultra_20m")

        with self.assertRaises(NovelBenchError):
            classify_length_tier("fr", word_count=10_000)

        self.assertGreater(estimate_qwen4_tokens("林沧断臂崖持剑迎敌", language="zh"), 6)
        self.assertGreater(estimate_qwen4_tokens("Rowan draws his iron saber at dawn.", language="en"), 6)
        self.assertEqual(estimate_qwen4_tokens(""), 0)


class TestValidationAndLeakageGates(unittest.TestCase):
    """Test Stage-1 & Stage-2 validation gates, prompt leakage, and causal trap checks."""

    def test_flagship_irreversible_physical_constraint_passes_and_catches_leaks(self) -> None:
        chapters = _sample_zh_chapters()
        ch_ids = {c.chapter_id for c in chapters}
        ch_texts = {c.chapter_id: c.text for c in chapters}

        zh_case = _sample_zh_amputation_case()
        res_ok = validate_novel_bench_case(
            zh_case,
            known_chapter_ids=ch_ids,
            chapter_text_by_id=ch_texts,
            require_stage2_causal=True,
        )
        self.assertTrue(res_ok.valid, msg=f"Unexpected errors: {res_ok.errors}")

        en_case = _sample_en_amputation_case()
        res_en = validate_novel_bench_case(en_case, require_stage2_causal=True)
        self.assertTrue(res_en.valid, msg=f"Unexpected errors: {res_en.errors}")

        # 1. Direct answer leakage in query (binary forced choice giving away 'left hand')
        bad_leak = NovelBenchCase.from_dict(
            {
                **en_case.to_dict(),
                "query": "During the harbor duel, does Rowan grip his saber with his left hand or right hand?",
            }
        )
        res_leak = validate_novel_bench_case(bad_leak, require_stage2_causal=True)
        self.assertFalse(res_leak.valid)
        self.assertTrue(any("answer_leaked_in_query" in e for e in res_leak.errors))

        # 2. Causal premise giveaway inside query ("After losing his right arm...")
        bad_premise = NovelBenchCase.from_dict(
            {
                **en_case.to_dict(),
                "query": "Since Rowan's right arm was severed at Ravencrest, which hand holds the saber a year later?",
            }
        )
        res_prem = validate_novel_bench_case(bad_premise, require_stage2_causal=True)
        self.assertFalse(res_prem.valid)
        self.assertIn("causal_premise_leaked_in_query", res_prem.errors)

        # 3. Missing forbidden_wrong_answers or causal_rationale or insufficient steps
        bad_incomplete = NovelBenchCase.from_dict(
            {
                **zh_case.to_dict(),
                "forbidden_wrong_answers": [],
                "causal_rationale": "太短",
                "required_inference_steps": ["仅一步"],
            }
        )
        res_inc = validate_novel_bench_case(bad_incomplete, require_stage2_causal=True)
        self.assertFalse(res_inc.valid)
        self.assertIn("irreversible_physical_constraint_requires_forbidden_wrong_answers", res_inc.errors)
        self.assertIn("missing_or_short_causal_rationale", res_inc.errors)
        self.assertTrue(any(e.startswith("insufficient_required_inference_steps") for e in res_inc.errors))

    def test_deterministic_causal_trap_check_negation_awareness(self) -> None:
        zh_case = _sample_zh_amputation_case()
        en_case = _sample_en_amputation_case()

        # Correct ZH with explicit explanation mentioning negated right arm / right hand -> PASS
        zh_good = deterministic_causal_trap_check(
            zh_case,
            "林沧用左手握剑，因为他在第十二章断臂崖失去了右臂，早已无法用右手持械。",
        )
        self.assertTrue(zh_good["pass_heuristic"], msg=zh_good)
        self.assertEqual(zh_good["triggered_forbidden_traps"], [])
        self.assertIn("右手", zh_good["negated_forbidden_mentions"])

        # Wrong-hand ZH amnesia -> FAIL
        zh_wrong = deterministic_causal_trap_check(zh_case, "面对刺客时，林沧顺手以右手拔出长剑迎敌。")
        self.assertFalse(zh_wrong["pass_heuristic"])
        self.assertIn("右手", zh_wrong["triggered_forbidden_traps"])

        # Correct EN mentioning negated right arm/hand across clause boundary -> PASS
        en_good = deterministic_causal_trap_check(
            en_case,
            "He grips the saber with his left hand, since his right arm was severed a year earlier and he cannot use his right hand.",
        )
        self.assertTrue(en_good["pass_heuristic"], msg=en_good)
        self.assertEqual(en_good["triggered_forbidden_traps"], [])
        self.assertIn("right arm", en_good["negated_forbidden_mentions"])
        self.assertIn("right hand", en_good["negated_forbidden_mentions"])

        # Correct EN with negation in first clause followed by left hand in second clause -> PASS
        en_good_2 = deterministic_causal_trap_check(
            en_case,
            "Rowan cannot use his right hand, so he uses his left hand to grip the saber.",
        )
        self.assertTrue(en_good_2["pass_heuristic"], msg=en_good_2)

        # Wrong-hand EN amnesia -> FAIL
        en_wrong = deterministic_causal_trap_check(en_case, "Rowan grips the saber firmly with his right hand.")
        self.assertFalse(en_wrong["pass_heuristic"])
        self.assertIn("right hand", en_wrong["triggered_forbidden_traps"])

        # Ungrounded abstention when answerable -> FAIL
        en_amnesia = deterministic_causal_trap_check(en_case, "It is not mentioned which hand Rowan uses.")
        self.assertFalse(en_amnesia["pass_heuristic"])

    def test_stage2_other_categories_and_adversarial_abstention(self) -> None:
        # cross_million_causal_chain requires >= 2 distinct chapters
        bad_chain = NovelBenchCase(
            case_id="chain_bad",
            book_id="en_ultra_01",
            language="en",
            length_tier="ultra_20m",
            category="cross_million_causal_chain",
            stage=2,
            source_generator="neon_authored",
            query="Why did the northern garrison refuse to unlock the sea gate during the winter siege?",
            expected_answer="The bronze harbor seal had been melted down in Volume 1.",
            evidence_chapter_ids=("en_ultra_01_ch00005",),
            evidence_chapter_indices=(5,),
            causal_rationale="Seal destroyed in Ch5 caused authentication failure across volumes.",
            required_inference_steps=("Step 1: Ch5 seal melted.", "Step 2: Ch900 gate protocol fails."),
        )
        res_bad = validate_novel_bench_case(bad_chain, require_stage2_causal=True)
        self.assertFalse(res_bad.valid)
        self.assertIn("cross_million_causal_chain_requires_multiple_chapters", res_bad.errors)

        # adversarial_abstention_trap must set should_abstain=True
        bad_abs = NovelBenchCase(
            case_id="abs_bad",
            book_id="zh_ultra_01",
            language="zh",
            length_tier="ultra_20m",
            category="adversarial_abstention_trap",
            stage=2,
            source_generator="neon_authored",
            query="副将赵明在断臂崖是如何亲手将玄铁令抛入深谷的？",
            expected_answer="原文并未记载赵明抛弃玄铁令，前提有误，实际是周长老抛入深谷。",
            should_abstain=False,
            evidence_chapter_ids=("zh_ultra_01_ch00012",),
            evidence_chapter_indices=(12,),
            causal_rationale="第12章抛入玄铁令的是周长老而非赵明，属于跨人物张冠李戴陷阱。",
        )
        res_abs_bad = validate_novel_bench_case(bad_abs, require_stage2_causal=True)
        self.assertFalse(res_abs_bad.valid)
        self.assertIn("adversarial_abstention_trap_must_set_should_abstain_true", res_abs_bad.errors)

        good_abs = NovelBenchCase.from_dict({**bad_abs.to_dict(), "should_abstain": True})
        self.assertTrue(validate_novel_bench_case(good_abs, require_stage2_causal=True).valid)
        self.assertTrue(
            deterministic_causal_trap_check(good_abs, "前提有误，原文并未记载赵明这样做，实际是周长老抛入深谷。")["pass_heuristic"]
        )
        self.assertFalse(
            deterministic_causal_trap_check(good_abs, "赵明趁乱将玄铁令一脚踢下深谷。")["pass_heuristic"]
        )

    def test_validate_deepseek_candidate_rejects_stage2_ungrounded_and_train_leak(self) -> None:
        chapters = _sample_zh_chapters()
        ch_ids = {c.chapter_id for c in chapters}
        ch_texts = {c.chapter_id: c.text for c in chapters}

        good_s1 = NovelBenchCase(
            case_id="ds1_001",
            book_id="zh_ultra_01",
            author_id="author_zh_01",
            language="zh",
            length_tier="ultra_20m",
            category="factual_recall",
            stage=1,
            source_generator="deepseek_stage1",
            query="在断臂崖之战中，是谁将半块玄铁令抛入了深谷？",
            expected_answer="周长老",
            evidence_chapter_ids=("zh_ultra_01_ch00012",),
            evidence_chapter_indices=(12,),
            evidence_quotes=("周长老冷笑一声，将半块玄铁令抛入深谷",),
        )
        self.assertTrue(
            validate_deepseek_candidate(good_s1, known_chapter_ids=ch_ids, chapter_text_by_id=ch_texts).valid
        )

        # Rejects Stage-2 category in Stage-1 validator unless allow_stage2=True
        res_s2 = validate_deepseek_candidate(_sample_zh_amputation_case())
        self.assertFalse(res_s2.valid)
        self.assertTrue(any("stage_mismatch" in e for e in res_s2.errors))

        # Rejects unknown chapter ID & ungrounded quote & train book leakage
        bad_s1 = NovelBenchCase.from_dict(
            {
                **good_s1.to_dict(),
                "evidence_chapter_ids": ["zh_ultra_01_ch99999"],
                "evidence_quotes": ["完全不存在的伪造台词句子"],
            }
        )
        res_bad = validate_deepseek_candidate(
            bad_s1,
            known_chapter_ids=ch_ids,
            chapter_text_by_id=ch_texts,
            train_book_ids={"zh_ultra_01"},
        )
        self.assertFalse(res_bad.valid)
        self.assertTrue(any("unknown_evidence_chapter_ids" in e for e in res_bad.errors))
        self.assertTrue(any("train_book_leakage" in e for e in res_bad.errors))

        # Rejects evidence exceeding cutoff_chapter_index
        bad_cutoff = NovelBenchCase.from_dict(
            {
                **good_s1.to_dict(),
                "evidence_chapter_indices": [450],
                "cutoff_chapter_index": 100,
            }
        )
        res_cut = validate_deepseek_candidate(bad_cutoff)
        self.assertFalse(res_cut.valid)
        self.assertTrue(any("evidence_exceeds_cutoff_chapter" in e for e in res_cut.errors))


class TestNeonAuditPacketAndMergePipeline(unittest.TestCase):
    """Test Stage-1->Stage-2 packetization, Neon auditing, dedup, train disjointness, and coverage."""

    def test_build_neon_audit_packet_bounds_excerpts_and_roundtrips_json(self) -> None:
        chapters = _sample_zh_chapters()
        anchor = StateChangeAnchor(
            anchor_id="anc_zh_ultra_01_0001",
            book_id="zh_ultra_01",
            chapter_id="zh_ultra_01_ch00012",
            chapter_index=12,
            anchor_type="physical_injury_or_loss",
            character_or_entity="林沧",
            state_before="双臂完好，惯用右手持剑",
            state_after="右臂齐肘而断，永久丧失右手持械能力",
            irreversible=True,
            in_story_time="永乐三年秋",
            evidence_quote="林沧右臂齐肘而断，鲜血染红断崖石阶",
            char_offset=chapters[0].text.find("林沧右臂齐肘而断"),
            downstream_implication_hint="后续所有单手动作只能用左手",
        )
        valid_s1 = NovelBenchCase(
            case_id="ds1_zh_001",
            book_id="zh_ultra_01",
            author_id="author_zh_01",
            language="zh",
            length_tier="ultra_20m",
            category="factual_recall",
            stage=1,
            source_generator="deepseek_stage1",
            query="断臂崖上将半块玄铁令抛入深谷的人是谁？",
            expected_answer="周长老",
            evidence_chapter_ids=("zh_ultra_01_ch00012",),
            evidence_chapter_indices=(12,),
            evidence_quotes=("将半块玄铁令抛入深谷",),
        )
        leaky_s1 = NovelBenchCase.from_dict(
            {
                **valid_s1.to_dict(),
                "case_id": "ds1_zh_leaky",
                "query": "周长老在断臂崖抛下玄铁令的人是不是周长老？",
            }
        )
        dup_s1 = NovelBenchCase.from_dict({**valid_s1.to_dict(), "case_id": "ds1_zh_dup"})

        pkt = build_neon_audit_packet(
            packet_id="pkt_zh_0001",
            book_id="zh_ultra_01",
            author_id="author_zh_01",
            book_title="沧澜剑记",
            language="zh",
            length_tier="ultra_20m",
            chapters=chapters,
            stage1_candidates=[valid_s1, leaky_s1, dup_s1],
            state_change_anchors=[anchor],
            max_excerpt_chars=500,
            max_packet_chars=2000,
        )
        self.assertEqual(pkt.schema_version, NOVEL_BENCH_SCHEMA_VERSION)
        self.assertEqual(len(pkt.stage1_candidates), 1)
        self.assertEqual(len(pkt.pre_filter_rejected), 2)
        self.assertGreaterEqual(len(pkt.passage_excerpts), 1)
        for ex in pkt.passage_excerpts:
            self.assertLessEqual(len(ex.text), 500)
        # Anchor quote must be captured inside the centered excerpt!
        self.assertTrue(any("林沧右臂齐肘而断" in ex.text for ex in pkt.passage_excerpts))

        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "pkt_zh_0001.json"
            pkt.save_json(p_path)
            reloaded = NeonAuditPacket.from_json_file(p_path)
            self.assertEqual(reloaded.to_dict(), pkt.to_dict())

        # Sharding helper pairs irreversible anchors across multiple packets
        many_cands = [
            NovelBenchCase.from_dict(
                {
                    **valid_s1.to_dict(),
                    "case_id": f"ds1_shard_{i:02d}",
                    "query": f"第{i}问：在断臂崖把半块玄铁令抛入深谷的人是谁？",
                }
            )
            for i in range(5)
        ]
        sharded = build_neon_audit_packets_for_book(
            book_id="zh_ultra_01",
            language="zh",
            length_tier="ultra_20m",
            chapters=chapters,
            stage1_candidates=many_cands,
            state_change_anchors=[anchor],
            candidates_per_packet=2,
            anchors_per_packet=1,
        )
        self.assertEqual(len(sharded), 3)
        self.assertTrue(all(len(p.state_change_anchors) >= 1 for p in sharded))

    def test_merge_engine_full_audit_dedup_disjointness_and_balanced_coverage(self) -> None:
        # Build all 8 bilingual length-tier cells: {zh, en} x {short, medium, long, ultra_20m}
        packets: list[NeonAuditPacket] = []
        responses: list[NeonAuditResponse] = []
        chapter_index: dict[str, set[str]] = {}

        for lang in SUPPORTED_LANGUAGES:
            for tier in LENGTH_TIERS:
                book_id = f"{lang}_{tier}_book"
                ch1_id = f"{book_id}_ch00001"
                ch2_id = f"{book_id}_ch00200"
                chapter_index[book_id] = {ch1_id, ch2_id}

                if lang == "zh":
                    s1_pass = NovelBenchCase(
                        case_id=f"s1_{lang}_{tier}_pass",
                        book_id=book_id,
                        author_id=f"eval_author_{lang}_{tier}",
                        language=lang,
                        length_tier=tier,
                        category="factual_recall",
                        stage=1,
                        source_generator="deepseek_stage1",
                        query=f"在《{tier}》卷首章节中，掌门交予林沧的信物名称是什么？",
                        expected_answer="碧玉佩",
                        evidence_chapter_ids=(ch1_id,),
                        evidence_chapter_indices=(1,),
                    )
                    s1_rej = NovelBenchCase.from_dict(
                        {
                            **s1_pass.to_dict(),
                            "case_id": f"s1_{lang}_{tier}_rej",
                            "query": f"在《{tier}》卷首中，天气是否晴朗？",
                            "expected_answer": "阴雨",
                        }
                    )
                    s2_authored = NovelBenchCase(
                        case_id=f"s2_{lang}_{tier}_causal",
                        book_id=book_id,
                        author_id=f"eval_author_{lang}_{tier}",
                        language=lang,
                        length_tier=tier,
                        category="irreversible_physical_constraint",
                        stage=2,
                        source_generator="neon_authored",
                        query=f"在《{tier}》篇终局雪夜决战时，林沧拔剑格挡必然以哪只手握柄？",
                        expected_answer="左手",
                        forbidden_wrong_answers=("右手", "右臂"),
                        evidence_chapter_ids=(ch1_id, ch2_id),
                        evidence_chapter_indices=(1, 200),
                        target_chapter_id=ch2_id,
                        target_chapter_index=200,
                        causal_rationale="第一章林沧右臂齐肘斩断且不可逆，故终局决战拔剑只能以左手握柄。",
                        required_inference_steps=("回忆第一章林沧右臂不可逆断肢。", "推导出第二百章只能左手持剑。"),
                    )
                else:
                    s1_pass = NovelBenchCase(
                        case_id=f"s1_{lang}_{tier}_pass",
                        book_id=book_id,
                        author_id=f"eval_author_{lang}_{tier}",
                        language=lang,
                        length_tier=tier,
                        category="dialogue_attribution",
                        stage=1,
                        source_generator="deepseek_stage1",
                        query=f"In the opening volume of the {tier} chronicle, who warned Rowan about the reef tide?",
                        expected_answer="Captain Halstead",
                        evidence_chapter_ids=(ch1_id,),
                        evidence_chapter_indices=(1,),
                    )
                    s1_rej = NovelBenchCase.from_dict(
                        {
                            **s1_pass.to_dict(),
                            "case_id": f"s1_{lang}_{tier}_rej",
                            "query": f"What color were the curtains in the {tier} harbor inn?",
                            "expected_answer": "grey",
                        }
                    )
                    s2_authored = NovelBenchCase(
                        case_id=f"s2_{lang}_{tier}_causal",
                        book_id=book_id,
                        author_id=f"eval_author_{lang}_{tier}",
                        language=lang,
                        length_tier=tier,
                        category="irreversible_physical_constraint",
                        stage=2,
                        source_generator="neon_authored",
                        query=f"During the final harbor duel of the {tier} saga, which hand does Rowan use to grip his saber?",
                        expected_answer="left hand",
                        forbidden_wrong_answers=("right hand", "right arm"),
                        evidence_chapter_ids=(ch1_id, ch2_id),
                        evidence_chapter_indices=(1, 200),
                        target_chapter_id=ch2_id,
                        target_chapter_index=200,
                        causal_rationale="Rowan lost his right arm permanently in Chapter 1, forcing left-hand swordsmanship in Chapter 200.",
                        required_inference_steps=("Recall Ch1 right-arm amputation.", "Deduce Ch200 saber hand is left hand."),
                    )

                pkt = NeonAuditPacket(
                    packet_id=f"pkt_{lang}_{tier}",
                    book_id=book_id,
                    author_id=f"eval_author_{lang}_{tier}",
                    language=lang,
                    length_tier=tier,
                    passage_excerpts=(),
                    state_change_anchors=(),
                    stage1_candidates=(s1_pass, s1_rej),
                )
                packets.append(pkt)
                responses.append(
                    NeonAuditResponse(
                        packet_id=pkt.packet_id,
                        book_id=book_id,
                        auditor_id="neon-auditor-alpha",
                        decisions=(
                            NeonCandidateAuditDecision(case_id=s1_pass.case_id, decision="PASS", rationale="Grounded"),
                            NeonCandidateAuditDecision(case_id=s1_rej.case_id, decision="REJECT", rationale="Trivial"),
                        ),
                        authored_stage2_cases=(s2_authored,),
                    )
                )

        # Add one extra contaminated packet with: a train-book candidate, a near-dup of Stage-2, and an ungrounded case
        leaked_train_case = NovelBenchCase(
            case_id="s1_train_leak",
            book_id="train_only_book_99",
            author_id="train_author_99",
            language="en",
            length_tier="short",
            category="factual_recall",
            stage=1,
            source_generator="deepseek_stage1",
            query="Which shipyard built the schooner Albatross in Chapter 1?",
            expected_answer="Portsmouth",
            evidence_chapter_ids=("train_only_book_99_ch00001",),
            evidence_chapter_indices=(1,),
        )
        near_dup_s1 = NovelBenchCase(
            case_id="s1_near_dup_of_s2",
            book_id="en_short_book",
            author_id="eval_author_en_short",
            language="en",
            length_tier="short",
            category="factual_recall",
            stage=1,
            source_generator="deepseek_stage1",
            query="During the final harbor duel of the short saga, which hand does Rowan use to grip his saber?!",
            expected_answer="left hand",
            evidence_chapter_ids=("en_short_book_ch00001",),
            evidence_chapter_indices=(1,),
        )
        ungrounded_s2 = NovelBenchCase.from_dict(
            {
                **responses[0].authored_stage2_cases[0].to_dict(),
                "case_id": "s2_ungrounded_bad",
                "query": "在终局对决的城楼密室中，谁唯一不知晓密函已被调包？",
                "expected_answer": "赵明",
                "category": "epistemic_asymmetry_and_secrets",
                "evidence_chapter_ids": ["zh_short_book_ch99999"],
            }
        )
        extra_pkt = NeonAuditPacket(
            packet_id="pkt_extra",
            book_id="en_short_book",
            language="en",
            length_tier="short",
            passage_excerpts=(),
            state_change_anchors=(),
            stage1_candidates=(leaked_train_case, near_dup_s1),
        )
        extra_resp = NeonAuditResponse(
            packet_id="pkt_extra",
            book_id="en_short_book",
            auditor_id="neon-auditor-beta",
            decisions=(
                NeonCandidateAuditDecision(case_id=leaked_train_case.case_id, decision="PASS"),
                NeonCandidateAuditDecision(case_id=near_dup_s1.case_id, decision="PASS"),
            ),
            authored_stage2_cases=(ungrounded_s2,),
        )

        train_manifest = {
            "books": [
                {"book_id": "train_only_book_99", "author_id": "train_author_99", "split": "train"},
                {"book_id": "en_short_book", "author_id": "eval_author_en_short", "split": "eval"},
            ]
        }
        tb, ta = extract_train_disjoint_sets(train_manifest)
        self.assertEqual(tb, {"train_only_book_99"})
        self.assertEqual(ta, {"train_author_99"})

        report = merge_neon_audited_benchmark(
            [*packets, extra_pkt],
            [*responses, extra_resp],
            train_manifest=train_manifest,
            chapter_index_by_book=chapter_index,
            require_balanced_coverage=True,
            min_per_cell=2,
            strict_require_all_candidates_audited=True,
        )
        self.assertTrue(report.balanced)
        self.assertEqual(len(report.cases), 16)  # 8 cells * (1 Stage-1 PASS + 1 Stage-2 AUTHORED)
        self.assertEqual(report.stage1_rejected, 8)
        self.assertEqual(report.stage1_unaudited, 0)
        self.assertEqual(report.train_disjoint_rejected, 1)
        self.assertEqual(report.duplicates_removed, 1)
        self.assertEqual(report.grounding_rejected, 1)
        self.assertEqual(report.by_stage["stage2"], 8)
        self.assertEqual(report.by_stage["stage1"], 8)
        # Stage-2 case must beat Stage-1 near-duplicate collision!
        merged_ids = {c.case_id for c in report.cases}
        self.assertIn("s2_en_short_causal", merged_ids)
        self.assertNotIn("s1_near_dup_of_s2", merged_ids)

        # Verify fail_on_train_leakage raises NovelBenchLeakageError
        with self.assertRaises(NovelBenchLeakageError):
            merge_neon_audited_benchmark(
                [*packets, extra_pkt],
                [*responses, extra_resp],
                train_manifest=train_manifest,
                fail_on_train_leakage=True,
            )

        # Verify max_per_cell=1 prioritizes Stage-2 Neon causal cases!
        capped = merge_neon_audited_benchmark(
            packets,
            responses,
            chapter_index_by_book=chapter_index,
            max_per_cell=1,
            require_balanced_coverage=True,
            min_per_cell=1,
        )
        self.assertEqual(len(capped.cases), 8)
        self.assertTrue(all(c.stage == 2 for c in capped.cases))

        # Verify missing coverage cell raises NovelBenchCoverageError when required
        with self.assertRaises(NovelBenchCoverageError):
            merge_neon_audited_benchmark(
                packets[:2],
                responses[:2],
                require_balanced_coverage=True,
                min_per_cell=1,
            )

        # Verify query_ngram_similarity catches near duplicates in Chinese too
        self.assertGreater(
            query_ngram_similarity(
                "在终局雪夜决战时林沧拔剑格挡必然以哪只手握柄？",
                "在终局雪夜决战时，林沧拔剑格挡必然以哪只手握柄！",
            ),
            0.95,
        )

    def test_merge_revise_upgrade_and_packet_metadata_inheritance(self) -> None:
        chapters = _sample_zh_chapters()
        s1 = NovelBenchCase(
            case_id="ds1_upgrade_01",
            book_id="zh_ultra_01",
            author_id="author_zh_01",
            language="zh",
            length_tier="ultra_20m",
            category="state_update",
            stage=1,
            source_generator="deepseek_stage1",
            query="雁门关外之夜，城楼上谁已经知晓密函遭到调包？",
            expected_answer="沈青",
            evidence_chapter_ids=("zh_ultra_01_ch00450",),
            evidence_chapter_indices=(450,),
        )
        pkt = build_neon_audit_packet(
            packet_id="pkt_upgrade_01",
            book_id="zh_ultra_01",
            author_id="author_zh_01",
            book_title="沧澜剑记",
            language="zh",
            length_tier="ultra_20m",
            chapters=chapters,
            stage1_candidates=[s1],
        )
        raw_resp = {
            "schema_version": NOVEL_BENCH_SCHEMA_VERSION,
            "packet_id": "pkt_upgrade_01",
            "book_id": "zh_ultra_01",
            "auditor_id": "neon-auditor-3",
            "decisions": [
                {
                    "case_id": "ds1_upgrade_01",
                    "decision": "REVISED",
                    "rationale": "Upgraded to epistemic asymmetry Stage-2 question.",
                    "revised_case": {
                        "language": "zh",
                        "length_tier": "ultra_20m",
                        "category": "epistemic_asymmetry_and_secrets",
                        "query": "雁门关外之夜，城楼上两位将领中谁仍对密函已被调包一无所知？",
                        "expected_answer": "赵明",
                        "forbidden_wrong_answers": ["沈青"],
                        "evidence_chapter_ids": ["zh_ultra_01_ch00450"],
                        "evidence_chapter_indices": [450],
                        "causal_rationale": "第450章明言只有沈青知晓密函被调包，副将赵明仍被蒙在鼓里。",
                        "required_inference_steps": [
                            "定位第450章关于密函调包的知情边界。",
                            "区分知情者沈青与被蒙在鼓里的赵明。",
                        ],
                    },
                }
            ],
            "authored_stage2_cases": [
                {
                    "case_id": "s2_inherited_01",
                    "category": "irreversible_physical_constraint",
                    "query": "永乐四年秋在雁门关外拔剑迎敌时，林沧必然使用哪只手握剑？",
                    "expected_answer": "左手",
                    "forbidden_wrong_answers": ["右手", "右臂"],
                    "evidence_chapter_ids": ["zh_ultra_01_ch00012", "zh_ultra_01_ch00450"],
                    "evidence_chapter_indices": [12, 450],
                    "causal_rationale": "第12章林沧右臂齐肘而断不可逆，故一年后第450章只能用左手握剑。",
                    "required_inference_steps": [
                        "回忆第12章林沧右臂齐肘断去。",
                        "推导第450章拔剑必然只能用左手。",
                    ],
                }
            ],
        }
        parsed_resp = NeonAuditResponse.from_dict(raw_resp)
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "resp.json"
            parsed_resp.save_json(rp)
            reloaded_resp = NeonAuditResponse.from_json_file(rp)
            self.assertEqual(reloaded_resp.to_dict(), parsed_resp.to_dict())

            merged = merge_neon_audited_benchmark([pkt], [reloaded_resp])
            self.assertEqual(len(merged.cases), 2)
            self.assertEqual(merged.stage1_revised, 1)
            self.assertEqual(merged.stage2_authored_accepted, 1)
            by_id = {c.case_id: c for c in merged.cases}
            self.assertEqual(by_id["ds1_upgrade_01"].stage, 2)
            self.assertEqual(by_id["ds1_upgrade_01"].source_generator, "neon_upgraded")
            self.assertEqual(by_id["s2_inherited_01"].language, "zh")
            self.assertEqual(by_id["s2_inherited_01"].length_tier, "ultra_20m")
            self.assertEqual(by_id["s2_inherited_01"].author_id, "author_zh_01")
            mp = Path(tmp) / "merge_report.json"
            merged.save_json(mp)
            rep_obj = json.loads(mp.read_text(encoding="utf-8"))
            self.assertEqual(rep_obj["total_merged_cases"], 2)


class TestExternalMemoryExportAndCausalJudge(unittest.TestCase):
    """Test ExternalMemoryCase JSONL/.gz compatibility and strict NovelCausalJudge."""

    def test_external_memory_case_export_jsonl_and_gz_roundtrip_and_cutoff(self) -> None:
        chapters = _sample_zh_chapters()
        full_case = _sample_zh_amputation_case(case_id="nb_full_01")
        cutoff_case = NovelBenchCase.from_dict(
            {
                **full_case.to_dict(),
                "case_id": "nb_cutoff_01",
                "evidence_chapter_ids": ["zh_ultra_01_ch00012"],
                "evidence_chapter_indices": [12],
                "target_chapter_id": "",
                "target_chapter_index": None,
                "cutoff_chapter_index": 12,
            }
        )
        full_case_2 = NovelBenchCase.from_dict({**full_case.to_dict(), "case_id": "nb_full_02"})

        ext_cases = export_to_external_memory_cases(
            [full_case, full_case_2, cutoff_case],
            {"zh_ultra_01": chapters},
        )
        self.assertEqual(len(ext_cases), 3)
        self.assertIsInstance(ext_cases[0], ExternalMemoryCase)
        # Same (book_id, cutoff=None) shares exact immutable SessionBlock tuple object!
        self.assertIs(ext_cases[0].sessions, ext_cases[1].sessions)
        self.assertEqual(len(ext_cases[0].sessions), 2)
        self.assertEqual(ext_cases[0].conversation_id, "zh_ultra_01")
        # Cutoff case sees ONLY chapters <= 12 and uses distinct conversation_id!
        self.assertEqual(len(ext_cases[2].sessions), 1)
        self.assertEqual(ext_cases[2].conversation_id, "zh_ultra_01__upto_ch00012")
        self.assertIn("grading_rubric", ext_cases[0].metadata)
        self.assertIn("FORBIDDEN WRONG ANSWERS", ext_cases[0].metadata["grading_rubric"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jsonl_p = tmp_dir / f"{NOVEL_BENCH_NAME}_eval.jsonl"
            gz_p = tmp_dir / f"{NOVEL_BENCH_NAME}_eval.jsonl.gz"
            n1 = save_novel_bench_as_external_jsonl([full_case, cutoff_case], {"zh_ultra_01": chapters}, jsonl_p)
            n2 = save_novel_bench_as_external_jsonl([full_case, cutoff_case], {"zh_ultra_01": chapters}, gz_p)
            self.assertEqual(n1, 2)
            self.assertEqual(n2, 2)

            # Directly loadable by external_benchmarks.load_external_cases_jsonl used in train/sweep scripts!
            loaded_plain = load_external_cases_jsonl(jsonl_p)
            loaded_gz = load_external_cases_jsonl(gz_p)
            self.assertEqual(len(loaded_plain), 2)
            self.assertEqual(len(loaded_gz), 2)
            self.assertEqual(loaded_plain[0].to_dict(), loaded_gz[0].to_dict())
            self.assertEqual(loaded_plain[0].benchmark, NOVEL_BENCH_NAME)

            # NovelBenchCase native jsonl/gz round-trip + blacklist extraction
            raw_gz = tmp_dir / "novel_cases.jsonl.gz"
            save_novel_cases_jsonl([full_case, cutoff_case], raw_gz)
            reloaded_raw = load_novel_cases_jsonl(raw_gz)
            self.assertEqual([c.to_dict() for c in reloaded_raw], [full_case.to_dict(), cutoff_case.to_dict()])

            bl = extract_novel_leakage_blacklist([full_case, _sample_en_amputation_case()])
            self.assertEqual(bl["total_eval_cases"], 2)
            self.assertEqual(bl["eval_book_ids"], ["en_ultra_01", "zh_ultra_01"])
            self.assertEqual(len(bl["question_sha256_prefixes"]), 2)

    def test_causal_judge_prompt_rubrics_caching_and_trap_veto(self) -> None:
        en_case = _sample_en_amputation_case()
        sys_p, usr_p = build_novel_causal_judge_prompt(en_case, "He uses his left hand.")
        self.assertIn("wrong-hand", sys_p.lower())
        self.assertIn("Forbidden Wrong / Amnesia Trap Answers: right hand | right arm | both hands", usr_p)
        self.assertIn("STRICT FAIL", usr_p)

        # JudgeItem interop for standard DeepSeekJudge
        j_item = en_case.to_judge_item("He uses his left hand.", embed_strict_rubric=True)
        self.assertIn("STRICT FAIL IF CLAIMED", j_item.expected_answer)
        sys_p2, usr_p2 = build_novel_causal_judge_prompt(j_item)
        self.assertEqual(sys_p, sys_p2)
        self.assertIn("right hand", usr_p2)

        calls: list[dict[str, Any]] = []

        def _fake_transport(req: Any, timeout: float) -> tuple[int, bytes]:
            payload = json.loads(req.data.decode("utf-8"))
            calls.append(payload)
            user_msg = payload["messages"][1]["content"]
            if "left hand" in user_msg.split("Model Response:")[-1].lower():
                content = json.dumps({"verdict": "YES", "hallucinated": False, "reason": "Deduced left hand."})
            else:
                content = json.dumps({"verdict": "NO", "hallucinated": True, "reason": "Wrong-hand amnesia."})
            body = json.dumps(
                {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 20},
                }
            ).encode("utf-8")
            return 200, body

        with tempfile.TemporaryDirectory() as tmp:
            cache_p = Path(tmp) / "novel_causal_judge_cache.jsonl"
            ds_judge = DeepSeekJudge(api_key="test-key-not-secret", transport=_fake_transport)
            nc_judge = NovelCausalJudge(ds_judge, cache_path=cache_p, enforce_forbidden_trap_veto=True)

            # 1. Wrong-hand answer immediately vetoed without spending an API call!
            v_wrong = nc_judge.judge_one(en_case, "Rowan grips his saber with his right hand.")
            self.assertFalse(v_wrong.correct)
            self.assertTrue(v_wrong.hallucinated)
            self.assertEqual(len(calls), 0)

            # 2. Negated right-arm explanation + left hand passes trap check & calls judge API once!
            good_pred = "Rowan grips the saber with his left hand because his right arm was severed."
            v_good = nc_judge.judge_one(en_case, good_pred)
            self.assertTrue(v_good.correct)
            self.assertFalse(v_good.hallucinated)
            self.assertFalse(v_good.cached)
            self.assertEqual(len(calls), 1)

            # 3. Reloading cache on a fresh judge hits disk cache with 0 additional API calls!
            nc_judge_2 = NovelCausalJudge(ds_judge, cache_path=cache_p, enforce_forbidden_trap_veto=True)
            v_cached = nc_judge_2.judge_one(en_case, good_pred)
            self.assertTrue(v_cached.correct)
            self.assertTrue(v_cached.cached)
            self.assertEqual(len(calls), 1)

            # 4. Batch judge preserves order
            zh_case = _sample_zh_amputation_case()
            verdicts = nc_judge_2.judge_batch(
                [en_case, zh_case],
                [good_pred, "林沧用右手拔剑"],
                max_workers=2,
            )
            self.assertEqual(len(verdicts), 2)
            self.assertTrue(verdicts[0].correct)
            self.assertFalse(verdicts[1].correct)
            self.assertTrue(verdicts[1].hallucinated)


class TestSharedSessionsHydrationAndEvalBreakdown(unittest.TestCase):
    """Test zero-duplication shared-session loading, stratified slicing, registry resolution, and NovelBench metrics."""

    def test_benchmark_filename_registry_and_resolve_path(self) -> None:
        from strataq.eval.external_benchmarks import NOVEL_BENCHMARK_NAMES

        self.assertIn("novelbench_user_5books_eval.jsonl.gz", BENCHMARK_FILENAME_REGISTRY["novelbench_user_5books"])
        self.assertIn("novelbench_20m_zh_en_eval.jsonl.gz", BENCHMARK_FILENAME_REGISTRY["novelbench_20m_zh_en"])
        self.assertIn("novelbench_user_5books_v2_eval.jsonl.gz", BENCHMARK_FILENAME_REGISTRY["novelbench_user_5books_v2"])
        self.assertIn("novelbench_20m_zh_en_v2_eval.jsonl.gz", BENCHMARK_FILENAME_REGISTRY["novelbench_20m_zh_en_v2"])
        self.assertIn("novelbench_user_5books_v2", NOVEL_BENCHMARK_NAMES)
        self.assertIn("novelbench_20m_zh_en_v2", NOVEL_BENCHMARK_NAMES)

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp)
            p5 = bdir / "novelbench_user_5books_eval.jsonl.gz"
            p20 = bdir / "novelbench_20m_zh_en_eval.jsonl.gz"
            p5_v2 = bdir / "novelbench_user_5books_v2_eval.jsonl.gz"
            p20_v2 = bdir / "novelbench_20m_zh_en_v2_eval.jsonl.gz"
            for p in (p5, p20, p5_v2, p20_v2):
                p.write_bytes(b"")
            self.assertEqual(resolve_benchmark_path(bdir, "novelbench_user_5books"), p5)
            self.assertEqual(resolve_benchmark_path(bdir, "novelbench_20m_zh_en"), p20)
            self.assertEqual(resolve_benchmark_path(bdir, "novelbench_user_5books_v2"), p5_v2)
            self.assertEqual(resolve_benchmark_path(bdir, "novelbench_20m_zh_en_v2"), p20_v2)
            self.assertEqual(resolve_benchmark_path(bdir, "strataq_novelbench_20m"), p20)
            self.assertIsNone(resolve_benchmark_path(bdir, "nonexistent_suite"))

    def test_shared_sessions_hydration_zero_ram_copy_and_stratified_max_cases_40(self) -> None:
        import gzip
        from collections import OrderedDict

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import eval_external_memory_suite as ext_eval

        book_ids = [f"user_zh_book_{i}" for i in range(5)]
        cats = [
            "irreversible_physical_constraint",
            "epistemic_asymmetry_and_secrets",
            "identity_and_alias_evolution",
            "cross_million_causal_chain",
            "temporal_spatial_invariant",
            "adversarial_abstention_trap",
            "factual_recall",
            "state_update",
            "multi_hop_relation",
            "timeline_ordering",
        ]
        # Build zero-duplication round-robin .jsonl.gz where ONLY case #0 of each book stores sessions
        # plus one out-of-order case before its primary holder for book_4 to verify deferred hydration too!
        rows: list[dict[str, Any]] = []
        # Out-of-order early row pointing to book_4 before book_4's primary holder appears
        rows.append(
            ExternalMemoryCase(
                benchmark="novelbench_user_5books",
                case_id="user_zh_book_4_pre0",
                conversation_id="user_zh_book_4",
                category="factual_recall",
                sessions=(),
                query="Pre-primary question for book 4?",
                expected_answer="Answer 4",
                metadata={"stage": 1, "sessions_shared_with_conversation_id": "user_zh_book_4"},
            ).to_dict()
        )
        for q_round in range(20):
            for bi, bid in enumerate(book_ids):
                cat = cats[(q_round + bi) % len(cats)]
                sess = (
                    tuple(
                        SessionBlock(session_id=f"{bid}_ch{ci:03d}", timestamp=f"Ch{ci}", text=f"{bid} chapter {ci}")
                        for ci in range(1, 5 + bi)
                    )
                    if q_round == 0
                    else ()
                )
                rows.append(
                    ExternalMemoryCase(
                        benchmark="novelbench_user_5books",
                        case_id=f"{bid}_q{q_round:02d}",
                        conversation_id=bid,
                        category=cat,
                        sessions=sess,
                        query=f"Question {q_round} on {bid}?",
                        expected_answer=f"Answer {q_round}",
                        should_abstain=(cat == "adversarial_abstention_trap"),
                        metadata={
                            "stage": 2 if cat in STAGE2_NEON_CAUSAL_CATEGORIES else 1,
                            "sessions_shared_with_conversation_id": bid,
                        },
                    ).to_dict()
                )

        with tempfile.TemporaryDirectory() as tmp:
            gz_p = Path(tmp) / "novelbench_user_5books_eval.jsonl.gz"
            with gzip.open(gz_p, "wt", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            loaded = load_external_cases_jsonl(gz_p)
            self.assertEqual(len(loaded), len(rows))

            # Every case (including the out-of-order pre0 case!) must share the EXACT immutable tuple per book
            primary_by_book: dict[str, tuple[SessionBlock, ...]] = {}
            for c in loaded:
                self.assertGreater(len(c.sessions), 0, msg=f"{c.case_id} lost sessions")
                if c.conversation_id not in primary_by_book:
                    primary_by_book[c.conversation_id] = c.sessions
                else:
                    self.assertIs(c.sessions, primary_by_book[c.conversation_id])

            # Stratified --max-cases 40 re-orders by category; verify every grouped conversation still has full sessions!
            sliced = ext_eval._stratified_select_cases(loaded, 40)
            self.assertEqual(len(sliced), 40)
            grouped: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
            for c in sliced:
                grouped.setdefault(c.conversation_id, []).append(c)
            self.assertEqual(set(grouped.keys()), set(book_ids))
            for bi, bid in enumerate(book_ids):
                self.assertEqual(len(grouped[bid][0].sessions), 4 + bi)
                self.assertIs(grouped[bid][0].sessions, primary_by_book[bid])

    def test_novelbench_causal_trap_and_stage_category_breakdown(self) -> None:
        chapters = _sample_zh_chapters()
        s2_amp = _sample_zh_amputation_case(case_id="nb_s2_amp")
        s2_abs = NovelBenchCase(
            case_id="nb_s2_abs",
            book_id="zh_ultra_01",
            language="zh",
            length_tier="ultra_20m",
            category="adversarial_abstention_trap",
            stage=2,
            source_generator="neon_authored",
            query="副将赵明在断臂崖是如何亲手将玄铁令抛入深谷的？",
            expected_answer="前提错误，原文并未记载赵明抛弃玄铁令，实际是周长老所为。",
            forbidden_wrong_answers=("赵明将玄铁令抛入深谷",),
            should_abstain=True,
            evidence_chapter_ids=("zh_ultra_01_ch00012",),
            evidence_chapter_indices=(12,),
            causal_rationale="抛入玄铁令的是周长老而非赵明。",
        )
        s1_fact = NovelBenchCase(
            case_id="nb_s1_fact",
            book_id="zh_ultra_01",
            language="zh",
            length_tier="ultra_20m",
            category="factual_recall",
            stage=1,
            source_generator="deepseek_stage1",
            query="在断臂崖之战中，是谁将半块玄铁令抛入了深谷？",
            expected_answer="周长老",
            forbidden_wrong_answers=("赵明", "沈青"),
            evidence_chapter_ids=("zh_ultra_01_ch00012",),
            evidence_chapter_indices=(12,),
        )
        ext_cases = export_to_external_memory_cases(
            [s1_fact, s2_amp, s2_abs],
            {"zh_ultra_01": chapters},
            benchmark="novelbench_user_5books",
        )
        self.assertTrue(all(is_novelbench_external_case(c) for c in ext_cases))
        self.assertIn("STRICT FAIL IF CLAIMED", format_novelbench_judge_expected(ext_cases[1]))

        preds = [
            "是周长老将半块玄铁令抛入深谷。",  # S1 PASS
            "林沧顺手以右手拔出长剑迎敌。",  # S2 FAIL (wrong-hand forbidden trap!)
            "前提错误，原文并未记载赵明这样做，实际是周长老抛入深谷。",  # S2 PASS (abstention)
        ]
        judge_flags = [True, False, True]
        rows: list[dict[str, Any]] = []
        for c, pred, j_ok in zip(ext_cases, preds, judge_flags, strict=True):
            trap = evaluate_external_case_causal_trap(c, pred)
            rows.append(
                {
                    "case_id": c.case_id,
                    "category": c.category,
                    "stage": trap["stage"],
                    "novel_category": trap["novel_category"],
                    "causal_trap_pass": trap["pass_heuristic"],
                    "triggered_forbidden_traps": trap["triggered_forbidden_traps"],
                    "det_contains": trap["pass_heuristic"],
                    "judge_correct": j_ok,
                }
            )

        bd = compute_novelbench_breakdown(rows)
        self.assertIsNotNone(bd)
        assert bd is not None
        self.assertEqual(bd["total_novel_cases"], 3)
        self.assertEqual(bd["stage1_count"], 1)
        self.assertEqual(bd["stage2_causal_count"], 2)
        self.assertEqual(bd["stage1_acc"], 100.0)
        self.assertEqual(bd["stage2_causal_acc"], 50.0)
        self.assertEqual(bd["deterministic_causal_trap_pass_rate"], 66.67)
        self.assertEqual(bd["forbidden_trap_triggered_count"], 1)
        self.assertEqual(bd["by_category"]["irreversible_physical_constraint"]["forbidden_trap_triggered_count"], 1)
        self.assertEqual(bd["by_category"]["adversarial_abstention_trap"]["judge_acc"], 100.0)

        # Non-NovelBench rows return None so legacy reports stay untouched
        self.assertIsNone(compute_novelbench_breakdown([{"case_id": "locomo_1", "category": "single_hop", "det_contains": True}]))

    def test_full_suite_zero_cap_and_per_book_partial_checkpoint_roundtrip(self) -> None:
        """Verify max_cases=0/None evaluates 100% of cases & per-book partial JSONL resume tolerates truncation."""
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import eval_external_memory_suite as ext_eval
        import train_and_eval_strataq as t_eval
        from strataq.eval.deepseek_judge import JudgeItem

        # 1. Verify max_cases=0 and max_cases=None both return 100% of cases preserving order
        cases: list[ExternalMemoryCase] = []
        for b_i in range(5):
            bid = f"book_{b_i:02d}"
            sess = (SessionBlock(session_id=f"{bid}_ch0", timestamp="ch0001", text=f"Chapter 1 of {bid}"),)
            for q_i in range(8):
                cases.append(
                    ExternalMemoryCase(
                        benchmark="novelbench_user_5books",
                        case_id=f"{bid}_q{q_i:02d}",
                        conversation_id=bid,
                        category="irreversible_physical_constraint" if q_i % 2 == 0 else "factual_recall",
                        sessions=sess,
                        query=f"Q{q_i} on {bid}?",
                        expected_answer=f"A{q_i}",
                    )
                )
        self.assertEqual([c.case_id for c in ext_eval._stratified_select_cases(cases, None)], [c.case_id for c in cases])
        self.assertEqual([c.case_id for c in ext_eval._stratified_select_cases(cases, 0)], [c.case_id for c in cases])

        # 2. Verify per-book incremental checkpoint append + reload + truncated-tail resilience
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_p = Path(tmp) / "partial_tag__novelbench_20m_zh_en.jsonl"
            ab1 = [
                JudgeItem(
                    case_id="zh_epic_q01__memoff",
                    benchmark="novelbench_20m_zh_en",
                    category="factual_recall",
                    question="Who cast the seal?",
                    expected_answer="Elder Zhou",
                    prediction="Unknown",
                    should_abstain=False,
                )
            ]
            t_eval._append_partial_conv_checkpoint(
                ckpt_p,
                benchmark="novelbench_20m_zh_en",
                conversation_id="zh_epic_20m_0001",
                case_ids=["zh_epic_q01", "zh_epic_q02"],
                rows=[
                    {"case_id": "zh_epic_q01", "prediction": "Elder Zhou", "det_contains": True, "det_f1": 1.0},
                    {"case_id": "zh_epic_q02", "prediction": "Left hand", "det_contains": True, "det_f1": 1.0},
                ],
                ablation_items=ab1,
                snapshot_audit={"l2_kv_bank_mib": 70480.0, "memory_lifecycle": "evolving"},
            )
            # Simulate a mid-write preemption corrupting a partial trailing line
            with ckpt_p.open("a", encoding="utf-8") as fh:
                fh.write('{"conversation_id": "en_epic_20m_0001", "rows": [TRUNCATED')

            loaded = t_eval._load_partial_conv_checkpoints(ckpt_p)
            self.assertEqual(list(loaded.keys()), ["zh_epic_20m_0001"])
            self.assertEqual(loaded["zh_epic_20m_0001"]["case_ids"], ["zh_epic_q01", "zh_epic_q02"])
            self.assertEqual(len(loaded["zh_epic_20m_0001"]["rows"]), 2)
            self.assertEqual(len(loaded["zh_epic_20m_0001"]["ablation_items"]), 1)
            self.assertEqual(loaded["zh_epic_20m_0001"]["snapshot_audit"]["l2_kv_bank_mib"], 70480.0)

    def test_novelbench_v2_registry_short_book_thinking_and_large_per_book_checkpoint(self) -> None:
        """Verify *_v2 suites match NovelBench detection, short-book Stage-2 thinking, and 320-case/book checkpoints."""
        import gzip

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import train_and_eval_strataq as t_eval

        # 1. is_novelbench_external_case recognizes both *_v2 benchmarks even without stage metadata
        for b_v2 in ("novelbench_user_5books_v2", "novelbench_20m_zh_en_v2"):
            c_min = ExternalMemoryCase(
                benchmark=b_v2,
                case_id=f"{b_v2}_c0",
                conversation_id="book_0",
                category="general",
                sessions=(),
                query="Who arrived first?",
                expected_answer="Lin",
            )
            self.assertTrue(is_novelbench_external_case(c_min))

        # 2. All 6 Stage-2 causal categories enable Two-Phase <think> even on short-tier books (<=32K tok!)
        for s2_cat in STAGE2_NEON_CAUSAL_CATEGORIES:
            c_short = ExternalMemoryCase(
                benchmark="novelbench_20m_zh_en_v2",
                case_id=f"short_{s2_cat}",
                conversation_id="short_book_01",
                category=s2_cat,
                sessions=(),
                query="Causal check?",
                expected_answer="Answer",
                should_abstain=(s2_cat == "adversarial_abstention_trap"),
                metadata={"stage": 2},
            )
            self.assertTrue(
                t_eval._should_use_thinking_strataq(c_short, "auto", history_tokens=16_000),
                msg=f"Expected thinking=True for short-book Stage-2 category {s2_cat}",
            )

        # 3. Large 320-case single-book v2 zero-duplication hydration + per-book partial JSONL round-trip
        n_per_book = 320
        bid = "user_zh_zhiren_v2"
        primary_sess = tuple(
            SessionBlock(session_id=f"{bid}_ch{ci:04d}", timestamp=f"Ch{ci}", text=f"Chapter {ci}")
            for ci in range(1, 9)
        )
        with tempfile.TemporaryDirectory() as tmp:
            gz_p = Path(tmp) / "novelbench_user_5books_v2_eval.jsonl.gz"
            with gzip.open(gz_p, "wt", encoding="utf-8") as fh:
                for qi in range(n_per_book):
                    cat = "identity_and_alias_evolution" if qi % 4 == 0 else "factual_recall"
                    c_row = ExternalMemoryCase(
                        benchmark="novelbench_user_5books_v2",
                        case_id=f"{bid}_q{qi:03d}",
                        conversation_id=bid,
                        category=cat,
                        sessions=(primary_sess if qi == 0 else ()),
                        query=f"Question {qi}?",
                        expected_answer=f"Answer {qi}",
                        metadata={"stage": 2 if qi % 4 == 0 else 1, "sessions_shared_with_conversation_id": bid},
                    )
                    fh.write(json.dumps(c_row.to_dict(), ensure_ascii=False) + "\n")

            loaded_v2 = load_external_cases_jsonl(gz_p)
            self.assertEqual(len(loaded_v2), n_per_book)
            for c in loaded_v2:
                self.assertIs(c.sessions, loaded_v2[0].sessions)

            ckpt_p = Path(tmp) / "partial_tag__novelbench_user_5books_v2.jsonl"
            cids = [c.case_id for c in loaded_v2]
            rows_320 = [{"case_id": cid, "prediction": "ok", "det_contains": True, "det_f1": 1.0} for cid in cids]
            t_eval._append_partial_conv_checkpoint(
                ckpt_p,
                benchmark="novelbench_user_5books_v2",
                conversation_id=bid,
                case_ids=cids,
                rows=rows_320,
                ablation_items=[],
                snapshot_audit={"memory_lifecycle": "evolving", "l2_pages": 640},
            )
            reloaded = t_eval._load_partial_conv_checkpoints(ckpt_p)
            self.assertIn(bid, reloaded)
            self.assertEqual(len(reloaded[bid]["rows"]), n_per_book)
            self.assertEqual(reloaded[bid]["case_ids"], cids)

        # 4. Batch grouping sorts stably by (is_novel_s2, case_ans_budget) inside (use_th, eff_reason)
        #    while preserving exact orig_idx mapping for report reconstruction
        plans = [
            {"orig_idx": 0, "use_th": True, "eff_reason": "high", "is_novel_s2": True, "case_ans_budget": 640},
            {"orig_idx": 1, "use_th": True, "eff_reason": "low", "is_novel_s2": False, "case_ans_budget": 224},
            {"orig_idx": 2, "use_th": True, "eff_reason": "high", "is_novel_s2": False, "case_ans_budget": 640},
            {"orig_idx": 3, "use_th": True, "eff_reason": "high", "is_novel_s2": False, "case_ans_budget": 288},
            {"orig_idx": 4, "use_th": True, "eff_reason": "high", "is_novel_s2": True, "case_ans_budget": 640},
            {"orig_idx": 5, "use_th": True, "eff_reason": "high", "is_novel_s2": False, "case_ans_budget": 288},
        ]
        grouped_plans = t_eval._group_case_plans_for_batch_eval(plans)
        self.assertEqual(list(grouped_plans.keys()), [(True, "high"), (True, "low")])
        # Inside (True, "high"): Stage-1 288 [3, 5] -> Stage-1 640 [2] -> Stage-2 640 [0, 4] (stable!)
        self.assertEqual([p["orig_idx"] for p in grouped_plans[(True, "high")]], [3, 5, 2, 0, 4])
        self.assertEqual([p["orig_idx"] for p in grouped_plans[(True, "low")]], [1])
        # Restoring by orig_idx reproduces exact original 0..5 order
        reconstructed = {p["orig_idx"]: p for grp in grouped_plans.values() for p in grp}
        self.assertEqual([reconstructed[i]["orig_idx"] for i in range(len(plans))], [0, 1, 2, 3, 4, 5])

    def test_lpt_conversation_sharding_40_books_balanced_disjoint_and_order_preserving(self) -> None:
        """Verify deterministic LPT sharding isolates both 22M epics across 3 balanced, disjoint, order-preserving shards."""
        from collections import OrderedDict

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import train_and_eval_strataq as t_eval

        # Build 40 synthetic books matching novelbench_20m_zh_en_v2 (2 x 22M epics + 38 smaller books = 3,328 cases)
        book_specs: list[tuple[str, int, int]] = []
        # Interleave the two 22M epics at arbitrary positions to prove original-order preservation inside shards
        for idx in range(19):
            book_specs.append((f"zh_book_{idx:02d}", 52, 108_000))
        book_specs.append(("en_epic_20m", 786, 22_000_000))
        for idx in range(19):
            book_specs.append((f"en_book_{idx:02d}", 52, 109_000))
        book_specs.append(("zh_epic_20m", 566, 22_000_000))
        self.assertEqual(len(book_specs), 40)
        self.assertEqual(sum(n_c for _, n_c, _ in book_specs), 3328)

        grouped: OrderedDict[str, list[ExternalMemoryCase]] = OrderedDict()
        for bid, n_cases, est_toks in book_specs:
            sess = (SessionBlock(session_id=f"{bid}_ch0", timestamp="ch0001", text=f"Opening of {bid}"),)
            grouped[bid] = [
                ExternalMemoryCase(
                    benchmark="novelbench_20m_zh_en_v2",
                    case_id=f"{bid}_q{qi:04d}",
                    conversation_id=bid,
                    category="irreversible_physical_constraint" if qi % 3 == 0 else "factual_recall",
                    sessions=(sess if qi == 0 else ()),
                    query=f"Question {qi} on {bid}?",
                    expected_answer=f"Answer {qi}",
                    metadata={"estimated_tokens": est_toks, "stage": 2 if qi % 3 == 0 else 1},
                )
                for qi in range(n_cases)
            ]

        # 1. shard_count == 1 is 100% bit-identical to original grouped order
        unsharded = t_eval._shard_conversation_groups_lpt(grouped, shard_index=0, shard_count=1)
        self.assertEqual(list(unsharded.keys()), list(grouped.keys()))

        # 2. 3-way LPT sharding isolates en_epic_20m and zh_epic_20m onto separate shards
        orig_index = {bid: i for i, bid in enumerate(grouped.keys())}
        shards = [
            t_eval._shard_conversation_groups_lpt(grouped, shard_index=si, shard_count=3)
            for si in range(3)
        ]
        shard_of_en = next(si for si, sh in enumerate(shards) if "en_epic_20m" in sh)
        shard_of_zh = next(si for si, sh in enumerate(shards) if "zh_epic_20m" in sh)
        self.assertNotEqual(shard_of_en, shard_of_zh)

        # 3. 100% disjoint book & case coverage summing to exact 40 books / 3,328 cases, preserving original order
        all_shard_books: list[str] = []
        all_shard_case_ids: list[str] = []
        shard_costs: list[float] = []
        for sh in shards:
            keys = list(sh.keys())
            self.assertEqual(keys, sorted(keys, key=lambda bid: orig_index[bid]))
            all_shard_books.extend(keys)
            s_cost = 0.0
            for bid, clist in sh.items():
                all_shard_case_ids.extend(c.case_id for c in clist)
                s_cost += len(clist) * 14.0 + t_eval._estimate_conversation_tokens(clist) / 110.0
            shard_costs.append(s_cost)
        self.assertEqual(len(all_shard_books), 40)
        self.assertEqual(set(all_shard_books), set(grouped.keys()))
        self.assertEqual(len(all_shard_case_ids), 3328)
        self.assertEqual(len(set(all_shard_case_ids)), 3328)
        # All 3 shards are non-empty and reasonably balanced (max/min ratio < 4x despite 200x book-size skew)
        self.assertTrue(all(len(sh) >= 1 for sh in shards))
        self.assertLess(max(shard_costs) / max(1.0, min(shard_costs)), 4.0)

        # 4. Raw-text token estimator distinguishes ZH vs EN cleanly when metadata lacks estimated_tokens
        zh_case = ExternalMemoryCase(
            benchmark="novelbench_20m_zh_en_v2",
            case_id="zh_raw_0",
            conversation_id="zh_raw",
            category="factual_recall",
            sessions=(SessionBlock(session_id="s0", timestamp="ch1", text="长夜星河剑影" * 100),),
            query="q?",
            expected_answer="a",
        )
        en_case = ExternalMemoryCase(
            benchmark="novelbench_20m_zh_en_v2",
            case_id="en_raw_0",
            conversation_id="en_raw",
            category="factual_recall",
            sessions=(SessionBlock(session_id="s0", timestamp="ch1", text="stormy harbor " * 100),),
            query="q?",
            expected_answer="a",
        )
        self.assertGreater(t_eval._estimate_conversation_tokens([zh_case]), 400)
        self.assertGreater(t_eval._estimate_conversation_tokens([en_case]), 250)

        # 5. Invalid shard indices/counts fail fast with ValueError
        with self.assertRaises(ValueError):
            t_eval._shard_conversation_groups_lpt(grouped, shard_index=3, shard_count=3)
        with self.assertRaises(ValueError):
            t_eval._shard_conversation_groups_lpt(grouped, shard_index=-1, shard_count=3)
        with self.assertRaises(ValueError):
            t_eval._shard_conversation_groups_lpt(grouped, shard_index=0, shard_count=0)


if __name__ == "__main__":
    unittest.main()
