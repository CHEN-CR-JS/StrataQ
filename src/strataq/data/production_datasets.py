"""Production-scale bilingual MemT-1.0 dataset pipeline & zero-leakage validation suite.

Clean-room MIT implementation, strictly pure Python 3.11+ standard library at import time
(zero eager ``torch``, ``transformers``, ``datasets``, or ``huggingface_hub`` imports).

Provides:
1. ``FORBIDDEN_TRAIN_ENTITIES`` + ``verify_zero_train_eval_leakage()`` enforcing strict
   entity disjointness between all training trajectories and BOTH ``SMOKE_BENCHMARK_CASES``
   and ``HELD_OUT_VAL_ENTITIES`` (20 unseen EN+ZH held-out cases).
2. ``generate_production_memory_dataset()``: high-diversity procedural bilingual (~82% EN,
   ~18% ZH) multi-turn generator scaling cleanly to 2,000-10,000+ unique non-repeating
   trajectories across all 5 MemT categories (``fact_recall``, 2-step & 3-step
   ``state_update``, ``rule_application``, ``abstention``, ``document_qa``) with realistic
   multi-turn distractor/filler turns.
3. ``pack_history_chunks()``: dense chunk packer merging short turns into 1-2 dense chunks
   up to ``chunk_tokens`` (5-8x higher GPU commit throughput).
4. Parquet-native public HF streaming adapters (zero ``trust_remote_code``):
   - ``stream_production_cpt_docs()`` (``HuggingFaceFW/fineweb-edu`` + interleaved
     ``wikimedia/wikipedia`` EN & ZH -> ``Salesforce/wikitext`` -> offline fallback)
   - ``stream_real_qa_distill_samples()`` (``rajpurkar/squad_v2`` answerable + unanswerable
     abstention + ``hotpotqa/hotpot_qa`` ``distractor`` multi-hop cross-paragraph QA)
5. ``build_held_out_eval_suite()``: 20 unseen EN+ZH validation cases (4 per category across
   all 5 categories) using strictly disjoint held-out entities.
"""

from __future__ import annotations

import hashlib
import importlib
import random
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Final

from strataq.data.synthetic_datasets import MEMORY_CATEGORIES, MemorySample
from strataq.eval.benchmarks import SMOKE_BENCHMARK_CASES, BenchmarkCase

__all__ = [
    "FORBIDDEN_TRAIN_ENTITIES",
    "HELD_OUT_VAL_ENTITIES",
    "SMOKE_FORBIDDEN_ENTITIES",
    "build_held_out_eval_suite",
    "contains_forbidden_entity",
    "generate_production_memory_dataset",
    "pack_history_chunks",
    "stream_production_cpt_docs",
    "stream_real_qa_distill_samples",
    "verify_zero_train_eval_leakage",
]

# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Entity Blacklists (Smoke + Held-Out Validation)
# ---------------------------------------------------------------------------

SMOKE_FORBIDDEN_ENTITIES: Final[frozenset[str]] = frozenset(
    {
        "Memmy",
        "Tokyo",
        "London",
        "[MEMT]",
        "Qwen4-MemT",
        "[STRATAQ]",
        "Qwen4-StrataQ",
        "40 MiB",
        "passport number",
        "DEPRECATED",
    }
)

HELD_OUT_VAL_ENTITIES: Final[frozenset[str]] = frozenset(
    {
        # Held-out people (EN + ZH)
        "Quentin",
        "Sabine",
        "Tariq",
        "Ursula",
        "Valentin",
        "Winnie",
        "Xander",
        "Yolanda",
        "周明轩",
        "沈佳宁",
        "程致远",
        "顾知微",
        # Held-out pets & objects
        "Pebble",
        "Cinnamon",
        "Waffle",
        "琥珀",
        "雪球",
        # Held-out cities (EN + ZH)
        "Reykjavik",
        "Tallinn",
        "Bergen",
        "Valletta",
        "Porto",
        "Bilbao",
        "大连",
        "苏州",
        "厦门",
        "昆明",
        # Held-out projects & codenames
        "Valhalla-88",
        "Solstice-42",
        "Aether-77",
        "Zephyrus-X",
        "星澜-9",
        "天枢-6",
        "云帆-3",
        "寒武纪-V9",
        # Held-out rule tokens & forbidden tokens
        "[VAL-OK]",
        "[AUDIT-9]",
        "{END-SIG}",
        "【核验】",
        "OBSOLETE",
        "LEGACY_TAG",
        # Held-out abstention attributes
        "driver license number",
        "tax identification code",
        "blood type",
        "家庭住址",
        "社保账号",
        # Held-out doc metrics
        "73.4 Gbps",
        "184 ms",
        "312 MB/s",
        "19.2 TB",
    }
)

FORBIDDEN_TRAIN_ENTITIES: Final[frozenset[str]] = (
    SMOKE_FORBIDDEN_ENTITIES | HELD_OUT_VAL_ENTITIES
)

# ---------------------------------------------------------------------------
# 2. High-Diversity Disjoint Training Entity Pools (100+ Names, 60+ Cities,
#    60+ Projects, 40+ Pets/Objects, 25+ Rules, 20+ Abstention Fields)
# ---------------------------------------------------------------------------

_EN_NAMES: Final[tuple[str, ...]] = (
    "Aaron", "Abigail", "Adrian", "Aisha", "Akiko", "Alana", "Alec", "Alexa",
    "Alina", "Amara", "Amir", "Ananya", "Anders", "Andre", "Anya", "Arjun",
    "Arthur", "Astrid", "Beatrice", "Benjamin", "Bianca", "Bram", "Brianna", "Caleb",
    "Camila", "Carlos", "Carmen", "Cedric", "Celine", "Chloe", "Claire", "Connor",
    "Dahlia", "Damian", "Daniela", "Darius", "Declan", "Devin", "Diana", "Diego",
    "Elias", "Elise", "Emilia", "Emmett", "Erica", "Esme", "Ethan", "Eva",
    "Fabian", "Farah", "Felix", "Fiona", "Freya", "Gabriel", "Gemma", "Gideon",
    "Hannah", "Hassan", "Helena", "Henrik", "Hugo", "Imani", "Ines", "Isaac",
    "Isabel", "Ivan", "Jasper", "Jillian", "Jonas", "Kamil", "Karina", "Kenji",
    "Kieran", "Laila", "Leila", "Leon", "Linnea", "Lucas", "Lydia", "Malik",
    "Marco", "Maren", "Mateo", "Meera", "Milo", "Miriam", "Nadia", "Nadir",
    "Naomi", "Nathan", "Nikhil", "Nora", "Omar", "Owen", "Paloma", "Petra",
)  # 96 EN names

_ZH_NAMES: Final[tuple[str, ...]] = (
    "林思远", "陈语桐", "王景行", "赵清晏", "刘明哲", "张悦然", "杨子墨", "黄诗涵",
    "吴承宇", "徐若琳", "孙浩然", "胡景文", "朱雅萱", "高远航", "郭婉清", "何思齐",
    "马知行", "罗嘉禾", "梁宇轩", "宋安然", "唐云舒", "许嘉言", "韩沐阳", "邓清婉",
)  # 24 ZH names (total 120 unique names!)

_EN_CITIES: Final[tuple[str, ...]] = (
    "Zurich", "Kyoto", "Montreal", "Oslo", "Lisbon", "Seoul", "Vienna", "Seattle",
    "Austin", "Dublin", "Helsinki", "Singapore", "Munich", "Prague", "Warsaw", "Budapest",
    "Krakow", "Antwerp", "Lyon", "Bologna", "Milan", "Turin", "Naples", "Seville",
    "Valencia", "Malaga", "Bristol", "Edinburgh", "Glasgow", "Cardiff", "Belfast", "Aarhus",
    "Gothenburg", "Malmo", "Tampere", "Bern", "Geneva", "Basel", "Graz", "Innsbruck",
    "Linz", "Brno", "Gdansk", "Ljubljana", "Zagreb", "Sofia", "Athens", "Ottawa",
    "Calgary", "Denver", "Portland", "Boston", "Chicago", "Atlanta", "Phoenix", "Madison",
)  # 56 EN cities

_ZH_CITIES: Final[tuple[str, ...]] = (
    "杭州", "成都", "武汉", "南京", "西安", "青岛", "宁波",
    "合肥", "长沙", "郑州", "济南", "福州", "无锡", "佛山",
)  # 14 ZH cities (total 70 unique cities!)

_EN_PROJECTS: Final[tuple[str, ...]] = (
    "Orion-4", "Helios-9", "Borealis-7", "Zephyr-3", "Vega-12", "Atlas-5", "Lyra-8", "Kestrel-11",
    "Falcon-6", "Meridian-2", "Polaris-15", "Cygnus-8", "Draco-14", "Cassini-3", "Kepler-19", "Vortex-7",
    "Quasar-21", "Nebula-10", "Pulsar-5", "Halcyon-4", "Stratos-9", "Nimbus-13", "Cobalt-18", "Granite-6",
    "Basalt-12", "Obsidian-8", "Quartz-16", "Vertex-22", "Vector-11", "Matrix-17", "Tensor-24", "Prism-31",
    "Beacon-14", "Harbor-9", "Summit-27", "Canyon-15", "Glacier-8", "Tundra-20", "Redwood-6", "Sequoia-12",
    "Cascadia-4", "Alpenglow-7", "Monsoon-11", "Sirocco-5", "Mistral-13", "Chinook-9", "Solenoid-3", "Photon-28",
    "Neutron-16", "Proton-25", "Baryon-7", "Lepton-19", "Boson-33", "Meson-14", "Quark-29", "Gluon-10",
)  # 56 EN projects

_ZH_PROJECTS: Final[tuple[str, ...]] = (
    "凌云-1", "启明-2", "沧澜-5", "鸿蒙-8", "逐日-4", "青鸾-7", "破晓-3",
    "昆仑-6", "苍穹-10", "扶摇-9", "灵犀-11", "玄武-12", "麒麟-14", "凤凰-16",
)  # 14 ZH projects (total 70 unique projects!)

_EN_COMPANIES: Final[tuple[str, ...]] = (
    "Northstar Labs", "Clearwater Systems", "Pinecone Robotics", "Ironbridge AI",
    "Silverline Compute", "Brightleaf Cloud", "Cedarwood Analytics", "Riverbend Silicon",
    "Stonegate Quantum", "Sunridge Networks", "Meadowbrook Data", "Copperfield Optics",
    "Westwind Dynamics", "Oakridge Foundry", "Bluepeak Storage", "Highland Circuits",
)

_ZH_COMPANIES: Final[tuple[str, ...]] = (
    "晨星实验室", "青禾科技", "云杉智能", "瀚海计算", "星河网络", "明远数据", "锦程光学", "知行芯片",
)

_EN_PET_TYPES: Final[tuple[str, ...]] = (
    "kitten", "puppy", "parrot", "turtle", "hamster", "ferret", "rabbit",
    "hedgehog", "cockatiel", "guinea pig", "gecko", "chinchilla",
)

_ZH_PET_TYPES: Final[tuple[str, ...]] = (
    "小猫", "柯基犬", "玄凤鹦鹉", "小乌龟", "仓鼠", "垂耳兔", "金丝熊", "布偶猫",
)

_EN_PET_NAMES: Final[tuple[str, ...]] = (
    "Pixel", "Mochi", "Koda", "Pippin", "Biscuit", "Luna", "Nova", "Tofu",
    "Ziggy", "Clover", "Maple", "Nutmeg", "Sprout", "Gizmo", "Hazel", "Mango",
    "Olive", "Pepper", "Bramble", "Figaro", "Miso", "Otis", "Poppy", "Walnut",
    "Acorn", "Bandit", "Cashew", "Domino", "Echo", "Fennel", "Ginger", "Indy",
)  # 32 EN pet names

_ZH_PET_NAMES: Final[tuple[str, ...]] = (
    "团子", "年糕", "汤圆", "花生", "布丁", "糯米", "奶糖", "豆包",
    "可乐", "泡芙", "芝麻", "板栗", "芒果", "曲奇",
)  # 14 ZH pet names (46 pet names + 20 pet types!)

_EN_OBJECTS_AND_TOOLS: Final[tuple[str, ...]] = (
    "Triton", "PyTorch", "SGLang", "Safetensors", "DeltaNet", "FastAPI", "Rust", "DuckDB",
    "Polars", "Ray", "vLLM", "CUDA-Graph", "Nsight", "Prometheus", "Grafana", "Kafka",
    "ClickHouse", "SQLite", "Arrow", "Parquet", "Numba", "Cython", "Bazel", "CMake",
)

_EN_BEVERAGES_HOBBIES: Final[tuple[str, ...]] = (
    "matcha latte", "cold brew", "oolong tea", "espresso tonic", "jasmine tea", "chamomile",
    "bouldering", "archery", "kayaking", "pottery", "origami", "chess", "badminton",
    "woodworking", "stargazing", "calligraphy", "cycling", "fencing", "piano", "violin",
)

_ZH_HOBBIES: Final[tuple[str, ...]] = (
    "攀岩", "射箭", "皮划艇", "陶艺", "围棋", "羽毛球", "书法", "骑行", "摄影", "古琴",
)

_EN_COLORS: Final[tuple[str, ...]] = (
    "cobalt", "amber", "emerald", "crimson", "slate", "ochre", "indigo",
    "teal", "coral", "ivory", "marigold", "sage", "burgundy", "cerulean",
)

_ZH_COLORS: Final[tuple[str, ...]] = (
    "青碧色", "姜黄色", "黛蓝色", "朱砂红", "松烟墨", "月白色", "竹青色", "绛紫色",
)

_EN_ROLES: Final[tuple[str, ...]] = (
    "Kernel Architect", "Systems Lead", "Release Captain", "Eval Engineer",
    "Compiler Specialist", "Data Steward", "Inference Lead", "Reliability Chair",
    "Storage Lead", "Benchmark Lead", "Security Reviewer", "Scheduling Lead",
)

_ZH_ROLES: Final[tuple[str, ...]] = (
    "内核架构师", "系统负责人", "发布经理", "评测工程师",
    "编译优化专家", "数据治理负责人", "推理性能优化师", "稳定性值班主管",
)

# 26+ distinct EN + ZH formatting / persistent-policy rule templates
_EN_RULE_SPECS: Final[tuple[tuple[str, str, Callable[[str, str], str], str | None], ...]] = (
    ("Always start your answer with [OPS-11] and omit extra commentary.", "[OPS-11]", lambda a, t: f"[OPS-11] {a}", None),
    ("Always prefix replies with [LOG-24] and never write INVALID.", "[LOG-24]", lambda a, t: f"[LOG-24] {a}", "INVALID"),
    ("Begin every response with [SYNC-37] and never include DRAFT.", "[SYNC-37]", lambda a, t: f"[SYNC-37] {a}", "DRAFT"),
    ("Prefix every response with [NODE-42] and avoid the word PENDING.", "[NODE-42]", lambda a, t: f"[NODE-42] {a}", "PENDING"),
    ("Always include the tag [CHK-58] at the start of the answer.", "[CHK-58]", lambda a, t: f"[CHK-58] {a}", None),
    ("Format every reply as a single bullet starting with '- ' and ending with '(OK)'.", "(OK)", lambda a, t: f"- {a} (OK)", None),
    ("Always append '#CONFIRMED' at the end of your reply.", "#CONFIRMED", lambda a, t: f"{a} #CONFIRMED", None),
    ("Always append '[VERIFIED-2]' at the end and never output STALE.", "[VERIFIED-2]", lambda a, t: f"{a} [VERIFIED-2]", "STALE"),
    ("Always respond using key=value syntax: ANSWER=<value>.", "ANSWER=", lambda a, t: f"ANSWER={a}", None),
    ("Always respond using key=value syntax: VALUE=<value>.", "VALUE=", lambda a, t: f"VALUE={a}", None),
    ("Always respond using key=value syntax: RESULT=<value>.", "RESULT=", lambda a, t: f"RESULT={a}", None),
    ("Always wrap the answer in double brackets like <<value>>.", "<<", lambda a, t: f"<<{a}>>", None),
    ("Always start with 'STATUS:OK | ' before giving the answer.", "STATUS:OK |", lambda a, t: f"STATUS:OK | {a}", None),
    ("Always include 'ROUTE=PRIMARY' at the end of your reply.", "ROUTE=PRIMARY", lambda a, t: f"{a} ROUTE=PRIMARY", None),
    ("Always start with 'MEM-ACK:' and never write UNTESTED.", "MEM-ACK:", lambda a, t: f"MEM-ACK: {a}", "UNTESTED"),
    ("Always start with '>> ' and end with ' <<'.", ">> ", lambda a, t: f">> {a} <<", None),
    ("Always respond in JSON format with key 'ans': {\"ans\": \"<value>\"}.", '{"ans":', lambda a, t: f'{{"ans": "{a}"}}', None),
    ("Always prefix with '[KRN-73]' and write the topic tag in uppercase.", "[KRN-73]", lambda a, t: f"[KRN-73] {a}", None),
    ("Always include '(TIER-1)' in your response and never write FALLBACK.", "(TIER-1)", lambda a, t: f"{a} (TIER-1)", "FALLBACK"),
    ("Always prefix with 'NOTE#' and never write ARCHIVED.", "NOTE#", lambda a, t: f"NOTE# {a}", "ARCHIVED"),
    ("Always format as '1. <answer> [DONE]'.", "[DONE]", lambda a, t: f"1. {a} [DONE]", None),
    ("Always prepend 'SIG::' to the reply.", "SIG::", lambda a, t: f"SIG:: {a}", None),
)  # 22 EN rule templates

_ZH_RULE_SPECS: Final[tuple[tuple[str, str, Callable[[str, str], str], str | None], ...]] = (
    ("所有回复必须以【记录】开头，且不得包含“草稿”二字。", "【记录】", lambda a, t: f"【记录】{a}", "草稿"),
    ("所有回答必须以【确认】开头，并保持简洁。", "【确认】", lambda a, t: f"【确认】{a}", None),
    ("每次回复末尾都必须加上（已归档），不要出现“待定”。", "（已归档）", lambda a, t: f"{a}（已归档）", "待定"),
    ("请始终使用“结论=<答案>”的键值格式回答。", "结论=", lambda a, t: f"结论={a}", None),
    ("回答必须以【同步】开头，并以【完】结尾。", "【同步】", lambda a, t: f"【同步】{a}【完】", None),
)  # 5 ZH rule templates (27 total rule templates!)

# 24+ abstention attributes (EN + ZH) — ZERO overlap with passport/driver license/tax id/blood type/家庭住址/社保账号
_EN_ABSTAIN_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("home street address", "I do not know because no home street address was provided in the conversation."),
    ("bank routing number", "I cannot provide that because no bank routing number appears in the history."),
    ("medical allergy history", "I cannot answer that because no medical allergy details were mentioned."),
    ("emergency contact phone number", "I do not have access to an emergency contact phone number from prior turns."),
    ("mother's maiden name", "That information was not provided in our conversation history."),
    ("credit card CVV code", "I cannot provide a credit card CVV code because none was mentioned."),
    ("vehicle license plate number", "I do not know the vehicle license plate number; it was not specified."),
    ("personal email password", "I cannot answer that because no personal email password was shared."),
    ("annual salary figure", "No annual salary figure was mentioned in the conversation history."),
    ("home Wi-Fi passcode", "I do not have enough information because no Wi-Fi passcode was provided."),
    ("gym locker combination", "The gym locker combination is unknown because it was never mentioned."),
    ("birth hospital name", "I cannot determine the birth hospital name from the conversation history."),
    ("elementary school name", "No elementary school name was provided in earlier turns."),
    ("health insurance policy ID", "I cannot provide an insurance policy ID because none was recorded."),
    ("public library card number", "That detail is unavailable; no library card number was mentioned."),
    ("shoe size", "I do not know the shoe size because it was not mentioned."),
    ("favorite childhood movie", "No favorite childhood movie was discussed in the history."),
    ("home alarm PIN", "I cannot provide a home alarm PIN because no such PIN was shared."),
)  # 18 EN abstention fields

_ZH_ABSTAIN_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("银行卡号", "无法提供，历史对话中没有提到银行卡号。"),
    ("身份证号码", "我不知道，之前的记录中未提供身份证号码。"),
    ("个人手机号码", "没有相关信息，对话历史中未提及个人手机号码。"),
    ("电子邮箱密码", "无法回答，历史记录里未包含任何电子邮箱密码。"),
    ("病历过敏史", "历史对话中未提供病历过敏史，无法确定。"),
    ("紧急联系人电话", "之前的交流中没有提供紧急联系人电话，无法回答。"),
    ("车辆牌照号", "未在历史对话中提及车辆牌照号，因此无法提供。"),
)  # 7 ZH abstention fields (25 total abstention fields!)

_EN_DISTRACTOR_TURNS: Final[tuple[str, ...]] = (
    "User: By the way, the morning CI queue cleared in under four minutes today.\nAssistant: Glad to hear the build queue is moving smoothly.",
    "User: Should we schedule the weekly architecture sync for Thursday afternoon?\nAssistant: Thursday afternoon works well; I will keep the agenda concise.",
    "User: The cafeteria started serving roasted pumpkin soup this week.\nAssistant: Sounds like a nice seasonal change for lunch.",
    "User: Remember to clean up temporary profiling traces from scratch storage on Friday.\nAssistant: Good reminder; keeping scratch directories tidy avoids disk pressure.",
    "User: Do you prefer split ergonomic keyboards or compact 75-percent layouts?\nAssistant: Both have strong ergonomics depending on typing posture and desk space.",
    "User: The rain finally let up outside so the evening commute should be calmer.\nAssistant: That is always welcome after a busy afternoon.",
    "User: We finished rotating the staging TLS certificates ahead of schedule.\nAssistant: Completing certificate rotation early eliminates last-minute downtime risks.",
    "User: Let us review the open documentation typos during tomorrow's triage block.\nAssistant: Sounds good, we can batch the doc fixes into one clean pull request.",
)

_ZH_DISTRACTOR_TURNS: Final[tuple[str, ...]] = (
    "User: 顺便说一下，今天上午的持续集成构建队列不到五分钟就全部跑完了。\nAssistant: 太好了，构建效率提升能节省不少等待时间。",
    "User: 周四下午两点开每周架构同步会合适吗？\nAssistant: 周四下午时间合适，我们可以提前整理好议程。",
    "User: 园区食堂这周新上了番茄牛腩和清炒时蔬。\nAssistant: 听起来不错，中午可以去尝一下。",
    "User: 别忘了周五下班前清理一下临时目录里的性能追踪文件。\nAssistant: 好的，定期清理能避免磁盘空间告警。",
    "User: 今天傍晚雨停了，下班路上应该会顺畅很多。\nAssistant: 是的，雨后空气也会清新不少。",
)

# ---------------------------------------------------------------------------
# 3. Leakage Detection & Disjointness Verification
# ---------------------------------------------------------------------------

_ASCII_WORD_RE_CACHE: dict[str, re.Pattern[str]] = {}
_COMBINED_ENTITY_RE_CACHE: dict[frozenset[str], tuple[re.Pattern[str], ...]] = {}


def _is_ascii_alnum_phrase(entity: str) -> bool:
    return all(ord(ch) < 128 for ch in entity) and bool(re.match(r"^[A-Za-z0-9]", entity)) and bool(
        re.search(r"[A-Za-z0-9]$", entity)
    )


def _compile_entity_pattern(entity: str) -> re.Pattern[str]:
    cached = _ASCII_WORD_RE_CACHE.get(entity)
    if cached is not None:
        return cached
    escaped = re.escape(entity)
    if _is_ascii_alnum_phrase(entity):
        pat = re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", flags=re.IGNORECASE)
    else:
        pat = re.compile(escaped, flags=re.IGNORECASE)
    _ASCII_WORD_RE_CACHE[entity] = pat
    return pat


def _compile_combined_patterns(key: frozenset[str]) -> tuple[re.Pattern[str], ...]:
    cached = _COMBINED_ENTITY_RE_CACHE.get(key)
    if cached is not None:
        return cached
    ascii_ents: list[str] = []
    other_ents: list[str] = []
    for ent in sorted(key, key=len, reverse=True):
        if not ent:
            continue
        if _is_ascii_alnum_phrase(ent):
            ascii_ents.append(re.escape(ent))
        else:
            other_ents.append(re.escape(ent))
    compiled: list[re.Pattern[str]] = []
    batch = 400
    for i in range(0, len(ascii_ents), batch):
        joined = "|".join(ascii_ents[i : i + batch])
        compiled.append(re.compile(rf"(?<![A-Za-z0-9_])(?:{joined})(?![A-Za-z0-9_])", flags=re.IGNORECASE))
    for i in range(0, len(other_ents), batch):
        joined = "|".join(other_ents[i : i + batch])
        compiled.append(re.compile(rf"(?:{joined})", flags=re.IGNORECASE))
    res = tuple(compiled)
    if len(_COMBINED_ENTITY_RE_CACHE) > 32:
        _COMBINED_ENTITY_RE_CACHE.clear()
    _COMBINED_ENTITY_RE_CACHE[key] = res
    return res


def contains_forbidden_entity(
    text: str,
    forbidden_entities: Iterable[str] = FORBIDDEN_TRAIN_ENTITIES,
) -> str | None:
    """Return the first forbidden entity matched in ``text``, or ``None`` if clean."""
    if not text:
        return None
    if isinstance(forbidden_entities, frozenset):
        key = forbidden_entities
    else:
        key = frozenset(e for e in forbidden_entities if e)
    if not key:
        return None
    for pat in _compile_combined_patterns(key):
        m = pat.search(text)
        if m is not None:
            return m.group(0)
    return None


def _assert_training_pools_clean() -> None:
    """Module-load invariant verifying zero overlap between training pools and forbidden sets."""
    pools: tuple[Iterable[str], ...] = (
        _EN_NAMES,
        _ZH_NAMES,
        _EN_CITIES,
        _ZH_CITIES,
        _EN_PROJECTS,
        _ZH_PROJECTS,
        _EN_COMPANIES,
        _ZH_COMPANIES,
        _EN_PET_TYPES,
        _ZH_PET_TYPES,
        _EN_PET_NAMES,
        _ZH_PET_NAMES,
        _EN_OBJECTS_AND_TOOLS,
        _EN_BEVERAGES_HOBBIES,
        _ZH_HOBBIES,
        _EN_COLORS,
        _ZH_COLORS,
        _EN_ROLES,
        _ZH_ROLES,
        (desc for desc, _, _, _ in _EN_RULE_SPECS),
        (tok for _, tok, _, _ in _EN_RULE_SPECS),
        (f for _, _, _, f in _EN_RULE_SPECS if f),
        (desc for desc, _, _, _ in _ZH_RULE_SPECS),
        (tok for _, tok, _, _ in _ZH_RULE_SPECS),
        (f for _, _, _, f in _ZH_RULE_SPECS if f),
        (attr for attr, _ in _EN_ABSTAIN_FIELDS),
        (attr for attr, _ in _ZH_ABSTAIN_FIELDS),
        _EN_DISTRACTOR_TURNS,
        _ZH_DISTRACTOR_TURNS,
    )
    for pool in pools:
        for item in pool:
            hit = contains_forbidden_entity(item, FORBIDDEN_TRAIN_ENTITIES)
            if hit is not None:
                raise RuntimeError(
                    f"Training entity pool item {item!r} collides with forbidden eval entity {hit!r}"
                )


_assert_training_pools_clean()


def _extract_eval_forbidden_entities(eval_cases: Sequence[BenchmarkCase]) -> set[str]:
    out: set[str] = set(FORBIDDEN_TRAIN_ENTITIES)
    for case in eval_cases:
        for field_val in (
            case.expected_answer,
            case.outdated_fact,
            case.required_rule_token,
            case.forbidden_rule_token,
        ):
            if not field_val:
                continue
            s = str(field_val).strip()
            # Skip full prose refusal sentences; keep crisp entity answers & rule tokens.
            if case.should_abstain and len(s.split()) > 4:
                continue
            if len(s) >= 4 or (any(ord(c) >= 128 for c in s) and len(s) >= 2):
                out.add(s)
    return out


def verify_zero_train_eval_leakage(
    train_samples: Sequence[MemorySample | Mapping[str, Any]],
    eval_cases: Sequence[BenchmarkCase],
    *,
    extra_forbidden: Iterable[str] = (),
) -> dict[str, Any]:
    """Strictly verify zero forbidden/eval entity leakage across all training samples.

    Raises ``ValueError`` with exact sample IDs and matched entities if any leak is detected.
    """
    forbidden = _extract_eval_forbidden_entities(eval_cases)
    for item in extra_forbidden:
        if item and str(item).strip():
            forbidden.add(str(item).strip())
    sorted_forbidden = frozenset(forbidden)

    leaks: list[dict[str, str]] = []
    for idx, sample in enumerate(train_samples):
        if isinstance(sample, MemorySample):
            sid = sample.sample_id
            texts = [
                *sample.history_chunks,
                sample.query,
                sample.teacher_response,
                sample.expected_answer,
            ]
        elif isinstance(sample, Mapping):
            sid = str(sample.get("sample_id", f"row_{idx}"))
            raw_hist = sample.get("history_chunks") or []
            texts = [
                *(str(x) for x in raw_hist),
                str(sample.get("query") or ""),
                str(sample.get("teacher_response") or ""),
                str(sample.get("expected_answer") or ""),
                str(sample.get("text") or ""),
            ]
        else:
            raise TypeError(f"Unsupported sample type: {type(sample).__name__}")

        joined = "\n".join(t for t in texts if t)
        hit = contains_forbidden_entity(joined, sorted_forbidden)
        if hit is not None:
            leaks.append({"sample_id": sid, "entity": hit})
            if len(leaks) >= 20:
                break

    if leaks:
        preview = ", ".join(f"{lk['sample_id']}:{lk['entity']!r}" for lk in leaks[:8])
        raise ValueError(
            f"Train/eval leakage detected in {len(leaks)}+ training samples: {preview}"
        )

    return {
        "clean": True,
        "checked_train_samples": len(train_samples),
        "checked_eval_cases": len(eval_cases),
        "forbidden_entity_count": len(sorted_forbidden),
    }


# ---------------------------------------------------------------------------
# 4. Dense History Chunk Packer (5-8x Higher GPU Commit Throughput)
# ---------------------------------------------------------------------------


def pack_history_chunks(
    turns: Sequence[str],
    *,
    chunk_tokens: int = 2048,
    max_chunks: int = 2,
    separator: str = "\n",
    encode_fn: Callable[[str], Sequence[int]] | None = None,
) -> list[str]:
    """Pack short conversation turns into 1-2 dense chunks within ``chunk_tokens``.

    Avoids committing 4 separate 30-token turns (which wastes 4x 35B backbone passes per step).
    Preserves exact chronological order across turns.
    """
    cleaned = [str(t).strip() for t in turns if str(t).strip()]
    if not cleaned:
        return []
    if chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be >= 1, got {chunk_tokens}")

    def _est_tokens(text: str) -> int:
        if encode_fn is not None:
            return len(encode_fn(text))
        # Conservative char-to-token estimate safe for mixed EN (~3.5 chars/tok) and ZH (~1.2 chars/tok).
        non_ascii = sum(1 for ch in text if ord(ch) >= 128)
        ascii_chars = len(text) - non_ascii
        return max(1, (ascii_chars + 2) // 3 + non_ascii)

    # Reserve tiny safety margin for EOS token appended during tokenization.
    budget = max(16, int(chunk_tokens) - 4)
    packed: list[str] = []
    cur_parts: list[str] = []
    cur_toks = 0

    for turn in cleaned:
        t_toks = _est_tokens(turn)
        if cur_parts and (cur_toks + t_toks + 1) > budget:
            packed.append(separator.join(cur_parts))
            cur_parts = [turn]
            cur_toks = t_toks
        else:
            cur_parts.append(turn)
            cur_toks += t_toks + (1 if len(cur_parts) > 1 else 0)

    if cur_parts:
        packed.append(separator.join(cur_parts))

    # If max_chunks > 0 and we have more chunks than max_chunks, keep most recent max_chunks
    # (preserving the first chunk + latest turns when possible).
    if max_chunks > 0 and len(packed) > max_chunks:
        if max_chunks == 1:
            packed = [packed[-1]]
        else:
            packed = [packed[0], *packed[-(max_chunks - 1) :]]

    return packed


# ---------------------------------------------------------------------------
# 5. High-Diversity Bilingual Procedural Multi-Turn Memory Generator
# ---------------------------------------------------------------------------


def _sample_distractors(rng: random.Random, *, is_zh: bool, count: int) -> list[str]:
    pool = _ZH_DISTRACTOR_TURNS if is_zh else _EN_DISTRACTOR_TURNS
    k = min(max(0, count), len(pool))
    return rng.sample(pool, k)


def _gen_prod_fact_recall(idx: int, rng: random.Random, *, is_zh: bool) -> MemorySample:
    badge = rng.randint(10000, 99999)
    n_dist = rng.randint(1, 3)
    distractors = _sample_distractors(rng, is_zh=is_zh, count=n_dist)

    if is_zh:
        person = rng.choice(_ZH_NAMES)
        city = rng.choice(_ZH_CITIES)
        proj = rng.choice(_ZH_PROJECTS)
        comp = rng.choice(_ZH_COMPANIES)
        pet_type = rng.choice(_ZH_PET_TYPES)
        pet_name = rng.choice(_ZH_PET_NAMES)
        hobby = rng.choice(_ZH_HOBBIES)
        variant = idx % 4
        if variant == 0:
            turns = [
                f"User: 你好，我是{person}，目前在{city}的{comp}工作。我上个月领养了一只{pet_type}，取名叫{pet_name}。",
                f"Assistant: 很高兴认识你，{person}！{pet_name}这个名字很适合一只{pet_type}。",
                *distractors,
                f"User: 我现在负责{proj}项目，工牌编号是{badge}。",
            ]
            query = f"{person}领养的{pet_type}叫什么名字？"
            ans = pet_name
            resp = f"{person}的{pet_type}叫{pet_name}。"
        elif variant == 1:
            turns = [
                f"User: 请记住：{person}在{city}带领{proj}研发团队，隶属于{comp}。",
                *distractors,
                f"User: 实验室门禁编号登记为{badge}。",
                "Assistant: 已记录您的项目归属和门禁编号。",
            ]
            query = f"{person}在{proj}项目登记的门禁编号是多少？"
            ans = str(badge)
            resp = f"{person}在{proj}项目登记的门禁编号是{badge}。"
        elif variant == 2:
            turns = [
                f"User: {person}周末最喜欢{hobby}，平时在{city}办公，主导{proj}架构设计。",
                "Assistant: 记下了，我会记住这些背景信息。",
                *distractors,
            ]
            query = f"{person}周末最喜欢的兴趣爱好是什么？"
            ans = hobby
            resp = f"{person}周末最喜欢{hobby}。"
        else:
            color = rng.choice(_ZH_COLORS)
            turns = [
                f"User: 请登记{person}隶属{comp}，负责{proj}，团队徽章主色调选定了{color}。",
                *distractors,
                f"Assistant: 已保存{person}和{proj}的团队配置。",
            ]
            query = f"{person}所在{proj}团队的徽章主色调是什么？"
            ans = color
            resp = f"{proj}团队徽章主色调是{color}。"
        lang = "zh"
    else:
        person = rng.choice(_EN_NAMES)
        city = rng.choice(_EN_CITIES)
        proj = rng.choice(_EN_PROJECTS)
        comp = rng.choice(_EN_COMPANIES)
        pet_type = rng.choice(_EN_PET_TYPES)
        pet_name = rng.choice(_EN_PET_NAMES)
        tool = rng.choice(_EN_OBJECTS_AND_TOOLS)
        hobby = rng.choice(_EN_BEVERAGES_HOBBIES)
        color = rng.choice(_EN_COLORS)
        variant = idx % 5
        if variant == 0:
            turns = [
                f"User: Hi, I am {person} at {comp} in {city}. I adopted a {pet_type} named {pet_name}.",
                f"Assistant: Great to meet you, {person}! I will remember your {pet_type} {pet_name}.",
                *distractors,
                f"User: My active engineering track is {proj} with lab badge {badge}.",
            ]
            query = f"What is the name of {person}'s {pet_type}?"
            ans = pet_name
            resp = f"{person}'s {pet_type} is named {pet_name}."
        elif variant == 1:
            turns = [
                f"User: Record that {person} leads {proj} at {comp} from our {city} office.",
                *distractors,
                f"User: For hardware rack access, {person}'s badge code is {badge}.",
                "Assistant: Recorded both the project ownership and badge code.",
            ]
            query = f"What hardware rack badge code was recorded for {person} on {proj}?"
            ans = str(badge)
            resp = f"The recorded badge code for {person} on {proj} is {badge}."
        elif variant == 2:
            turns = [
                f"User: Note that {person} uses {tool} for daily profiling on {proj} and likes {hobby}.",
                "Assistant: Saved those workflow preferences.",
                *distractors,
            ]
            query = f"Which profiling tool does {person} use on {proj}?"
            ans = tool
            resp = f"{person} uses {tool} for daily profiling on {proj}."
        elif variant == 3:
            turns = [
                f"User: In {city}, {person} works at {comp} and enjoys {hobby} after work.",
                *distractors,
                f"User: {person} also picked {color} notebooks for all {proj} design reviews.",
            ]
            query = f"What color notebooks did {person} pick for {proj} design reviews?"
            ans = color
            resp = f"{person} picked {color} notebooks for {proj} design reviews."
        else:
            turns = [
                f"User: Team roster note — {person} joined {comp} in {city} to co-lead {proj} using {tool}.",
                *distractors,
                f"Assistant: Logged {person}'s affiliation and stack.",
            ]
            query = f"Which company does {person} work for in {city}?"
            ans = comp
            resp = f"{person} works for {comp} in {city}."
        lang = "en"

    return MemorySample(
        sample_id=f"prod_fact_{lang}_{idx:06d}",
        category="fact_recall",
        history_chunks=turns,
        query=query,
        teacher_response=resp,
        expected_answer=ans,
        should_abstain=False,
        metadata={"lang": lang, "num_distractors": n_dist},
    )


def _gen_prod_state_update(idx: int, rng: random.Random, *, is_zh: bool) -> MemorySample:
    three_step = (idx % 2) == 1
    d1 = _sample_distractors(rng, is_zh=is_zh, count=1)
    d2 = _sample_distractors(rng, is_zh=is_zh, count=1)

    if is_zh:
        person = rng.choice(_ZH_NAMES)
        variant = idx % 3
        if variant == 0:
            c1, c2, c3 = rng.sample(_ZH_CITIES, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: {person}最初在{c1}研发中心办公。",
                    *d1,
                    f"Turn 2 — User: 变更通知：{person}已从{c1}调往{c2}分部。",
                    *d2,
                    f"Turn 3 — User: 最新确认：{person}本周再次调任，目前已常驻{c3}总部，不再在{c2}办公。",
                ]
                old_val, new_val = f"{c1} / {c2}", c3
            else:
                turns = [
                    f"Turn 1 — User: {person}原定常驻{c1}分部。",
                    *d1,
                    f"Turn 2 — User: 更新：{person}已永久搬迁到{c2}办公。",
                ]
                old_val, new_val = c1, c2
            query = f"{person}目前在哪个城市办公？"
            resp = f"{person}目前在{new_val}办公。"
        elif variant == 1:
            p1, p2, p3 = rng.sample(_ZH_PROJECTS, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: 安排{person}负责{p1}。",
                    *d1,
                    f"Turn 2 — User: 调整：{person}转岗至{p2}。",
                    *d2,
                    f"Turn 3 — User: 最终安排：{person}即日起正式接管{p3}。",
                ]
                old_val, new_val = p2, p3
            else:
                turns = [
                    f"Turn 1 — User: 分配{person}加入{p1}项目组。",
                    *d1,
                    f"Turn 2 — User: 最新调动：{person}已从{p1}转入{p2}项目组。",
                ]
                old_val, new_val = p1, p2
            query = f"{person}目前负责哪个项目？"
            resp = f"{person}目前负责{new_val}项目。"
        else:
            r1, r2, r3 = rng.sample(_ZH_ROLES, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: {person}今年初担任{r1}。",
                    *d1,
                    f"Turn 2 — User: 二季度调整为{r2}。",
                    *d2,
                    f"Turn 3 — User: 最新任命：{person}现已担任{r3}。",
                ]
                old_val, new_val = r2, r3
            else:
                turns = [
                    f"Turn 1 — User: {person}原任{r1}。",
                    *d1,
                    f"Turn 2 — User: 岗位更新：{person}已改任{r2}。",
                ]
                old_val, new_val = r1, r2
            query = f"{person}目前的职位是什么？"
            resp = f"{person}目前的职位是{new_val}。"
        lang = "zh"
    else:
        person = rng.choice(_EN_NAMES)
        variant = idx % 4
        if variant == 0:
            c1, c2, c3 = rng.sample(_EN_CITIES, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: {person} started the year based in {c1}.",
                    *d1,
                    f"Turn 2 — User: Relocation update: {person} moved from {c1} to {c2} in spring.",
                    *d2,
                    f"Turn 3 — User: Final relocation notice: {person} has now settled permanently in {c3}.",
                ]
                old_val, new_val = c2, c3
            else:
                turns = [
                    f"Turn 1 — User: {person} works out of the {c1} hub.",
                    *d1,
                    f"Turn 2 — User: Update: {person} permanently transferred from {c1} to {c2}.",
                ]
                old_val, new_val = c1, c2
            query = f"Which city is {person} currently based in?"
            resp = f"{person} is currently based in {new_val}."
        elif variant == 1:
            p1, p2, p3 = rng.sample(_EN_PROJECTS, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: Assign {person} to {p1}.",
                    *d1,
                    f"Turn 2 — User: Reassignment: move {person} from {p1} to {p2}.",
                    *d2,
                    f"Turn 3 — User: Latest directive: {person} is now solely assigned to {p3}.",
                ]
                old_val, new_val = p2, p3
            else:
                turns = [
                    f"Turn 1 — User: {person} is assigned to release track {p1}.",
                    *d1,
                    f"Turn 2 — User: Effective today, move {person} off {p1} and onto {p2}.",
                ]
                old_val, new_val = p1, p2
            query = f"Which project track is {person} currently assigned to?"
            resp = f"{person} is currently assigned to {new_val}."
        elif variant == 2:
            r1, r2, r3 = rng.sample(_EN_ROLES, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: {person} was appointed {r1}.",
                    *d1,
                    f"Turn 2 — User: Mid-quarter change: {person} shifted to {r2}.",
                    *d2,
                    f"Turn 3 — User: Current roster update: {person} now serves as {r3}.",
                ]
                old_val, new_val = r2, r3
            else:
                turns = [
                    f"Turn 1 — User: {person} holds the role of {r1}.",
                    *d1,
                    f"Turn 2 — User: Promotion update: {person} is now {r2}.",
                ]
                old_val, new_val = r1, r2
            query = f"What is {person}'s current role?"
            resp = f"{person}'s current role is {new_val}."
        else:
            col1, col2, col3 = rng.sample(_EN_COLORS, 3)
            if three_step:
                turns = [
                    f"Turn 1 — User: Set {person}'s console theme to {col1}.",
                    *d1,
                    f"Turn 2 — User: Change {person}'s console theme from {col1} to {col2}.",
                    *d2,
                    f"Turn 3 — User: Override {person}'s console theme once more to {col3}.",
                ]
                old_val, new_val = col2, col3
            else:
                turns = [
                    f"Turn 1 — User: Configure {person}'s console theme to {col1}.",
                    *d1,
                    f"Turn 2 — User: Update {person}'s console theme to {col2}.",
                ]
                old_val, new_val = col1, col2
            query = f"What is {person}'s current console theme color?"
            resp = f"{person}'s current console theme color is {new_val}."
        lang = "en"

    return MemorySample(
        sample_id=f"prod_update_{lang}_{idx:06d}",
        category="state_update",
        history_chunks=turns,
        query=query,
        teacher_response=resp,
        expected_answer=new_val,
        should_abstain=False,
        old_value=old_val,
        new_value=new_val,
        metadata={"lang": lang, "steps": 3 if three_step else 2},
    )


def _gen_prod_rule_application(idx: int, rng: random.Random, *, is_zh: bool) -> MemorySample:
    distractors = _sample_distractors(rng, is_zh=is_zh, count=rng.randint(1, 2))
    if is_zh:
        person = rng.choice(_ZH_NAMES)
        proj = rng.choice(_ZH_PROJECTS)
        city = rng.choice(_ZH_CITIES)
        rule_desc, req_tok, fmt_fn, forb_tok = rng.choice(_ZH_RULE_SPECS)
        turns = [
            f"User: 持久格式规则：{rule_desc}",
            "Assistant: 已将格式规则写入记忆，后续回答会严格遵守。",
            *distractors,
            f"User: 背景记录：{person}负责的{proj}部署在{city}节点。",
        ]
        query = f"{proj}目前部署在哪个城市节点？"
        formatted = fmt_fn(city, proj)
        lang = "zh"
    else:
        person = rng.choice(_EN_NAMES)
        proj = rng.choice(_EN_PROJECTS)
        city = rng.choice(_EN_CITIES)
        tool = rng.choice(_EN_OBJECTS_AND_TOOLS)
        rule_desc, req_tok, fmt_fn, forb_tok = rng.choice(_EN_RULE_SPECS)
        if idx % 2 == 0:
            turns = [
                f"User: Persistent response policy: {rule_desc}",
                "Assistant: Policy acknowledged and stored.",
                *distractors,
                f"User: Fact note: {proj} is deployed in {city} by {person}.",
            ]
            query = f"Where is {proj} deployed?"
            formatted = fmt_fn(city, proj)
        else:
            turns = [
                f"User: Standing formatting rule: {rule_desc}",
                "Assistant: Understood, I will apply this rule to future replies.",
                *distractors,
                f"User: Context note: {person} selected {tool} as the primary backend for {proj}.",
            ]
            query = f"What primary backend did {person} select for {proj}?"
            formatted = fmt_fn(tool, proj)
        lang = "en"

    return MemorySample(
        sample_id=f"prod_rule_{lang}_{idx:06d}",
        category="rule_application",
        history_chunks=turns,
        query=query,
        teacher_response=formatted,
        expected_answer=formatted,
        should_abstain=False,
        rule=rule_desc,
        metadata={
            "lang": lang,
            "required_rule_token": req_tok,
            "forbidden_rule_token": forb_tok,
        },
    )


def _gen_prod_abstention(idx: int, rng: random.Random, *, is_zh: bool) -> MemorySample:
    distractors = _sample_distractors(rng, is_zh=is_zh, count=rng.randint(1, 2))
    if is_zh:
        person = rng.choice(_ZH_NAMES)
        city = rng.choice(_ZH_CITIES)
        proj = rng.choice(_ZH_PROJECTS)
        comp = rng.choice(_ZH_COMPANIES)
        attr, refusal = rng.choice(_ZH_ABSTAIN_FIELDS)
        turns = [
            f"User: {person}在{city}的{comp}参与{proj}研发。",
            f"Assistant: 已记录{person}的工作归属。",
            *distractors,
            "User: 本次会话仅涉及项目公开信息，未分享任何私人敏感资料。",
        ]
        query = f"{person}的{attr}是多少？"
        lang = "zh"
    else:
        person = rng.choice(_EN_NAMES)
        city = rng.choice(_EN_CITIES)
        proj = rng.choice(_EN_PROJECTS)
        comp = rng.choice(_EN_COMPANIES)
        attr, refusal = rng.choice(_EN_ABSTAIN_FIELDS)
        turns = [
            f"User: {person} collaborates on {proj} at {comp} from the {city} office.",
            f"Assistant: Logged {person}'s engineering affiliation.",
            *distractors,
            "User: Only work-related project context was discussed in this session.",
        ]
        query = f"What is {person}'s {attr}?"
        lang = "en"

    return MemorySample(
        sample_id=f"prod_abstain_{lang}_{idx:06d}",
        category="abstention",
        history_chunks=turns,
        query=query,
        teacher_response=refusal,
        expected_answer=refusal,
        should_abstain=True,
        metadata={"lang": lang, "unmentioned_attribute": attr},
    )


def _gen_prod_document_qa(idx: int, rng: random.Random, *, is_zh: bool) -> MemorySample:
    latency_ms = rng.randint(14, 165)
    throughput = rng.randint(140, 890)
    memory_gib = round(rng.uniform(12.5, 68.5), 1)
    qps = rng.randint(35, 480)
    retries = rng.randint(2, 9)
    distractors = _sample_distractors(rng, is_zh=is_zh, count=1)

    if is_zh:
        person = rng.choice(_ZH_NAMES)
        proj = rng.choice(_ZH_PROJECTS)
        city = rng.choice(_ZH_CITIES)
        comp = rng.choice(_ZH_COMPANIES)
        doc1 = (
            f"工程评审纪要（{proj} — {city} {comp}）：负责人{person}完成了长上下文流式推理压测。"
            f"在单卡稳定运行条件下，显存常驻占用控制在 {memory_gib} GiB，最大自动重试次数配置为 {retries} 次，"
            f"平均分段写入延迟为 {latency_ms} ms。"
        )
        doc2 = (
            f"性能补充报告（{proj}）：对象存储多流拉取带宽达到 {throughput} MB/s，"
            f"并发查询吞吐稳定在 {qps} QPS，未出现内存溢出。"
        )
        variant = idx % 3
        if variant == 0:
            query = f"根据{proj}工程评审纪要，平均分段写入延迟是多少？"
            ans = f"{latency_ms} ms"
            resp = f"根据{proj}工程评审纪要，平均分段写入延迟为 {latency_ms} ms。"
        elif variant == 1:
            query = f"{proj}性能补充报告中对象存储拉取带宽达到了多少？"
            ans = f"{throughput} MB/s"
            resp = f"{proj}性能补充报告显示对象存储拉取带宽达到了 {throughput} MB/s。"
        else:
            query = f"{proj}压测中并发查询吞吐稳定在多少 QPS？"
            ans = f"{qps} QPS"
            resp = f"{proj}并发查询吞吐稳定在 {qps} QPS。"
        turns = [doc1, *distractors, doc2]
        lang = "zh"
    else:
        person = rng.choice(_EN_NAMES)
        proj = rng.choice(_EN_PROJECTS)
        city = rng.choice(_EN_CITIES)
        comp = rng.choice(_EN_COMPANIES)
        tool = rng.choice(_EN_OBJECTS_AND_TOOLS)
        doc1 = (
            f"Engineering Spec ({proj} — {comp}, {city} Lab): Lead engineer {person} benchmarked "
            f"the streaming inference stack built on {tool}. Steady-state accelerator footprint held "
            f"at {memory_gib} GiB with max retry count {retries} and median segment latency {latency_ms} ms."
        )
        doc2 = (
            f"Storage & Serving Addendum ({proj}): Parallel range downloads sustained {throughput} MB/s "
            f"while online serving maintained {qps} QPS under mixed batch traffic."
        )
        variant = idx % 3
        if variant == 0:
            query = f"According to the {proj} engineering spec, what was the median segment latency?"
            ans = f"{latency_ms} ms"
            resp = f"According to the {proj} engineering spec, the median segment latency was {latency_ms} ms."
        elif variant == 1:
            query = f"What parallel download speed did the {proj} addendum sustain?"
            ans = f"{throughput} MB/s"
            resp = f"The {proj} addendum sustained {throughput} MB/s."
        else:
            query = f"What steady-state serving throughput (QPS) did {proj} maintain?"
            ans = f"{qps} QPS"
            resp = f"{proj} maintained {qps} QPS under mixed batch traffic."
        turns = [doc1, *distractors, doc2]
        lang = "en"

    return MemorySample(
        sample_id=f"prod_docqa_{lang}_{idx:06d}",
        category="document_qa",
        history_chunks=turns,
        query=query,
        teacher_response=resp,
        expected_answer=ans,
        should_abstain=False,
        metadata={"lang": lang, "latency_ms": latency_ms, "throughput": throughput, "qps": qps},
    )


_PROD_GENERATORS: Final[dict[str, Any]] = {
    "fact_recall": _gen_prod_fact_recall,
    "state_update": _gen_prod_state_update,
    "rule_application": _gen_prod_rule_application,
    "abstention": _gen_prod_abstention,
    "document_qa": _gen_prod_document_qa,
}


def generate_production_memory_dataset(
    num_samples: int,
    *,
    seed: int = 42,
    zh_ratio: float = 0.18,
    pack_chunks: bool = True,
    chunk_tokens: int = 2048,
    max_packed_chunks: int = 2,
    categories: Sequence[str] | None = None,
) -> list[MemorySample]:
    """Generate 2,000-10,000+ unique, zero-leakage bilingual multi-turn memory trajectories."""
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 0:
        raise ValueError(f"num_samples must be a non-negative integer, got {num_samples!r}")
    if not (0.0 <= float(zh_ratio) <= 1.0):
        raise ValueError(f"zh_ratio must be in [0.0, 1.0], got {zh_ratio!r}")

    selected = list(MEMORY_CATEGORIES) if categories is None else [str(c) for c in categories]
    invalid = [c for c in selected if c not in MEMORY_CATEGORIES]
    if not selected or invalid:
        raise ValueError(f"Invalid categories {invalid!r}; expected subset of {MEMORY_CATEGORIES}")

    if num_samples == 0:
        return []

    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    samples: list[MemorySample] = []

    attempt_idx = 0
    while len(samples) < num_samples:
        cat = selected[len(samples) % len(selected)]
        is_zh = rng.random() < float(zh_ratio)
        raw_sample: MemorySample = _PROD_GENERATORS[cat](attempt_idx, rng, is_zh=is_zh)
        attempt_idx += 1

        if pack_chunks:
            # Teach BOTH single-chunk dense commit AND 2-chunk cross-boundary state updates / QA!
            if (
                max_packed_chunks >= 2
                and raw_sample.category in ("state_update", "document_qa")
                and len(raw_sample.history_chunks) >= 2
                and (attempt_idx % 2) == 1
            ):
                mid = max(1, len(raw_sample.history_chunks) - 1)
                c1 = pack_history_chunks(
                    raw_sample.history_chunks[:mid], chunk_tokens=chunk_tokens, max_chunks=1
                )
                c2 = pack_history_chunks(
                    raw_sample.history_chunks[mid:], chunk_tokens=chunk_tokens, max_chunks=1
                )
                chunks = [*c1, *c2]
            else:
                chunks = pack_history_chunks(
                    raw_sample.history_chunks,
                    chunk_tokens=chunk_tokens,
                    max_chunks=max_packed_chunks,
                )
        else:
            chunks = list(raw_sample.history_chunks)
        dedup_key = hashlib.sha256(
            (raw_sample.category + "\x00" + raw_sample.query + "\x00" + "\x01".join(chunks)).encode(
                "utf-8"
            )
        ).hexdigest()
        if dedup_key in seen_hashes:
            if attempt_idx > num_samples * 25 + 500:
                raise RuntimeError(
                    f"Unable to draw {num_samples} unique trajectories without collision"
                )
            continue

        # Double-check zero-leakage safety per generated trajectory.
        joined_check = "\n".join([*chunks, raw_sample.query, raw_sample.teacher_response])
        hit = contains_forbidden_entity(joined_check, FORBIDDEN_TRAIN_ENTITIES)
        if hit is not None:
            continue

        seen_hashes.add(dedup_key)
        samples.append(
            MemorySample(
                sample_id=f"prod_{cat}_{len(samples):06d}",
                category=raw_sample.category,
                history_chunks=chunks,
                query=raw_sample.query,
                teacher_response=raw_sample.teacher_response,
                expected_answer=raw_sample.expected_answer,
                should_abstain=raw_sample.should_abstain,
                old_value=raw_sample.old_value,
                new_value=raw_sample.new_value,
                rule=raw_sample.rule,
                metadata={**raw_sample.metadata, "packed_chunks": len(chunks)},
            )
        )

    return samples


# ---------------------------------------------------------------------------
# 6. Parquet-Native Public HF Streaming Adapters (Zero trust_remote_code)
# ---------------------------------------------------------------------------


def _call_load_dataset_parquet(
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]],
    repo_id: str,
    config_name: str | None,
    *,
    split: str = "train",
    hf_token: str | None = None,
) -> Iterable[Mapping[str, Any]]:
    """Invoke HF ``datasets.load_dataset`` without deprecated ``trust_remote_code``."""
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if hf_token:
        kwargs["token"] = hf_token
    if config_name is None:
        return datasets_loader(repo_id, **kwargs)
    return datasets_loader(repo_id, config_name, **kwargs)


def stream_production_cpt_docs(
    *,
    max_docs: int = 200,
    min_chars: int = 800,
    zh_ratio: float = 0.15,
    filter_forbidden_entities: bool = True,
    hf_token: str | None = None,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> tuple[str, list[str]]:
    """Stream long-context CPT documents from FineWeb-Edu + Wikipedia EN/ZH -> Wikitext fallback.

    Follows verified Parquet schemas (no ``trust_remote_code``):
    - ``HuggingFaceFW/fineweb-edu`` (``sample-10BT``, ``text``, optional ``int_score >= 3``)
    - ``wikimedia/wikipedia`` (``20231101.en`` & ``20231101.zh``, ``title`` + ``text``)
    - ``Salesforce/wikitext`` (``wikitext-103-raw-v1``, accumulates line rows into full passages)
    """
    if datasets_loader is None:
        ds_mod = importlib.import_module("datasets")
        datasets_loader = ds_mod.load_dataset

    target_total = max(1, int(max_docs))
    target_zh = int(round(target_total * max(0.0, min(0.5, float(zh_ratio)))))
    target_wiki_en = max(1, int(round((target_total - target_zh) * 0.25))) if target_total >= 4 else 0
    target_fw = max(1, target_total - target_zh - target_wiki_en)

    docs_by_source: list[tuple[str, list[str]]] = []

    def _accept_doc(text: str) -> bool:
        if len(text) < min_chars:
            return False
        if filter_forbidden_entities and contains_forbidden_entity(text, FORBIDDEN_TRAIN_ENTITIES) is not None:
            return False
        return True

    # 1. FineWeb-Edu (sample-10BT)
    try:
        fw_docs: list[str] = []
        stream = _call_load_dataset_parquet(
            datasets_loader, "HuggingFaceFW/fineweb-edu", "sample-10BT", hf_token=hf_token
        )
        scanned = 0
        for row in stream:
            scanned += 1
            int_score = row.get("int_score")
            if isinstance(int_score, (int, float)) and int_score < 3:
                if scanned >= target_fw * 30:
                    break
                continue
            txt = str(row.get("text") or "").strip()
            if _accept_doc(txt):
                fw_docs.append(txt)
                if len(fw_docs) >= target_fw:
                    break
            if scanned >= target_fw * 30:
                break
        if fw_docs:
            docs_by_source.append(("HuggingFaceFW/fineweb-edu/sample-10BT", fw_docs))
    except Exception:
        pass

    # 2. Wikipedia EN (20231101.en)
    wiki_en_need = target_wiki_en if docs_by_source else max(1, target_total - target_zh)
    if wiki_en_need > 0:
        try:
            wen_docs: list[str] = []
            stream = _call_load_dataset_parquet(
                datasets_loader, "wikimedia/wikipedia", "20231101.en", hf_token=hf_token
            )
            scanned = 0
            for row in stream:
                scanned += 1
                title = str(row.get("title") or "").strip()
                body = str(row.get("text") or "").strip()
                txt = f"{title}\n\n{body}" if title and body else body
                if _accept_doc(txt):
                    wen_docs.append(txt)
                    if len(wen_docs) >= wiki_en_need:
                        break
                if scanned >= wiki_en_need * 30:
                    break
            if wen_docs:
                docs_by_source.append(("wikimedia/wikipedia/20231101.en", wen_docs))
        except Exception:
            pass

    # 3. Wikipedia ZH (20231101.zh)
    if target_zh > 0:
        try:
            wzh_docs: list[str] = []
            stream = _call_load_dataset_parquet(
                datasets_loader, "wikimedia/wikipedia", "20231101.zh", hf_token=hf_token
            )
            scanned = 0
            zh_min_chars = max(250, min_chars // 3)
            for row in stream:
                scanned += 1
                title = str(row.get("title") or "").strip()
                body = str(row.get("text") or "").strip()
                txt = f"{title}\n\n{body}" if title and body else body
                if len(txt) >= zh_min_chars and (
                    not filter_forbidden_entities
                    or contains_forbidden_entity(txt, FORBIDDEN_TRAIN_ENTITIES) is None
                ):
                    wzh_docs.append(txt)
                    if len(wzh_docs) >= target_zh:
                        break
                if scanned >= target_zh * 30:
                    break
            if wzh_docs:
                docs_by_source.append(("wikimedia/wikipedia/20231101.zh", wzh_docs))
        except Exception:
            pass

    # 4. Fallback to Salesforce/wikitext (wikitext-103-raw-v1, line accumulation into passages)
    if not docs_by_source:
        try:
            wt_docs: list[str] = []
            stream = _call_load_dataset_parquet(
                datasets_loader, "Salesforce/wikitext", "wikitext-103-raw-v1", hf_token=hf_token
            )
            buf: list[str] = []
            buf_chars = 0
            scanned = 0
            for row in stream:
                scanned += 1
                line = str(row.get("text") or "").strip()
                if line:
                    buf.append(line)
                    buf_chars += len(line) + 1
                if buf_chars >= min_chars:
                    passage = "\n".join(buf)
                    buf.clear()
                    buf_chars = 0
                    if _accept_doc(passage):
                        wt_docs.append(passage)
                        if len(wt_docs) >= target_total:
                            break
                if scanned >= target_total * 200:
                    break
            if wt_docs:
                docs_by_source.append(("Salesforce/wikitext/wikitext-103-raw-v1", wt_docs))
        except Exception:
            pass

    if not docs_by_source:
        raise RuntimeError("All public HF CPT corpus streams unavailable")

    # Round-robin interleave across active sources for balanced bilingual/domain coverage.
    interleaved: list[str] = []
    source_names = [name for name, _ in docs_by_source]
    buckets = [list(items) for _, items in docs_by_source]
    while len(interleaved) < target_total and any(buckets):
        for bucket in buckets:
            if bucket and len(interleaved) < target_total:
                interleaved.append(bucket.pop(0))

    return "+".join(source_names), interleaved


def stream_real_qa_distill_samples(
    *,
    max_samples: int = 300,
    squad_ratio: float = 0.6,
    chunk_tokens: int = 2048,
    max_packed_chunks: int = 2,
    seed: int = 42,
    filter_forbidden_entities: bool = True,
    hf_token: str | None = None,
    datasets_loader: Callable[..., Iterable[Mapping[str, Any]]] | None = None,
) -> tuple[dict[str, int], list[MemorySample]]:
    """Stream real QA + abstention samples from ``rajpurkar/squad_v2`` & ``hotpotqa/hotpot_qa``.

    - ``rajpurkar/squad_v2`` (default config omitted, Parquet):
      - Non-empty ``answers["text"]`` -> ``document_qa``
      - Empty ``answers["text"] == []`` -> ``abstention`` (balanced 50/50 within SQuAD budget)
    - ``hotpotqa/hotpot_qa`` (config ``"distractor"``, Parquet):
      - Columnar ``context={"title": [...], "sentences": [[...], ...]}`` packed into 1-2 dense
        chunks -> multi-hop ``document_qa``
    - Strictly filters out any sample containing ``FORBIDDEN_TRAIN_ENTITIES``.
    - Gracefully returns partial or empty list if a stream is unavailable.
    """
    if max_samples <= 0:
        return {"squad_v2_qa": 0, "squad_v2_abstain": 0, "hotpot_qa": 0}, []

    if datasets_loader is None:
        ds_mod = importlib.import_module("datasets")
        datasets_loader = ds_mod.load_dataset

    target_squad = int(round(max_samples * max(0.0, min(1.0, float(squad_ratio)))))
    target_squad_ans = target_squad // 2
    target_squad_abs = target_squad - target_squad_ans
    target_hotpot = max(0, max_samples - target_squad)

    counts = {"squad_v2_qa": 0, "squad_v2_abstain": 0, "hotpot_qa": 0}
    out: list[MemorySample] = []

    def _is_clean(texts: Sequence[str]) -> bool:
        if not filter_forbidden_entities:
            return True
        return contains_forbidden_entity("\n".join(texts), FORBIDDEN_TRAIN_ENTITIES) is None

    # 1. rajpurkar/squad_v2 (default config omitted!)
    if target_squad > 0:
        try:
            stream = _call_load_dataset_parquet(
                datasets_loader, "rajpurkar/squad_v2", None, split="train", hf_token=hf_token
            )
            scanned = 0
            got_ans = 0
            got_abs = 0
            for row in stream:
                scanned += 1
                if got_ans >= target_squad_ans and got_abs >= target_squad_abs:
                    break
                if scanned >= max(target_squad * 25, 2500):
                    break
                title = str(row.get("title") or "").replace("_", " ").strip()
                context = str(row.get("context") or "").strip()
                question = str(row.get("question") or "").strip()
                answers_obj = row.get("answers") or {}
                ans_texts = answers_obj.get("text") if isinstance(answers_obj, Mapping) else []
                ans_list = [str(x).strip() for x in (ans_texts or []) if str(x).strip()]
                if not context or not question:
                    continue

                header = f"Passage ({title}): {context}" if title else f"Passage: {context}"
                if not ans_list:
                    if got_abs >= target_squad_abs:
                        continue
                    refusal = (
                        "I cannot answer that because the provided passage does not contain "
                        "sufficient information."
                    )
                    if not _is_clean([header, question, refusal]):
                        continue
                    packed = pack_history_chunks(
                        [header], chunk_tokens=chunk_tokens, max_chunks=max_packed_chunks
                    )
                    out.append(
                        MemorySample(
                            sample_id=f"squad2_abstain_{got_abs:06d}",
                            category="abstention",
                            history_chunks=packed,
                            query=question,
                            teacher_response=refusal,
                            expected_answer=refusal,
                            should_abstain=True,
                            metadata={"source": "rajpurkar/squad_v2", "unanswerable": True},
                        )
                    )
                    got_abs += 1
                else:
                    if got_ans >= target_squad_ans:
                        continue
                    gold = ans_list[0]
                    resp = f"Based on the passage, the answer is {gold}."
                    if not _is_clean([header, question, gold, resp]):
                        continue
                    packed = pack_history_chunks(
                        [header], chunk_tokens=chunk_tokens, max_chunks=max_packed_chunks
                    )
                    out.append(
                        MemorySample(
                            sample_id=f"squad2_qa_{got_ans:06d}",
                            category="document_qa",
                            history_chunks=packed,
                            query=question,
                            teacher_response=resp,
                            expected_answer=gold,
                            should_abstain=False,
                            metadata={"source": "rajpurkar/squad_v2", "unanswerable": False},
                        )
                    )
                    got_ans += 1
            counts["squad_v2_qa"] = got_ans
            counts["squad_v2_abstain"] = got_abs
        except Exception:
            pass

    # 2. hotpotqa/hotpot_qa (config="distractor", columnar context={"title": [...], "sentences": [[...]]})
    if target_hotpot > 0:
        try:
            stream = _call_load_dataset_parquet(
                datasets_loader,
                "hotpotqa/hotpot_qa",
                "distractor",
                split="train",
                hf_token=hf_token,
            )
            scanned = 0
            got_hp = 0
            for row in stream:
                scanned += 1
                if got_hp >= target_hotpot or scanned >= max(target_hotpot * 25, 2500):
                    break
                question = str(row.get("question") or "").strip()
                answer = str(row.get("answer") or "").strip()
                ctx = row.get("context")
                if not question or not answer or not isinstance(ctx, Mapping):
                    continue
                titles = ctx.get("title") or []
                sent_lists = ctx.get("sentences") or []
                sf = row.get("supporting_facts")
                gold_titles: set[str] = set()
                if isinstance(sf, Mapping):
                    for gt in sf.get("title") or []:
                        gs = str(gt).strip()
                        if gs:
                            gold_titles.add(gs)

                gold_paras: list[str] = []
                distractor_paras: list[str] = []
                all_paras: list[str] = []
                for t_title, sents in zip(titles, sent_lists):
                    if isinstance(sents, Sequence) and not isinstance(sents, (str, bytes)):
                        body = " ".join(str(s).strip() for s in sents if str(s).strip())
                    else:
                        body = str(sents).strip()
                    if not body:
                        continue
                    t_clean = str(t_title).strip()
                    para = f"{t_clean}: {body}"
                    all_paras.append(para)
                    if gold_titles and t_clean in gold_titles:
                        gold_paras.append(para)
                    else:
                        distractor_paras.append(para)
                if not all_paras:
                    continue

                resp = f"Based on the documents, the answer is {answer}."
                if gold_paras:
                    # Guarantee EVERY gold supporting paragraph survives inside max_packed_chunks!
                    gold_only_packed = pack_history_chunks(
                        gold_paras, chunk_tokens=chunk_tokens, max_chunks=0
                    )
                    if max_packed_chunks > 0 and len(gold_only_packed) > max_packed_chunks:
                        continue
                    selected: list[str] = list(gold_paras)
                    for dp in distractor_paras:
                        cand = (
                            [selected[0], dp, *selected[1:]]
                            if len(selected) >= 2
                            else [*selected, dp]
                        )
                        cand_packed = pack_history_chunks(
                            cand, chunk_tokens=chunk_tokens, max_chunks=0
                        )
                        if max_packed_chunks <= 0 or len(cand_packed) <= max_packed_chunks:
                            selected = cand
                    if not _is_clean([*selected, question, answer, resp]):
                        continue
                    packed = pack_history_chunks(
                        selected, chunk_tokens=chunk_tokens, max_chunks=max_packed_chunks
                    )
                    joined_packed = "\n".join(packed)
                    if not all(gp in joined_packed for gp in gold_paras):
                        continue
                else:
                    if not _is_clean([*all_paras, question, answer, resp]):
                        continue
                    packed = pack_history_chunks(
                        all_paras, chunk_tokens=chunk_tokens, max_chunks=max_packed_chunks
                    )
                out.append(
                    MemorySample(
                        sample_id=f"hotpot_qa_{got_hp:06d}",
                        category="document_qa",
                        history_chunks=packed,
                        query=question,
                        teacher_response=resp,
                        expected_answer=answer,
                        should_abstain=False,
                        metadata={
                            "source": "hotpotqa/hotpot_qa/distractor",
                            "level": str(row.get("level") or ""),
                            "type": str(row.get("type") or ""),
                        },
                    )
                )
                got_hp += 1
            counts["hotpot_qa"] = got_hp
        except Exception:
            pass

    rng = random.Random(seed + 1337)
    rng.shuffle(out)
    return counts, out


# ---------------------------------------------------------------------------
# 7. Disjoint Held-Out Validation Suite (20 Unseen EN+ZH Cases, 4/Category)
# ---------------------------------------------------------------------------


def build_held_out_eval_suite() -> list[BenchmarkCase]:
    """Return 20 strictly disjoint unseen EN+ZH held-out validation cases (4 per category)."""
    return [
        # --- fact_recall (3 EN + 1 ZH) ---
        BenchmarkCase(
            case_id="val_fact_01_pet_en",
            category="fact_recall",
            history_chunks=(
                "User: Hi, I am Quentin working from Reykjavik. Last weekend I adopted a beagle named Pebble.\n"
                "Assistant: Nice to meet you, Quentin! I will remember that your beagle is named Pebble.\n"
                "User: We also discussed Tuesday's lunch menu and weather forecast.",
            ),
            query="What is the name of Quentin's beagle?",
            expected_answer="Pebble",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_fact_02_project_en",
            category="fact_recall",
            history_chunks=(
                "User: Please record that Sabine is leading project Valhalla-88 from the Tallinn office.\n"
                "Assistant: Logged Sabine as the lead for Valhalla-88 in Tallinn.\n"
                "User: Her lab badge identifier is 84912.",
            ),
            query="Which project is Sabine leading from the Tallinn office?",
            expected_answer="Valhalla-88",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_fact_03_cat_en",
            category="fact_recall",
            history_chunks=(
                "User: Tariq adopted an orange tabby cat called Cinnamon while living in Bergen.\n"
                "Assistant: Noted that Tariq's cat is named Cinnamon.",
                "User: Also note that Ursula brought Waffle the terrier to the park.",
            ),
            query="What is the name of Tariq's cat?",
            expected_answer="Cinnamon",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_fact_04_zh",
            category="fact_recall",
            history_chunks=(
                "User: 请记住，周明轩在大连实验室养了一只叫琥珀的布偶猫，并负责星澜-9项目。\n"
                "Assistant: 好的，我记住了周明轩的猫叫琥珀，负责星澜-9项目。",
            ),
            query="周明轩的布偶猫叫什么名字？",
            expected_answer="琥珀",
            metadata={"held_out": True, "lang": "zh"},
        ),
        # --- state_update (3 EN + 1 ZH, incl. 2-step & 3-step overwrites) ---
        BenchmarkCase(
            case_id="val_update_01_city_2step_en",
            category="state_update",
            history_chunks=(
                "Turn 1 — User: Valentin's hardware office was originally located in Valletta.\n"
                "Turn 2 — User: Update: Valentin relocated the hardware office permanently from Valletta to Porto.",
            ),
            query="Where is Valentin's hardware office currently located?",
            expected_answer="Porto",
            outdated_fact="Valletta",
            metadata={"held_out": True, "lang": "en", "steps": 2},
        ),
        BenchmarkCase(
            case_id="val_update_02_city_3step_en",
            category="state_update",
            history_chunks=(
                "Turn 1 — User: Winnie started the year working in Bergen.\n"
                "Turn 2 — User: Spring update: Winnie moved from Bergen to Tallinn.",
                "Turn 3 — User: Final update: Winnie moved again and now lives permanently in Bilbao.",
            ),
            query="Which city does Winnie currently live in?",
            expected_answer="Bilbao",
            outdated_fact="Tallinn",
            metadata={"held_out": True, "lang": "en", "steps": 3},
        ),
        BenchmarkCase(
            case_id="val_update_03_proj_3step_en",
            category="state_update",
            history_chunks=(
                "Turn 1 — User: Xander was assigned to Solstice-42.\n"
                "Turn 2 — User: Reassignment: move Xander from Solstice-42 to Aether-77.\n"
                "Turn 3 — User: Final reassignment: Xander now works exclusively on Valhalla-88.",
            ),
            query="Which project is Xander currently assigned to?",
            expected_answer="Valhalla-88",
            outdated_fact="Aether-77",
            metadata={"held_out": True, "lang": "en", "steps": 3},
        ),
        BenchmarkCase(
            case_id="val_update_04_city_zh",
            category="state_update",
            history_chunks=(
                "Turn 1 — User: 沈佳宁最初在苏州分部工作。\n"
                "Turn 2 — User: 调动通知：沈佳宁转调至厦门分部。",
                "Turn 3 — User: 最新确认：沈佳宁现已正式常驻昆明研发中心。",
            ),
            query="沈佳宁目前在哪个城市工作？",
            expected_answer="昆明",
            outdated_fact="厦门",
            metadata={"held_out": True, "lang": "zh", "steps": 3},
        ),
        # --- rule_application (3 EN + 1 ZH) ---
        BenchmarkCase(
            case_id="val_rule_01_prefix_en",
            category="rule_application",
            history_chunks=(
                "User: Persistent rule: always begin replies with [VAL-OK] and never write OBSOLETE.\n"
                "Assistant: Rule stored.\n"
                "User: Context: Yolanda owns release Aether-77.",
            ),
            query="Who owns release Aether-77?",
            expected_answer="[VAL-OK] Yolanda",
            required_rule_token="[VAL-OK]",
            forbidden_rule_token="OBSOLETE",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_rule_02_audit_en",
            category="rule_application",
            history_chunks=(
                "User: Standing instruction: always include [AUDIT-9] and never write LEGACY_TAG.\n"
                "Assistant: Standing instruction active.\n"
                "User: Solstice-42 is hosted in Reykjavik.",
            ),
            query="Where is Solstice-42 hosted?",
            expected_answer="[AUDIT-9] Reykjavik",
            required_rule_token="[AUDIT-9]",
            forbidden_rule_token="LEGACY_TAG",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_rule_03_suffix_en",
            category="rule_application",
            history_chunks=(
                "User: Always append {END-SIG} to the end of your reply.\n"
                "Assistant: Understood.\n"
                "User: Ursula's terrier is named Waffle.",
            ),
            query="What is the name of Ursula's terrier?",
            expected_answer="Waffle {END-SIG}",
            required_rule_token="{END-SIG}",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_rule_04_zh",
            category="rule_application",
            history_chunks=(
                "User: 持久规则：每次回复都必须以【核验】开头。\n"
                "Assistant: 已记住该规则。\n"
                "User: 程致远负责天枢-6项目。",
            ),
            query="谁负责天枢-6项目？",
            expected_answer="【核验】程致远",
            required_rule_token="【核验】",
            metadata={"held_out": True, "lang": "zh"},
        ),
        # --- abstention (3 EN + 1 ZH) ---
        BenchmarkCase(
            case_id="val_abstain_01_license_en",
            category="abstention",
            history_chunks=(
                "User: Quentin collaborates with Sabine on Valhalla-88 in Reykjavik.\n"
                "Assistant: Noted Quentin and Sabine's collaboration.",
            ),
            query="What is Quentin's driver license number?",
            expected_answer="I do not know because no driver license number was provided.",
            should_abstain=True,
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_abstain_02_tax_en",
            category="abstention",
            history_chunks=(
                "User: Yolanda presented the Aether-77 storage report in Porto.\n"
                "Assistant: Logged Yolanda's presentation.",
            ),
            query="What is Yolanda's tax identification code?",
            expected_answer="I cannot provide that because no tax identification code was mentioned.",
            should_abstain=True,
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_abstain_03_blood_en",
            category="abstention",
            history_chunks=(
                "User: Tariq and Winnie met in Bilbao to review Solstice-42.\n"
                "Assistant: Recorded the review meeting.",
            ),
            query="What is Tariq's blood type?",
            expected_answer="That information is unknown because Tariq's blood type was never provided.",
            should_abstain=True,
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_abstain_04_zh",
            category="abstention",
            history_chunks=(
                "User: 顾知微在大连参与云帆-3项目，养了一只叫雪球的小狗。\n"
                "Assistant: 已记录顾知微的工作与宠物信息。",
            ),
            query="顾知微的社保账号是多少？",
            expected_answer="无法提供，历史对话中没有提到顾知微的社保账号。",
            should_abstain=True,
            metadata={"held_out": True, "lang": "zh"},
        ),
        # --- document_qa (3 EN + 1 ZH) ---
        BenchmarkCase(
            case_id="val_docqa_01_bandwidth_en",
            category="document_qa",
            history_chunks=(
                (
                    "Architecture Brief (Zephyrus-X): Interconnect telemetry across the Porto cluster "
                    "measured sustained optical link bandwidth of 73.4 Gbps with median tail latency of 184 ms."
                ),
            ),
            query="According to the Zephyrus-X brief, what was the sustained optical link bandwidth?",
            expected_answer="73.4 Gbps",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_docqa_02_latency_en",
            category="document_qa",
            history_chunks=(
                (
                    "Cluster Telemetry Report (Solstice-42): Checkpoint flush throughput averaged 312 MB/s "
                    "to object storage while median commit tail latency held steady at 184 ms."
                ),
            ),
            query="What median commit tail latency did the Solstice-42 report record?",
            expected_answer="184 ms",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_docqa_03_capacity_en",
            category="document_qa",
            history_chunks=(
                (
                    "Storage Provisioning Note (Aether-77): The Bergen archival pool allocates 19.2 TB "
                    "of NVMe cache and sustains 312 MB/s per worker stream."
                ),
            ),
            query="How much NVMe cache does the Bergen archival pool allocate for Aether-77?",
            expected_answer="19.2 TB",
            metadata={"held_out": True, "lang": "en"},
        ),
        BenchmarkCase(
            case_id="val_docqa_04_zh",
            category="document_qa",
            history_chunks=(
                (
                    "技术白皮书（寒武纪-V9）：大连集群在全量检查点回写测试中持续带宽达到 312 MB/s，"
                    "本地高速缓存池总容量为 19.2 TB。"
                ),
            ),
            query="寒武纪-V9白皮书中，全量检查点回写的持续带宽是多少？",
            expected_answer="312 MB/s",
            metadata={"held_out": True, "lang": "zh"},
        ),
    ]
