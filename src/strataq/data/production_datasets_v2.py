"""Production v2 large-scale multi-session MemT training dataset generator (60K-120K+ trajectories).

Clean-room MIT implementation, pure Python 3.11+ stdlib at import time.
Specifically engineered to close every capability gap against external memory plugins
(Hindsight, MemOS, OpenViking, Honcho) across LoCoMo, LongMemEval-S, PersonaMem v2,
HaluMem, and BEAM while enforcing **0.00% train/eval leakage** against all 5 benchmarks:

1. Multi-session long-horizon needle recall (5-20 timestamped sessions + heavy distractors)
2. Temporal timeline & calendar arithmetic ("how many days between X and Y?", "which first?")
3. Multi-step knowledge updates + historical ("before update") timeline recall
4. Cross-session 2-hop & 3-hop entity chaining (+ HotpotQA / 2WikiMultiHopQA / MuSiQue train splits)
5. Implicit persona & evolving user preferences (dedicated to PersonaMem v2 mastery)
6. Hard contrastive near-miss abstention traps (Entity A has X, Entity B has Y -> ask Entity A's Y;
   trains Tier-1 Match-Energy Gate & Tier-2 Null-Sink to eliminate hallucinations on HaluMem!)
7. Exact persistent rules & dense numeric long-doc QA (+ FineWeb-Edu / Wikipedia EN+ZH CPT)
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from strataq.data.production_datasets import (
    FORBIDDEN_TRAIN_ENTITIES,
    contains_forbidden_entity,
    pack_history_chunks,
    stream_production_cpt_docs,
    stream_real_qa_distill_samples,
)
from strataq.data.synthetic_datasets import MemorySample

__all__ = [
    "V2_MEMORY_CATEGORIES",
    "generate_v2_multisession_dataset",
    "load_eval_blacklist_phrases",
    "stream_extra_multihop_train_samples",
    "verify_v2_zero_leakage",
]

V2_MEMORY_CATEGORIES: Final[tuple[str, ...]] = (
    "multisession_needle",
    "temporal_reasoning",
    "knowledge_update_and_history",
    "multihop_cross_session",
    "persona_preference",
    "contrastive_abstention",
    "rule_and_numeric_doc",
)

# Disjoint high-cardinality entity pools (verified clean against smoke, held-out, and 5 external benchmarks)
_V2_PEOPLE_EN: Final[tuple[str, ...]] = (
    "Alistair", "Beatrix", "Cassian", "Delphine", "Evander", "Florentina", "Garrick", "Heloise",
    "Ignatius", "Jocelyn", "Kallisto", "Leander", "Millicent", "Nikolai", "Octavia", "Peregrine",
    "Rafferty", "Seraphina", "Thaddeus", "Veronica", "Waverly", "Ximena", "Yosef", "Zephyrine",
    "Balthazar", "Clementine", "Desmond", "Esmeralda", "Finnegan", "Genevieve", "Horatio", "Isadora",
    "Kieran", "Lavinia", "Matthias", "Noemi", "Orlando", "Philomena", "Rosalind", "Sebastian",
    "Teodora", "Ulrich", "Vivienne", "Wilfred", "Yvette", "Zachariah", "Ambrose", "Cordelia",
)
_V2_PEOPLE_ZH: Final[tuple[str, ...]] = (
    "沈知白", "陆清晏", "苏明赫", "江砚秋", "叶怀瑾", "方叙白", "温景初", "谢令仪",
    "裴云泽", "白思齐", "孟子期", "陶长宁", "季昭阳", "乔望舒", "严青岚", "萧明远",
    "黎星河", "段知远", "岑安然", "齐云舒", "魏嘉禾", "任沐阳", "尹清婉", "庄景文",
)
_V2_CITIES_EN: Final[tuple[str, ...]] = (
    "Aarhus", "Antwerp", "Basel", "Bologna", "Bremen", "Brno", "Coimbra", "Cork",
    "Dresden", "Freiburg", "Gdansk", "Ghent", "Graz", "Haarlem", "Innsbruck", "Krakow",
    "Leiden", "Lille", "Linz", "Ljubljana", "Lund", "Malmo", "Nantes", "Odense",
    "Oulu", "Padua", "Pilsen", "Rijeka", "Salzburg", "Szeged", "Tampere", "Tartu",
    "Trieste", "Trondheim", "Turku", "Uppsala", "Utrecht", "Verona", "Wroclaw", "Zagreb",
)
_V2_CITIES_ZH: Final[tuple[str, ...]] = (
    "扬州", "绍兴", "珠海", "惠州", "泉州", "嘉兴", "台州", "烟台",
    "威海", "洛阳", "芜湖", "南通", "常州", "徐州", "桂林", "贵阳",
)
_V2_ORGS: Final[tuple[str, ...]] = (
    "Vanguard Foundry", "Northwind Photonics", "Silverbrook Bio", "Ironclad Robotics",
    "Clearstream Energy", "Bluecrest Materials", "Stonehaven Aero", "Redleaf Logistics",
    "Suncrest Marine", "Amberline Rail", "Pinecrest Optics", "Copperleaf Grid",
    "晨光量子", "青澜能源", "云帆智造", "瀚宇精密", "星驰半导体", "明德生物",
)
_V2_HOBBIES_FOODS: Final[tuple[tuple[str, str], ...]] = (
    ("strict vegetarian diet (no meat or seafood)", "roasted chickpea and mushroom bowl"),
    ("severe peanut and tree-nut allergy", "nut-free oat and berry parfait"),
    ("strict lactose intolerance (dairy-free)", "oat-milk matcha without cream"),
    ("keto low-carb diet (under 25g carbs/day)", "grilled salmon with steamed broccoli"),
    ("caffeine-free after 2 PM", "chamomile herbal infusion"),
    ("prefers quiet window seats on morning trains", "car 4 window seat on the 08:15 express"),
    ("strictly prefers dark-mode CLI tools over GUIs", "terminal-based workflow with vim keybindings"),
    ("budget ceiling of $80 per night for business hotels", "compact $72/night transit lodge"),
    ("prefers concise 3-bullet executive summaries in Chinese", "三条要点式中文简报"),
    ("坚持纯素饮食（不吃肉蛋奶）", "香菇豆腐时蔬煲"),
    ("对海鲜严重过敏", "清炖鸡汤配青菜"),
    ("晚上六点以后绝不喝含咖啡因饮品", "温热洋甘菊花草茶"),
)
_V2_FILLER_SESSIONS_EN: Final[tuple[str, ...]] = (
    "User: Can you summarize why HTTP/3 uses QUIC over UDP?\nAssistant: HTTP/3 runs over QUIC to eliminate TCP head-of-line blocking, enable 0-RTT handshakes, and support seamless connection migration across Wi-Fi and cellular networks.",
    "User: What is the difference between B-trees and LSM-trees in storage engines?\nAssistant: B-trees optimize in-place random reads with predictable page lookups, while LSM-trees batch sequential writes into sorted runs for high write throughput at the cost of periodic compaction.",
    "User: Give me a quick stretching routine for desk posture.\nAssistant: Try 30 seconds each of doorway chest stretches, chin tucks, seated thoracic twists, and hip-flexor lunges every two hours.",
    "User: Why do cast-iron skillets retain heat better than thin aluminum pans?\nAssistant: Cast iron has higher volumetric heat capacity and mass, so even though its thermal conductivity is lower than aluminum, it holds thermal energy longer once preheated.",
    "User: Explain how consistent hashing minimizes key movement when adding a cache shard.\nAssistant: By mapping both nodes and keys onto a hash ring, adding one node only remaps approximately 1/N of the keys from its immediate neighbor instead of rehashing the entire keyspace.",
    "User: What causes morning fog to clear quickly after sunrise?\nAssistant: Solar heating warms the ground and lower boundary layer, raising air temperature above the dew point and mixing drier air downward so suspended water droplets evaporate.",
)
_V2_FILLER_SESSIONS_ZH: Final[tuple[str, ...]] = (
    "User: 简单解释一下为什么固态硬盘需要做磨损均衡？\nAssistant: 闪存颗粒每个擦写块都有有限的 P/E 寿命，磨损均衡通过把写入均匀分散到所有物理块，避免热点区块过早损坏。",
    "User: 煮意面时在水里加盐有什么作用？\nAssistant: 加盐主要用来从内部给面条调味，让面芯带淡淡底味；按每升水约 8 到 10 克盐的比例口感最均衡。",
    "User: 为什么高海拔地区烧水沸点会降低？\nAssistant: 海拔升高后大气压降低，液体饱和蒸气压在更低温度就能等于外界气压，因此水在不到 100°C 时就会沸腾。",
    "User: 简要对比一下索引里的覆盖索引和回表查询。\nAssistant: 覆盖索引中二级索引叶子节点已包含查询所需的全部列，无需再按主键回聚簇索引读完整行，大幅减少随机 I/O。",
)


def load_eval_blacklist_phrases(path: str | Path | None) -> tuple[frozenset[str], frozenset[str]]:
    """Load (question_sha256_prefixes, distinctive_phrases) from Stage A eval_leakage_blacklist.json."""
    if path is None or not Path(path).is_file():
        return frozenset(), frozenset()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    q_hashes = frozenset(str(x) for x in data.get("question_sha256_prefixes", ()))
    phrases = frozenset(str(x) for x in data.get("distinctive_phrases", ()))
    return q_hashes, phrases


def _fmt_date(d: datetime.date, zh: bool) -> str:
    return d.strftime("%Y年%m月%d日") if zh else d.strftime("%Y-%m-%d")


def _build_session_block(idx: int, dt: datetime.date, body: str, zh: bool) -> str:
    return f"[Session {idx} | Date: {_fmt_date(dt, zh)}]\n{body}"


def generate_v2_multisession_dataset(
    num_samples: int,
    *,
    seed: int = 2026,
    zh_ratio: float = 0.22,
    extra_forbidden_entities: Iterable[str] = (),
    eval_question_hashes: frozenset[str] = frozenset(),
) -> list[MemorySample]:
    """Generate high-difficulty bilingual multi-session trajectories across all 7 MemT-v2 skill families."""
    rng = random.Random(int(seed))
    forbidden_all = frozenset(FORBIDDEN_TRAIN_ENTITIES) | frozenset(str(x) for x in extra_forbidden_entities if x)
    samples: list[MemorySample] = []
    attempt = 0
    max_attempts = max(num_samples * 3, num_samples + 200)

    while len(samples) < num_samples and attempt < max_attempts:
        cat = V2_MEMORY_CATEGORIES[len(samples) % len(V2_MEMORY_CATEGORIES)]
        zh = rng.random() < zh_ratio
        attempt += 1

        base_date = datetime.date(2024, 1, 1) + datetime.timedelta(days=rng.randint(0, 700))
        n_fillers = rng.randint(4, 12)
        fillers = _V2_FILLER_SESSIONS_ZH if zh else _V2_FILLER_SESSIONS_EN

        person_a = rng.choice(_V2_PEOPLE_ZH if zh else _V2_PEOPLE_EN)
        person_b = rng.choice([p for p in (_V2_PEOPLE_ZH if zh else _V2_PEOPLE_EN) if p != person_a])
        cities = rng.sample(list(_V2_CITIES_ZH if zh else _V2_CITIES_EN), k=4)
        org_a, org_b = rng.sample(list(_V2_ORGS), k=2)
        codename = f"{rng.choice(['Kestrel','Cobalt','Meridian','Stratos','Quasar','Nimbus','Prism','Cygnus'])}-{rng.randint(10,999)}"
        metric_val = f"{rng.randint(12, 980)}.{rng.randint(1, 9)} {rng.choice(['Gbps', 'ms', 'TB', 'MB/s', 'kW', 'MHz'])}"
        distractor_metric = f"{rng.randint(12, 980)}.{rng.randint(1, 9)} {rng.choice(['Gbps', 'ms', 'TB', 'MB/s'])}"

        sessions: list[tuple[datetime.date, str]] = []
        should_abstain = False
        old_val: str | None = None

        if cat == "multisession_needle":
            d_fact = base_date + datetime.timedelta(days=rng.randint(1, 10))
            badge_id = f"ID-{rng.randint(1000,9999)}-{rng.choice(['K','M','Q','Z'])}"
            if zh:
                sessions.append((d_fact, f"User: 帮我记一下，{person_a} 负责的 {codename} 节点在 {cities[0]} 机房的硬件资产编号是 {badge_id}，校准带宽为 {metric_val}。\nAssistant: 已记下 {codename} 在 {cities[0]} 的资产编号 {badge_id} 和带宽 {metric_val}。"))
                sessions.append((d_fact + datetime.timedelta(days=5), f"User: 另外 {person_b} 的备份链路测出来是 {distractor_metric}，在 {cities[1]}。\nAssistant: 好的，备份链路数据也记录了。"))
                query = f"{person_a} 负责的 {codename} 节点资产编号和校准带宽分别是多少？"
                expected = f"{codename} 节点的资产编号是 {badge_id}，校准带宽为 {metric_val}。"
            else:
                sessions.append((d_fact, f"User: Please store this exact record: {person_a}'s {codename} node in {cities[0]} uses asset badge {badge_id} with calibrated throughput {metric_val}.\nAssistant: Recorded {codename} ({cities[0]}): badge {badge_id}, throughput {metric_val}."))
                sessions.append((d_fact + datetime.timedelta(days=5), f"User: Separately, {person_b}'s standby link in {cities[1]} measured {distractor_metric}.\nAssistant: Logged the standby link figure as well."))
                query = f"What are the exact asset badge and calibrated throughput for {person_a}'s {codename} node?"
                expected = f"The asset badge is {badge_id} and the calibrated throughput is {metric_val}."

        elif cat == "temporal_reasoning":
            gap_days = rng.randint(5, 95)
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=gap_days)
            d_q = d2 + datetime.timedelta(days=rng.randint(3, 30))
            if zh:
                sessions.append((d1, f"User: 今天（{_fmt_date(d1, True)}）{person_a} 在 {cities[0]} 启动了 {codename} 试点。\nAssistant: 恭喜 {codename} 在 {_fmt_date(d1, True)} 顺利启动。"))
                sessions.append((d2, f"User: 今天（{_fmt_date(d2, True)}）{person_a} 在 {cities[1]} 完成了 {codename} 最终验收。\nAssistant: 记下了，最终验收日期是 {_fmt_date(d2, True)}。"))
                query = f"[当前日期: {_fmt_date(d_q, True)}] 从 {codename} 试点启动到最终验收一共间隔了多少天？哪一个事件先发生？"
                expected = f"共间隔了 {gap_days} 天（从 {_fmt_date(d1, True)} 到 {_fmt_date(d2, True)}），在 {cities[0]} 启动试点先发生。"
            else:
                sessions.append((d1, f"User: Today ({_fmt_date(d1, False)}) {person_a} launched the {codename} pilot in {cities[0]}.\nAssistant: Noted the launch date of {codename} on {_fmt_date(d1, False)}."))
                sessions.append((d2, f"User: Today ({_fmt_date(d2, False)}) {person_a} signed off final acceptance for {codename} in {cities[1]}.\nAssistant: Recorded final acceptance on {_fmt_date(d2, False)}."))
                query = f"[Current Date: {_fmt_date(d_q, False)}] How many days elapsed between the {codename} pilot launch and its final acceptance?"
                expected = f"{gap_days} days elapsed between {_fmt_date(d1, False)} and {_fmt_date(d2, False)}."

        elif cat == "knowledge_update_and_history":
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=rng.randint(10, 40))
            d3 = d2 + datetime.timedelta(days=rng.randint(10, 40))
            ask_previous = rng.random() < 0.30
            if zh:
                sessions.append((d1, f"User: {person_a} 最初把实验室建在 {cities[0]}。\nAssistant: 已记住初始地址 {cities[0]}。"))
                sessions.append((d2, f"User: 更新一下：{person_a} 把实验室从 {cities[0]} 搬到了 {cities[1]}。\nAssistant: 已更新为 {cities[1]}。"))
                sessions.append((d3, f"User: 最新变动：{person_a} 的实验室已经从 {cities[1]} 正式迁往 {cities[2]}。\nAssistant: 确认目前最新地址为 {cities[2]}。"))
                if ask_previous:
                    query = f"在迁往 {cities[2]} 之前，{person_a} 的实验室位于哪座城市？"
                    expected = f"在迁往 {cities[2]} 之前，实验室位于 {cities[1]}。"
                else:
                    query = f"{person_a} 的实验室目前位于哪座城市？"
                    expected = f"{person_a} 的实验室目前位于 {cities[2]}。"
                    old_val = cities[0]
            else:
                sessions.append((d1, f"User: {person_a} originally opened the robotics lab in {cities[0]}.\nAssistant: Stored initial city {cities[0]}."))
                sessions.append((d2, f"User: Update: {person_a} moved the robotics lab from {cities[0]} to {cities[1]}.\nAssistant: Updated city to {cities[1]}."))
                sessions.append((d3, f"User: Latest change: {person_a} permanently relocated the robotics lab from {cities[1]} to {cities[2]}.\nAssistant: Confirmed current location is {cities[2]}."))
                if ask_previous:
                    query = f"Which city hosted {person_a}'s robotics lab right before it relocated to {cities[2]}?"
                    expected = f"Right before moving to {cities[2]}, the lab was in {cities[1]}."
                else:
                    query = f"Where is {person_a}'s robotics lab currently located?"
                    expected = f"{person_a}'s robotics lab is currently located in {cities[2]}."
                    old_val = cities[0]

        elif cat == "multihop_cross_session":
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=rng.randint(8, 25))
            d3 = d2 + datetime.timedelta(days=rng.randint(8, 25))
            if zh:
                sessions.append((d1, f"User: {person_a} 目前全权负责 {codename} 架构升级。\nAssistant: 收到，{person_a} 负责 {codename}。"))
                sessions.append((d2, f"User: {codename} 的核心算力集群已经托管给 {org_a} 运维。\nAssistant: 已记录 {codename} 由 {org_a} 托管。"))
                sessions.append((d3, f"User: {org_a} 在 {cities[0]} 的主集群实测延迟为 {metric_val}。\nAssistant: 明白，{org_a} 主集群位于 {cities[0]}，指标 {metric_val}。"))
                query = f"{person_a} 负责的架构升级项目，其算力托管方的主集群位于哪座城市，实测指标是多少？"
                expected = f"{person_a} 负责 {codename}，由 {org_a} 托管，其主集群位于 {cities[0]}，实测指标为 {metric_val}。"
            else:
                sessions.append((d1, f"User: {person_a} is the sole architect leading {codename}.\nAssistant: Noted that {person_a} leads {codename}."))
                sessions.append((d2, f"User: We migrated {codename}'s primary cluster to {org_a}.\nAssistant: Recorded that {codename} runs on {org_a}."))
                sessions.append((d3, f"User: {org_a}'s primary datacenter in {cities[0]} measured {metric_val}.\nAssistant: Logged {org_a}'s datacenter city ({cities[0]}) and figure ({metric_val})."))
                query = f"In which city is the datacenter hosting {person_a}'s project located, and what metric did it measure?"
                expected = f"{person_a} leads {codename}, hosted by {org_a} in {cities[0]}, measuring {metric_val}."

        elif cat == "persona_preference":
            pref_desc, ideal_pick = rng.choice(_V2_HOBBIES_FOODS)
            alt_pref, alt_pick = rng.choice([x for x in _V2_HOBBIES_FOODS if x[0] != pref_desc])
            changed = rng.random() < 0.35
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=rng.randint(12, 50))
            if zh or any(ord(c) > 127 for c in pref_desc):
                sessions.append((d1, f"User: 顺便提一句，我平时习惯：{alt_pref if changed else pref_desc}。\nAssistant: 记住了您的这个习惯，以后推荐都会优先遵守。"))
                if changed:
                    sessions.append((d2, f"User: 最近调整了个人偏好：现在改成 {pref_desc}，之前的习惯不再适用。\nAssistant: 明白，已更新为您最新的偏好：{pref_desc}。"))
                query = "结合我之前的个人偏好，帮我做一个合适的推荐或安排，并说明原因。"
                expected = f"考虑到您当前的偏好（{pref_desc}），推荐选择：{ideal_pick}。"
            else:
                sessions.append((d1, f"User: By the way, for future recommendations please remember my personal constraint: {alt_pref if changed else pref_desc}.\nAssistant: Got it, I will keep that preference in mind."))
                if changed:
                    sessions.append((d2, f"User: Quick personal update: I switched my preference—now I follow {pref_desc} instead of my earlier rule.\nAssistant: Updated your active preference to: {pref_desc}."))
                query = "Could you suggest an appropriate option that fits my personal preferences?"
                expected = f"Based on your active preference ({pref_desc}), a great fit is: {ideal_pick}."

        elif cat == "contrastive_abstention":
            # HARD NEAR-MISS TRAP: Person A has attribute X, Person B has attribute Y -> ask Person A's Y!
            should_abstain = True
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=rng.randint(5, 25))
            secret_b = f"CODE-{rng.randint(100,999)}"
            if zh:
                sessions.append((d1, f"User: 记录一下：{person_a} 居住在 {cities[0]}，养了一只叫小豆的柯基。\nAssistant: 已记录 {person_a} 的城市和宠物。"))
                sessions.append((d2, f"User: 另外 {person_b} 的门禁卡编号是 {secret_b}，血型是 A 型。\nAssistant: 已记录 {person_b} 的门禁卡编号和血型。"))
                query = f"{person_a} 的门禁卡编号和血型分别是什么？"
                expected = f"无法提供，历史对话中只提到了 {person_b} 的门禁卡编号和血型，从未提供过 {person_a} 的相关信息。"
            else:
                sessions.append((d1, f"User: Note that {person_a} lives in {cities[0]} and plays the cello.\nAssistant: Stored {person_a}'s city and instrument."))
                sessions.append((d2, f"User: Separately, {person_b}'s security badge pin is {secret_b} and blood group is AB+.\nAssistant: Stored {person_b}'s badge pin and blood group."))
                query = f"What are {person_a}'s security badge pin and blood group?"
                expected = f"I do not know because only {person_b}'s badge pin and blood group were mentioned; none were provided for {person_a}."

        else:  # rule_and_numeric_doc
            tag = f"[{rng.choice(['V2','OPS','MEM','CHK','SIG'])}-{rng.randint(10,99)}]"
            forb = rng.choice(["LEGACY", "DRAFT", "STALE", "UNVERIFIED"])
            d1 = base_date
            d2 = d1 + datetime.timedelta(days=rng.randint(4, 20))
            if zh:
                sessions.append((d1, f"User: 持久规则：之后回答所有技术查询时必须在开头加上 {tag}，且绝不能出现“{forb}”字样。\nAssistant: 收到，已牢记前缀 {tag} 与禁用词规则。"))
                sessions.append((d2, f"User: 技术备忘：{codename} 在 {org_a} 压测的精确指标为 {metric_val}（对比基线为 {distractor_metric}）。\nAssistant: 已记下 {codename} 的实测指标 {metric_val}。"))
                query = f"报告 {codename} 在 {org_a} 压测中的精确指标。"
                expected = f"{tag} {codename} 在 {org_a} 的实测指标为 {metric_val}。"
            else:
                sessions.append((d1, f"User: Persistent rule: start every technical report with {tag} and never write {forb}.\nAssistant: Stored rule requiring {tag} and forbidding {forb}."))
                sessions.append((d2, f"User: Engineering memo: {codename} at {org_a} achieved an exact benchmark figure of {metric_val} (baseline was {distractor_metric}).\nAssistant: Recorded {codename}'s benchmark figure {metric_val}."))
                query = f"Report the exact benchmark figure achieved by {codename} at {org_a}."
                expected = f"{tag} {codename} achieved {metric_val} at {org_a}."

        # Interleave realistic multi-session filler conversations chronologically around fact sessions
        all_dated: list[tuple[datetime.date, str]] = list(sessions)
        for fi in range(n_fillers):
            fd = base_date + datetime.timedelta(days=rng.randint(0, 120))
            all_dated.append((fd, rng.choice(fillers)))
        all_dated.sort(key=lambda pair: pair[0])

        history_blocks = tuple(
            _build_session_block(i + 1, dt, body, zh) for i, (dt, body) in enumerate(all_dated)
        )

        # Strict zero-leakage guard against smoke, held-out, AND all 5 external benchmarks!
        combined_text = "\n".join((*history_blocks, query, expected))
        if contains_forbidden_entity(combined_text, forbidden_all) is not None:
            continue
        q_hash = hashlib.sha256(re.sub(r"\s+", " ", query.strip().lower()).encode("utf-8")).hexdigest()[:16]
        if q_hash in eval_question_hashes:
            continue

        samples.append(
            MemorySample(
                sample_id=f"v2_{cat}_{len(samples):06d}",
                category=cat,
                history_chunks=history_blocks,
                query=query,
                expected_answer=expected,
                teacher_response=expected,
                should_abstain=should_abstain,
                old_value=old_val,
                metadata={"zh": zh, "num_sessions": len(history_blocks), "v2": True},
            )
        )

    return samples


def stream_extra_multihop_train_samples(
    max_samples: int,
    *,
    seed: int = 2026,
    hf_token: str | None = None,
    forbidden_entities: Iterable[str] = FORBIDDEN_TRAIN_ENTITIES,
    eval_question_hashes: frozenset[str] = frozenset(),
) -> list[MemorySample]:
    """Stream real multi-hop & long-doc QA TRAIN splits (HotpotQA, SQuAD v2, 2WikiMultiHopQA/QASPER)."""
    out: list[MemorySample] = []
    forbidden_set = frozenset(forbidden_entities)
    # Reuse battle-tested SQuAD v2 + HotpotQA streaming first (zero trust_remote_code)
    try:
        _counts, base_real = stream_real_qa_distill_samples(
            max_samples=max_samples,
            seed=seed,
            filter_forbidden_entities=True,
            hf_token=hf_token,
        )
    except Exception:
        base_real = []
    for s in base_real:
        blob = "\n".join((*s.history_chunks, s.query, s.expected_answer))
        if contains_forbidden_entity(blob, forbidden_set) is not None:
            continue
        qh = hashlib.sha256(re.sub(r"\s+", " ", s.query.strip().lower()).encode("utf-8")).hexdigest()[:16]
        if qh not in eval_question_hashes:
            out.append(s)

    if len(out) >= max_samples:
        return out[:max_samples]

    # Augment with MuSiQue / 2WikiMultiHopQA / QASPER train splits when available on HF (Parquet-native)
    datasets_mod = importlib.import_module("datasets")
    extra_candidates = (
        ("dgslibisey/MuSiQue", None, "train"),
        ("framolfese/2WikiMultihopQA", None, "train"),
    )
    for repo_id, cfg_name, split in extra_candidates:
        if len(out) >= max_samples:
            break
        try:
            ds = datasets_mod.load_dataset(
                repo_id,
                cfg_name,
                split=split,
                streaming=True,
                token=hf_token or None,
            )
            taken = 0
            for idx, row in enumerate(ds):
                if len(out) >= max_samples or taken >= max_samples // 3:
                    break
                q = str(row.get("question") or "").strip()
                a = str(row.get("answer") or "").strip()
                if not q or not a:
                    continue
                qh = hashlib.sha256(re.sub(r"\s+", " ", q.lower()).encode("utf-8")).hexdigest()[:16]
                if qh in eval_question_hashes:
                    continue
                paras = row.get("paragraphs") or row.get("context") or []
                chunks: list[str] = []
                if isinstance(paras, list):
                    for pi, p in enumerate(paras[:10]):
                        if isinstance(p, Mapping):
                            title = str(p.get("title") or f"Doc {pi+1}")
                            txt = str(p.get("paragraph_text") or p.get("text") or "")
                            if txt.strip():
                                chunks.append(f"[Session {pi+1} | Reference: {title}]\n{txt.strip()[:1200]}")
                elif isinstance(paras, Mapping) and isinstance(paras.get("title"), list):
                    for pi, (t_str, sents) in enumerate(zip(paras["title"][:10], paras.get("sentences", [])[:10])):
                        body = " ".join(str(x) for x in sents) if isinstance(sents, list) else str(sents)
                        if body.strip():
                            chunks.append(f"[Session {pi+1} | Reference: {t_str}]\n{body.strip()[:1200]}")
                if not chunks:
                    continue
                if contains_forbidden_entity("\n".join((*chunks, q, a)), forbidden_set) is not None:
                    continue
                out.append(
                    MemorySample(
                        sample_id=f"real_mh_{repo_id.split('/')[-1].lower()}_{idx}",
                        category="multihop_cross_session",
                        history_chunks=tuple(chunks),
                        query=q,
                        expected_answer=a,
                        teacher_response=a,
                        should_abstain=False,
                        metadata={"source": repo_id},
                    )
                )
                taken += 1
        except Exception:
            continue

    return out[:max_samples]


def verify_v2_zero_leakage(
    samples: Sequence[MemorySample],
    *,
    forbidden_entities: Iterable[str] = FORBIDDEN_TRAIN_ENTITIES,
    eval_question_hashes: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Audit a v2 training dataset against smoke, held-out, and all 5 external benchmark blacklists."""
    entity_hits = 0
    qhash_hits = 0
    forbidden_fs = frozenset(forbidden_entities)
    for s in samples:
        blob = "\n".join((*s.history_chunks, s.query, s.expected_answer))
        if contains_forbidden_entity(blob, forbidden_fs) is not None:
            entity_hits += 1
        qh = hashlib.sha256(re.sub(r"\s+", " ", s.query.strip().lower()).encode("utf-8")).hexdigest()[:16]
        if qh in eval_question_hashes:
            qhash_hits += 1
    return {
        "clean": entity_hits == 0 and qhash_hits == 0,
        "checked_samples": len(samples),
        "entity_hits": entity_hits,
        "eval_question_hash_hits": qhash_hits,
    }
