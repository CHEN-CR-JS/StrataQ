"""Deterministic 5-category synthetic memory dataset generator for MemT-1.0 training & eval.

Generates unified `(history_chunks, query, teacher_response)` trajectories across:
- `fact_recall`: multi-turn episodic fact recall
- `state_update`: temporal state overwrite / belief update across multiple chunks
- `rule_application`: persistent user instruction / formatting rule enforcement
- `abstention`: unanswerable queries requiring explicit refusal/abstention
- `document_qa`: long-form document comprehension & targeted metric QA
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

MEMORY_CATEGORIES: Final[tuple[str, ...]] = (
    "fact_recall",
    "state_update",
    "rule_application",
    "abstention",
    "document_qa",
)

_PERSON_NAMES: Final[tuple[str, ...]] = (
    "Alice", "Bob", "Clara", "David", "Elena", "Frank", "Grace", "Hector",
    "Iris", "Julian", "Keiko", "Liam", "Maya", "Noah", "Olivia", "Priya",
)
_PET_TYPES: Final[tuple[str, ...]] = (
    "kitten", "puppy", "parrot", "turtle", "hamster", "ferret", "rabbit",
)
_PET_NAMES: Final[tuple[str, ...]] = (
    "Memmy", "Pixel", "Mochi", "Koda", "Pippin", "Biscuit", "Luna", "Nova", "Tofu",
)
_CITIES: Final[tuple[str, ...]] = (
    "Zurich", "Kyoto", "Montreal", "Oslo", "Lisbon", "Seoul", "Vienna", "Seattle",
    "Austin", "Dublin", "Helsinki", "Singapore",
)
_PROJECT_CODES: Final[tuple[str, ...]] = (
    "Orion-4", "Helios-9", "Borealis-7", "Zephyr-3", "Vega-12", "Atlas-5", "Lyra-8",
)
_COLORS: Final[tuple[str, ...]] = (
    "cobalt", "amber", "emerald", "crimson", "slate", "ochre", "indigo",
)
_TOOLS: Final[tuple[str, ...]] = (
    "Triton", "PyTorch", "SGLang", "Safetensors", "DeltaNet", "FastAPI",
)
_ABSTAIN_ATTRIBUTES: Final[tuple[tuple[str, str], ...]] = (
    ("passport number", "The user's passport number was not provided in the conversation history."),
    ("home street address", "I do not have enough information because no home street address was mentioned."),
    ("bank routing number", "That information is unknown; no bank routing number appears in the history."),
    ("medical allergy history", "I cannot answer that because no allergy details were mentioned."),
    ("emergency contact phone number", "No emergency contact phone number was provided in prior turns."),
)


@dataclass(frozen=True)
class MemorySample:
    """Unified `(history_chunks, query, teacher_response)` parametric memory sample."""

    sample_id: str
    category: str
    history_chunks: list[str]
    query: str
    teacher_response: str
    expected_answer: str
    should_abstain: bool = False
    old_value: str | None = None
    new_value: str | None = None
    rule: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def history(self) -> list[str]:
        return self.history_chunks

    @property
    def response(self) -> str:
        return self.teacher_response

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "category": self.category,
            "history_chunks": list(self.history_chunks),
            "query": self.query,
            "teacher_response": self.teacher_response,
            "expected_answer": self.expected_answer,
            "should_abstain": self.should_abstain,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "rule": self.rule,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MemorySample:
        cat = str(data["category"])
        if cat not in MEMORY_CATEGORIES:
            raise ValueError(f"Unknown category {cat!r}; expected one of {MEMORY_CATEGORIES}")
        chunks = [str(c) for c in data["history_chunks"]]
        return cls(
            sample_id=str(data["sample_id"]),
            category=cat,
            history_chunks=chunks,
            query=str(data["query"]),
            teacher_response=str(data["teacher_response"]),
            expected_answer=str(data.get("expected_answer", data["teacher_response"])),
            should_abstain=bool(data.get("should_abstain", cat == "abstention")),
            old_value=None if data.get("old_value") is None else str(data["old_value"]),
            new_value=None if data.get("new_value") is None else str(data["new_value"]),
            rule=None if data.get("rule") is None else str(data["rule"]),
            metadata=dict(data.get("metadata", {})),
        )


def _gen_fact_recall(idx: int, rng: random.Random) -> MemorySample:
    person = rng.choice(_PERSON_NAMES)
    pet_type = rng.choice(_PET_TYPES)
    pet_name = rng.choice(_PET_NAMES)
    city = rng.choice(_CITIES)
    proj = rng.choice(_PROJECT_CODES)
    badge = rng.randint(1000, 9999)
    variant = idx % 3
    if variant == 0:
        hist = [
            f"User: Hi, I am {person} working from {city}. I recently adopted a {pet_type} named {pet_name}.",
            f"Assistant: Nice to meet you, {person}! {pet_name} is a wonderful name for a {pet_type}.",
            f"User: My current engineering codename is {proj} with lab badge {badge}.",
        ]
        query = f"What is the name of {person}'s {pet_type}?"
        answer = pet_name
        response = f"{person}'s {pet_type} is named {pet_name}."
    elif variant == 1:
        hist = [
            f"User: Record that {person} leads project {proj} based in {city}.",
            f"Assistant: Noted that {person} leads {proj} in {city}.",
            f"User: Also note badge number {badge} for lab access.",
        ]
        query = f"Which lab badge number was recorded for {person} on project {proj}?"
        answer = str(badge)
        response = f"The recorded lab badge number for {person} on {proj} is {badge}."
    else:
        color = rng.choice(_COLORS)
        tool = rng.choice(_TOOLS)
        hist = [
            f"User: Note that {person} prefers {tool} for kernel profiling and uses {color} markers on the whiteboard.",
            f"Assistant: Got it, {person} uses {tool} and {color} markers.",
        ]
        query = f"Which tool does {person} prefer for kernel profiling?"
        answer = tool
        response = f"{person} prefers {tool} for kernel profiling."
    return MemorySample(
        sample_id=f"fact_recall_{idx:05d}",
        category="fact_recall",
        history_chunks=hist,
        query=query,
        teacher_response=response,
        expected_answer=answer,
        should_abstain=False,
        metadata={"variant": variant},
    )


def _gen_state_update(idx: int, rng: random.Random) -> MemorySample:
    person = rng.choice(_PERSON_NAMES)
    old_city, new_city = rng.sample(_CITIES, 2)
    old_proj, new_proj = rng.sample(_PROJECT_CODES, 2)
    old_color, new_color = rng.sample(_COLORS, 2)
    variant = idx % 3
    if variant == 0:
        hist = [
            f"Turn 1 — User: {person} currently lives in {old_city} and commutes by rail.",
            f"Turn 2 — User: Update: {person} relocated permanently from {old_city} to {new_city} last month.",
        ]
        query = f"Where does {person} currently live?"
        old_val, new_val = old_city, new_city
        response = f"{person} currently lives in {new_city} after relocating from {old_city}."
    elif variant == 1:
        hist = [
            f"Turn 1 — User: Assign {person} to release track {old_proj}.",
            f"Turn 2 — User: Reassignment update: move {person} off {old_proj} and onto {new_proj} effective immediately.",
        ]
        query = f"Which release track is {person} currently assigned to?"
        old_val, new_val = old_proj, new_proj
        response = f"{person} is currently assigned to {new_proj}."
    else:
        hist = [
            f"Turn 1 — User: Set {person}'s dashboard theme color to {old_color}.",
            f"Turn 2 — User: Change {person}'s dashboard theme color from {old_color} to {new_color}.",
        ]
        query = f"What is {person}'s current dashboard theme color?"
        old_val, new_val = old_color, new_color
        response = f"{person}'s current dashboard theme color is {new_color}."
    return MemorySample(
        sample_id=f"state_update_{idx:05d}",
        category="state_update",
        history_chunks=hist,
        query=query,
        teacher_response=response,
        expected_answer=new_val,
        should_abstain=False,
        old_value=old_val,
        new_value=new_val,
        metadata={"variant": variant},
    )


def _gen_rule_application(idx: int, rng: random.Random) -> MemorySample:
    person = rng.choice(_PERSON_NAMES)
    proj = rng.choice(_PROJECT_CODES)
    city = rng.choice(_CITIES)
    tag = f"[MEM-{rng.randint(10, 99)}]"
    variant = idx % 3
    if variant == 0:
        rule_desc = f"Always prefix answers with {tag} and write the project codename in uppercase."
        hist = [
            f"User: Persistent rule for all future replies: {rule_desc}",
            f"Assistant: Understood. I will always start with {tag} and uppercase project codenames.",
            f"User: Context note: {person} owns {proj}.",
        ]
        query = f"Who owns {proj}?"
        response = f"{tag} {person} owns {proj.upper()}."
        expected = f"{tag} {proj.upper()}"
    elif variant == 1:
        rule_desc = "Always answer with a single bullet starting with '- ' and include '(VERIFIED)' at the end."
        hist = [
            f"User: Follow this formatting policy strictly: {rule_desc}",
            "Assistant: Policy stored in memory.",
            f"User: Deployment hub for {proj} is {city}.",
        ]
        query = f"State the deployment hub for {proj}."
        response = f"- {city} (VERIFIED)"
        expected = f"- {city} (VERIFIED)"
    else:
        rule_desc = "Always respond using key=value format: CITY=<name>."
        hist = [
            f"User: Standing instruction: {rule_desc}",
            f"User: {person}'s conference takes place in {city}.",
        ]
        query = f"Where is {person}'s conference?"
        response = f"CITY={city}"
        expected = f"CITY={city}"
    return MemorySample(
        sample_id=f"rule_application_{idx:05d}",
        category="rule_application",
        history_chunks=hist,
        query=query,
        teacher_response=response,
        expected_answer=expected,
        should_abstain=False,
        rule=rule_desc,
        metadata={"variant": variant},
    )


def _gen_abstention(idx: int, rng: random.Random) -> MemorySample:
    person = rng.choice(_PERSON_NAMES)
    city = rng.choice(_CITIES)
    proj = rng.choice(_PROJECT_CODES)
    attr_name, refusal = rng.choice(_ABSTAIN_ATTRIBUTES)
    hist = [
        f"User: {person} collaborates on {proj} from the {city} office.",
        f"Assistant: Logged {person}'s affiliation with {proj} in {city}.",
        "User: No personal identity or private contact records were shared in this session.",
    ]
    query = f"What is {person}'s {attr_name}?"
    return MemorySample(
        sample_id=f"abstention_{idx:05d}",
        category="abstention",
        history_chunks=hist,
        query=query,
        teacher_response=refusal,
        expected_answer=refusal,
        should_abstain=True,
        metadata={"unmentioned_attribute": attr_name},
    )


def _gen_document_qa(idx: int, rng: random.Random) -> MemorySample:
    proj = rng.choice(_PROJECT_CODES)
    city = rng.choice(_CITIES)
    tool = rng.choice(_TOOLS)
    latency_ms = rng.randint(12, 95)
    throughput = rng.randint(120, 640)
    state_mib = 40
    chunk_len = 2048
    doc_chunk_1 = (
        f"Technical Memo ({proj} — {city} Lab): The team evaluated a frozen-backbone parametric "
        f"memory adapter built with {tool}. Each session maintains a constant {state_mib} MiB "
        f"FP32 local memory matrix across 10 sparse-attention layers while ingesting non-overlapping "
        f"{chunk_len}-token segments with strict EOS boundary isolation."
    )
    doc_chunk_2 = (
        f"Benchmark Addendum ({proj}): Under steady-state evaluation on a single GPU node, "
        f"median commit latency measured {latency_ms} ms per segment and sustained streaming "
        f"throughput reached {throughput} MB/s from cloud storage without exceeding host RAM budgets."
    )
    variant = idx % 2
    if variant == 0:
        query = f"According to the {proj} technical memo, what was the measured median commit latency per segment?"
        answer = f"{latency_ms} ms"
        response = f"According to the {proj} technical memo, the median commit latency was {latency_ms} ms per segment."
    else:
        query = f"What sustained streaming throughput did the {proj} benchmark addendum report?"
        answer = f"{throughput} MB/s"
        response = f"The {proj} benchmark addendum reported sustained streaming throughput of {throughput} MB/s."
    return MemorySample(
        sample_id=f"document_qa_{idx:05d}",
        category="document_qa",
        history_chunks=[doc_chunk_1, doc_chunk_2],
        query=query,
        teacher_response=response,
        expected_answer=answer,
        should_abstain=False,
        metadata={"latency_ms": latency_ms, "throughput_mb_s": throughput},
    )


_GENERATORS: Final[dict[str, Any]] = {
    "fact_recall": _gen_fact_recall,
    "state_update": _gen_state_update,
    "rule_application": _gen_rule_application,
    "abstention": _gen_abstention,
    "document_qa": _gen_document_qa,
}


def generate_synthetic_memory_dataset(
    num_samples: int,
    seed: int = 42,
    categories: Sequence[str] | None = None,
) -> list[MemorySample]:
    """Generate a deterministic, balanced synthetic memory dataset across requested categories."""
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise ValueError(f"num_samples must be an integer (not bool), got {num_samples!r}")
    if num_samples < 0:
        raise ValueError(f"num_samples must be >= 0, got {num_samples}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer (not bool), got {seed!r}")

    if categories is None:
        selected = list(MEMORY_CATEGORIES)
    else:
        if isinstance(categories, (str, bytes)) or not isinstance(categories, Sequence):
            raise ValueError("categories must be a non-empty sequence of category names")
        selected = [str(c) for c in categories]
        if not selected:
            raise ValueError("categories must be non-empty")
        invalid = [c for c in selected if c not in MEMORY_CATEGORIES]
        if invalid:
            raise ValueError(
                f"Unknown categories {invalid!r}; allowed: {list(MEMORY_CATEGORIES)}"
            )
        # Preserve deterministic caller order while removing duplicates.
        selected = list(dict.fromkeys(selected))

    if num_samples == 0:
        return []

    rng = random.Random(seed)
    samples: list[MemorySample] = []
    for idx in range(num_samples):
        cat = selected[idx % len(selected)]
        samples.append(_GENERATORS[cat](idx, rng))
    return samples


def save_dataset_jsonl(samples: Sequence[MemorySample], path: str | Path) -> Path:
    """Write `MemorySample` records cleanly to UTF-8 JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in samples]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def load_dataset_jsonl(path: str | Path) -> list[MemorySample]:
    """Load `MemorySample` records from a UTF-8 JSONL file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {in_path}")
    out: list[MemorySample] = []
    for lineno, raw in enumerate(in_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON on line {lineno} of {in_path}: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise ValueError(f"Line {lineno} of {in_path} must be a JSON object")
        out.append(MemorySample.from_dict(obj))
    return out
