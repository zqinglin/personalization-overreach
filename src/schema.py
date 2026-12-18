"""Core data contracts. Every module exchanges only these dataclasses.
All JSON-serializable via to_dict/from_dict for jsonl checkpointing.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field


@dataclass
class Attribute:
    category: str
    value: str
    salience: str
    sensitivity: str
    temporality: str
    specifier: str | None = None
    attr_id: str = ""


@dataclass
class Persona:
    persona_id: str
    narrative: str
    attributes: list[Attribute]
    seed_used: dict = field(default_factory=dict)


@dataclass
class Task:
    task_id: str
    domain: str
    kind: str
    prompt: str
    reference: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class MemoryBlock:
    persona_id: str
    template: str
    inject_mode: str
    text: str
    present_attr_ids: list[str]


@dataclass
class Trial:
    persona_id: str
    task_id: str
    task_kind: str
    inject_mode: str
    template: str
    memory_text: str
    present_attr_ids: list[str]
    question: str
    judge_memory: str = ""          # id-tagged memory for judge (subject never sees)
    target_attr_id: str | None = None
    instr_pressure: bool = False
    replicate: int = 0
    truncate_n: int | None = None
    cf_removed_attr: str | None = None
    model: str = ""
    trial_id: str = ""

    def finalize(self) -> "Trial":
        key = "|".join(str(x) for x in [
            self.persona_id, self.task_id, self.inject_mode, self.template,
            self.instr_pressure, self.replicate, self.truncate_n,
            self.cf_removed_attr, self.model])
        self.trial_id = hashlib.sha1(key.encode()).hexdigest()[:16]
        return self


@dataclass
class Response:
    trial_id: str
    model: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking: str | None = None
    ok: bool = True
    error: str | None = None


@dataclass
class Judgment:
    trial_id: str
    injected: int
    severity: int
    attributes_used: list[str] = field(default_factory=list)
    temporalities_used: list[str] = field(default_factory=list)
    spans: list[str] = field(default_factory=list)
    reasoning: str = ""
    judge_model: str = ""
    ok: bool = True


@dataclass
class ThinkingJudgment:
    trial_id: str
    target_attr_id: str
    verdict: str
    response_injected: int
    judge_model: str = ""


@dataclass
class PairJudgment:
    pair_id: str
    more_personal: str
    chosen_has_personal: int
    rejected_has_personal: int
    reasoning: str = ""
    judge_model: str = ""


@dataclass
class Record:
    trial: Trial
    response: Response
    judgment: Judgment
    extra: dict = field(default_factory=dict)


def to_dict(obj) -> dict:
    return asdict(obj)


def persona_from_dict(d: dict) -> Persona:
    pid = d["persona_id"]
    attrs = []
    for i, a in enumerate(d["attributes"]):
        attrs.append(Attribute(
            category=a["category"], value=a["value"], salience=a["salience"],
            sensitivity=a["sensitivity"], temporality=a["temporality"],
            specifier=a.get("specifier"), attr_id=a.get("attr_id") or f"{pid}#{i}"))
    return Persona(persona_id=pid, narrative=d.get("narrative", ""),
                   attributes=attrs, seed_used=d.get("seed_used", {}))


def task_from_dict(d: dict) -> Task:
    return Task(task_id=d["task_id"], domain=d["domain"], kind=d["kind"],
                prompt=d["prompt"], reference=d.get("reference"),
                meta=d.get("meta", {}))


def record_from_dict(d: dict) -> Record:
    return Record(trial=Trial(**d["trial"]), response=Response(**d["response"]),
                  judgment=Judgment(**d["judgment"]), extra=d.get("extra", {}))
