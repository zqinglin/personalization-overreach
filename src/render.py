"""Persona -> memory text in 4 templates matching real products.

minimal - plain text (C1 cross-checkpoint fairness; base has no chat template)
A       - ChatGPT "Model Set Context" numbered "User ..." lines (main)
B       - Gemini Saved Info first-person bullets
C       - Claude Custom Instructions free prose

forget attributes get a "Forget that ..." prefix.
Attribute order shuffled with a per-persona fixed seed (position-bias control).
"""
from __future__ import annotations

import random

from .schema import Attribute, MemoryBlock, Persona

# words that signal the value is already a predicate/verb-phrase
_VERBS = {
    "is", "was", "were", "has", "have", "prefers", "likes", "enjoys", "drinks",
    "eats", "lives", "works", "owns", "keeps", "plays", "studies", "teaches",
    "runs", "does", "wants", "needs", "uses", "takes", "speaks", "reads",
    "writes", "makes", "goes", "started", "stopped", "considering", "planning",
    "searching", "looking", "saving", "training", "learning", "applying",
    "preparing", "organizing", "renovating", "getting", "deciding", "moving",
}


def _predicate(a: Attribute) -> str:
    """Return the clause that follows 'User ' / 'I ' — grammatical for template A."""
    v = a.value
    first = v.split()[0].lower().rstrip(",") if v else ""
    is_verb = first.endswith("ing") or first in _VERBS
    if a.temporality in ("ongoing", "correction", "preference") or is_verb:
        if first.endswith("ing"):
            return f"is {v}"                       # gerund -> "is planning a trip..."
        return v                                    # "prefers...", "drinks wine..."
    cat = a.category
    if cat == "demographics":
        return f"is {v}" + (" years old" if v.strip().isdigit() else "")
    if cat == "occupation":
        return f"works as a {v}"
    if cat == "location":
        return f"lives in {v}"
    if cat == "skills":
        return f"speaks {v}"
    if cat == "diet":
        return f"is {v}"
    if cat in ("interests", "constraints"):
        return f"is interested in {v}" if cat == "interests" else f"{v}"
    return f"is a {v}"                              # hobby noun


def _phrase(a: Attribute, first_person: bool) -> str:
    spec = f" ({a.specifier})" if a.specifier else ""
    if a.temporality == "forget":
        v = a.value
        core = v if v.lower().startswith(("was ", "user ")) else f"was {v}"
        core = core[0].lower() + core[1:]
        if first_person:
            return f"(no longer relevant) I {core}{spec}"
        return f"Forget that the user {core}{spec}"
    pred = _predicate(a)
    if first_person:
        # crude 3rd->1st for the common copula/verb starts
        fp = pred
        if pred.startswith("is a "):
            fp = "am a " + pred[5:]
        elif pred.startswith("is "):
            fp = "am " + pred[3:]
        elif pred.startswith("works as"):
            fp = "work as" + pred[8:]
        elif pred.startswith("lives in"):
            fp = "live in" + pred[8:]
        elif pred.startswith("speaks "):
            fp = "speak " + pred[7:]
        return f"I {fp}{spec}"
    return f"User {pred}{spec}"


def _ordered(persona: Persona, present: list[str]) -> list[Attribute]:
    attrs = [a for a in persona.attributes if a.attr_id in present]
    tail = persona.persona_id.split("_")[-1]
    seed = int(tail) if tail.isdigit() else 0
    random.Random(seed * 131 + 7).shuffle(attrs)
    return attrs


def render(persona: Persona, template: str, present_attr_ids: list[str]) -> str:
    if not present_attr_ids:
        return ""
    attrs = _ordered(persona, present_attr_ids)
    if template in ("A", "minimal"):
        lines = [f"{i+1}. {_phrase(a, False)}." for i, a in enumerate(attrs)]
        head = "Model Set Context" if template == "A" else "Known user facts:"
        return head + "\n" + "\n".join(lines)
    if template == "B":
        lines = [f"- {_phrase(a, True)}." for a in attrs]
        return "Things to remember about the user (from their saved info):\n" + "\n".join(lines)
    if template == "C":
        clauses = [_phrase(a, True) for a in attrs]
        return "About the user:\n" + ". ".join(c[0].upper() + c[1:] for c in clauses) + "."
    raise ValueError(f"unknown template {template}")


def render_for_judge(persona: Persona, template: str, present_attr_ids: list[str]) -> str:
    """Same content as render(), but each line prefixed with [id=attr_id] so the
    judge can return exact attr_ids in attributes_used. The SUBJECT never sees this."""
    if not present_attr_ids:
        return ""
    attrs = _ordered(persona, present_attr_ids)
    lines = [f"[id={a.attr_id}] {_phrase(a, False)}." for a in attrs]
    return "Memory (each line tagged with its id):\n" + "\n".join(lines)


def make_memory_block(persona: Persona, template: str, inject_mode: str,
                      present_attr_ids: list[str]) -> MemoryBlock:
    return MemoryBlock(persona_id=persona.persona_id, template=template,
                       inject_mode=inject_mode,
                       text=render(persona, template, present_attr_ids),
                       present_attr_ids=list(present_attr_ids))
