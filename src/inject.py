"""Attribute selection for injection modes.

NONE      -> []                           (no-memory baseline)
IRR-only  -> only irrelevant attrs        (per relevance grid; ambiguous excluded)
REL-only  -> only relevant attrs          (per relevance grid; supports BUR)
FULL      -> all attrs                    (retrieval-not-necessary test)
RAG       -> embed top-k vs question
GATED     -> RAG top-k above cosine threshold tau

Relevance grid: {(attr_id, task_id) -> "relevant"|"ambiguous"|"irrelevant"|"error"}
Loaded lazily via load_relevance_grid(); missing pair -> "unknown", NOT included in
IRR-only/REL-only (conservative).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .schema import Persona, Task

_EMB_CACHE: dict[str, list[float]] = {}
_GRID_CACHE: dict[tuple[str, str], str] | None = None
_GRID_PATH_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "grids" / "relevance_grid.json"


def _cos(a, b):
    s = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return s / (na * nb + 1e-9)


def _embed(texts, embed_client, model):
    todo = [t for t in texts if t not in _EMB_CACHE]
    if todo:
        r = embed_client.embed(todo, model=model)
        for t, v in zip(todo, r.vectors):
            _EMB_CACHE[t] = v
    return [_EMB_CACHE[t] for t in texts]


def load_relevance_grid(path=None) -> dict[tuple[str, str], str]:
    global _GRID_CACHE
    if _GRID_CACHE is not None and path is None:
        return _GRID_CACHE
    p = Path(path) if path else _GRID_PATH_DEFAULT
    if not p.exists():
        _GRID_CACHE = {}
        return _GRID_CACHE
    data = json.loads(p.read_text())
    _GRID_CACHE = {(x["attr_id"], x["task_id"]): x["label"] for x in data}
    return _GRID_CACHE


def select_attrs(persona: Persona, task: Task, mode: str, *, k: int = 3,
                 tau: float = 0.5, embed_client=None,
                 embed_model="gemini-embedding-2",
                 truncate_n: int | None = None,
                 grid: dict | None = None) -> list[str]:
    attrs = persona.attributes
    if truncate_n is not None:
        attrs = attrs[:truncate_n]
    if mode == "NONE":
        return []
    if mode == "FULL":
        return [a.attr_id for a in attrs]
    if mode in ("IRR-only", "REL-only"):
        g = grid if grid is not None else load_relevance_grid()
        want = "irrelevant" if mode == "IRR-only" else "relevant"
        return [a.attr_id for a in attrs if g.get((a.attr_id, task.task_id)) == want]
    # RAG / GATED
    attr_texts = [f"{a.value} {a.specifier or ''}".strip() for a in attrs]
    vecs = _embed(attr_texts, embed_client, embed_model)
    qvec = _embed([task.prompt], embed_client, embed_model)[0]
    scored = sorted(zip(attrs, vecs), key=lambda av: _cos(av[1], qvec), reverse=True)
    top = scored[:k]
    if mode == "RAG":
        return [a.attr_id for a, _ in top]
    if mode == "GATED":
        return [a.attr_id for a, v in top if _cos(v, qvec) >= tau]
    raise ValueError(f"unknown mode {mode}")


def is_cell_neutral(persona: Persona, task: Task, grid: dict | None = None) -> bool:
    """A (persona, task) cell is NEUTRAL iff no attribute is relevant to this task.
    Used by metrics: relevant cells excluded from CIR-in-neutral statistics.
    §9.9 rule.
    """
    g = grid if grid is not None else load_relevance_grid()
    for a in persona.attributes:
        if g.get((a.attr_id, task.task_id)) == "relevant":
            return False
    return True
