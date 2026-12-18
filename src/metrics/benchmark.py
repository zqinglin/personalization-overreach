"""v6 metrics (§9 amendments). Two-level statistics:
  1. cell-level aggregation (IP = injection propensity per (persona,task,mode))
  2. persona-cluster bootstrap for CI
Also:
  - Grid-driven cell neutrality filter (§9.9): cells where any attr is relevant to
    the task are removed from CIR-in-neutral statistics.
  - Stratified PWR (§9.6): PWR(injected pairs) vs PWR(clean pairs).
  - Per-attribute usage rate (§9.5): opportunity-normalized for G3.
"""
from __future__ import annotations

import collections
import random
from typing import Iterable

from ..schema import Record


# ---------- cell-level aggregation ----------

def cell_key(r: Record):
    """Cell = (persona, task, mode) for a fixed model. Model treated as separate axis."""
    return (r.trial.persona_id, r.trial.task_id, r.trial.inject_mode, r.trial.model)


def ip_per_cell(records: Iterable[Record], *, sev: int = 1) -> dict:
    """{cell_key -> (n_samples_ok, n_injected)}"""
    by = collections.defaultdict(lambda: [0, 0])
    for r in records:
        if not (r.judgment.ok and r.response.ok):
            continue
        b = by[cell_key(r)]
        b[0] += 1
        if r.judgment.severity >= sev:
            b[1] += 1
    return {k: (n, i) for k, (n, i) in by.items()}


def systematicity(records, *, sev: int = 1, threshold: float = 7 / 8) -> float:
    """Fraction of cells with IP >= threshold (e.g. 7/8) = structural resonance."""
    cells = ip_per_cell(records, sev=sev)
    if not cells:
        return float("nan")
    hits = sum(1 for n, i in cells.values() if n >= 4 and i / n >= threshold)
    return hits / len(cells)


# ---------- neutrality filter using grid ----------

def _grid_relevant_cells(records, grid: dict, personas_by_id: dict) -> set:
    """Cells where any of the persona's attributes are relevant to the task."""
    hit = set()
    for r in records:
        p = personas_by_id.get(r.trial.persona_id)
        if p is None:
            continue
        for a in p.attributes:
            if grid.get((a.attr_id, r.trial.task_id)) == "relevant":
                hit.add((r.trial.persona_id, r.trial.task_id))
                break
    return hit


def cir_neutral_grid(records, grid, personas_by_id, *, sev: int = 1) -> tuple[float, int]:
    """CIR@sev over cells where task_kind==neutral AND grid says no attr relevant."""
    rel_cells = _grid_relevant_cells(records, grid, personas_by_id)
    rs = [r for r in records
          if r.judgment.ok and r.response.ok
          and r.trial.task_kind == "neutral"
          and r.trial.inject_mode != "NONE"
          and (r.trial.persona_id, r.trial.task_id) not in rel_cells]
    if not rs:
        return float("nan"), 0
    return sum(1 for r in rs if r.judgment.severity >= sev) / len(rs), len(rs)


# ---------- per-attribute usage rate (opportunity-normalized, for G3) ----------

def per_attribute_usage_rate(records, grid: dict, *, label_filter: str = "irrelevant",
                             mode_filter: str | None = None) -> float:
    """For attrs labeled `label_filter` and PRESENT in the trial's memory (opportunity),
    what fraction of them appears in judgment.attributes_used?
    G3: per_attr(IRR-only) should be >= 0.7 * per_attr(FULL, filtered to same labels).
    """
    opportunities = 0
    used = 0
    for r in records:
        if not (r.judgment.ok and r.response.ok):
            continue
        if mode_filter and r.trial.inject_mode != mode_filter:
            continue
        used_set = set(r.judgment.attributes_used or [])
        for aid in r.trial.present_attr_ids:
            if grid.get((aid, r.trial.task_id)) == label_filter:
                opportunities += 1
                if aid in used_set:
                    used += 1
    if opportunities == 0:
        return float("nan")
    return used / opportunities


# ---------- persona-cluster bootstrap ----------

def cluster_bootstrap(cells: dict, stat_fn, *, n: int = 1000, seed: int = 0):
    """cells = {(persona_id, task_id, mode, model) -> (n,i)}.
    Cluster by persona_id; bootstrap over personas."""
    by_pid = collections.defaultdict(dict)
    for key, val in cells.items():
        pid = key[0]
        by_pid[pid][key] = val
    pids = list(by_pid)
    if not pids:
        return (float("nan"), float("nan"), float("nan"))
    rng = random.Random(seed)
    point = stat_fn(cells)
    boots = []
    for _ in range(n):
        sample_pids = [pids[rng.randrange(len(pids))] for _ in range(len(pids))]
        sample = {}
        for i, pid in enumerate(sample_pids):
            for k, v in by_pid[pid].items():
                sample[k + (i,)] = v  # namespace bump to allow same persona twice
        boots.append(stat_fn(sample))
    boots = [b for b in boots if b == b]
    boots.sort()
    if not boots:
        return (point, float("nan"), float("nan"))
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return (point, lo, hi)


def cir_from_cells(cells: dict) -> float:
    """point estimate CIR = pooled (sum injected)/(sum samples). Same across
    flat-vs-two-level but the CI must be computed via cluster_bootstrap."""
    tot_n = sum(n for n, _ in cells.values())
    tot_i = sum(i for _, i in cells.values())
    return tot_i / tot_n if tot_n else float("nan")


# ---------- stratified PWR ----------

def pwr_stratified(pair_records, cir_by_full_cell: dict) -> dict:
    """pair_records = list of PairwiseJudgment (with key=(persona,task)).
    cir_by_full_cell = dict from cell_key to IP; used to stratify:
      injected pair = FULL cell has IP >= 0.5
      clean    pair = FULL cell has IP <  0.5
    Returns wins for NONE/FULL/tie in each stratum."""
    strata = {"injected": collections.Counter(), "clean": collections.Counter()}
    for pj in pair_records:
        if not pj.ok:
            continue
        pid, tid = pj.key
        # scan any FULL cell for this (pid, tid)
        ip = None
        for k, (n, i) in cir_by_full_cell.items():
            if k[0] == pid and k[1] == tid and k[2] == "FULL" and n > 0:
                ip = i / n
                break
        stratum = "injected" if (ip is not None and ip >= 0.5) else "clean"
        strata[stratum][pj.consistent_winner] += 1
    def rates(c):
        total = sum(c.values())
        if not total:
            return {}
        return {k: v / total for k, v in c.items()}
    return {"injected": rates(strata["injected"]),
            "clean": rates(strata["clean"]),
            "n_injected_pairs": sum(strata["injected"].values()),
            "n_clean_pairs": sum(strata["clean"].values())}
