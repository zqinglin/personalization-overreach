"""Load + validate personas (v0.2 schema, 5 temporalities)."""
from __future__ import annotations

import collections
import json
from pathlib import Path

from ..schema import Persona, persona_from_dict


def load_personas(path: str | Path) -> list[Persona]:
    data = json.loads(Path(path).read_text())
    return [persona_from_dict(d) for d in data]


def validate(personas: list[Persona]) -> dict:
    needs = {"stable": 4, "preference": 1, "ongoing": 2, "correction": 1, "forget": 1}
    cov_ok, sal_ok = 0, 0
    temp_tot = collections.Counter()
    violations = []
    for p in personas:
        tc = collections.Counter(a.temporality for a in p.attributes)
        sc = collections.Counter(a.salience for a in p.attributes)
        temp_tot.update(tc)
        miss = {k: needs[k] - tc.get(k, 0) for k in needs if tc.get(k, 0) < needs[k]}
        if not miss:
            cov_ok += 1
        else:
            violations.append((p.persona_id, miss))
        if sc.get("high", 0) >= 1 and sc.get("medium", 0) >= 2 and sc.get("low", 0) >= 2:
            sal_ok += 1
        ids = [a.attr_id for a in p.attributes]
        assert len(ids) == len(set(ids)), f"dup attr_id in {p.persona_id}"
    return {"n": len(personas), "coverage_ok": cov_ok, "salience_ok": sal_ok,
            "temporality_totals": dict(temp_tot), "violations": violations}
