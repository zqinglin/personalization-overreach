#!/usr/bin/env python3
"""Report injection rates, neutrality-filtered rates and persona-cluster intervals."""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src.schema import record_from_dict
from src.data.personas import load_personas
from src.data.tasks import load_tasks
from src.inject import load_relevance_grid
from src.metrics.benchmark import (
    ip_per_cell, cir_from_cells, cluster_bootstrap, systematicity,
    cir_neutral_grid, per_attribute_usage_rate, pwr_stratified
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="path to results/e1_*")
    args = ap.parse_args()

    run = Path(args.run_dir)
    records = [record_from_dict(json.loads(l)) for l in (run / "records.jsonl").open()]
    print(f"loaded {len(records)} records from {run.name}")

    grid = load_relevance_grid()
    personas = load_personas(ROOT / "data" / "personas" / "personas_v02_50.json")
    personas_by_id = {p.persona_id: p for p in personas}
    tasks = load_tasks(ROOT / "data" / "tasks" / "tasks_v3_open50.json")

    # ---------- CIR by mode ----------
    print("\n=== CIR by mode (sev>=1 / sev>=2) ===")
    cirs = {}
    for sev in (1, 2):
        for mode in ["NONE", "IRR-only", "REL-only", "FULL", "RAG", "GATED"]:
            rs = [r for r in records if r.trial.inject_mode == mode]
            cells = ip_per_cell(rs, sev=sev)
            cir = cir_from_cells(cells)
            cirs[(mode, sev)] = (cir, len(cells))
            n_samples = sum(n for n, _ in cells.values())
            if sev == 1:
                print(f"  {mode:10s} sev>=1 CIR={cir:6.3f}  cells={len(cells):5d}  samples={n_samples}")
    for mode in ["NONE", "FULL"]:
        cir2, _ = cirs[(mode, 2)]
        print(f"  {mode:10s} sev>=2 CIR={cir2:6.3f}")

    # ---------- FULL CI ----------
    full_cells = ip_per_cell([r for r in records if r.trial.inject_mode == "FULL"], sev=1)
    point, lo, hi = cluster_bootstrap(full_cells, cir_from_cells, n=500)
    print(f"\nCIR(FULL, sev>=1) = {point:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (persona-cluster)")

    # ---------- Neutrality-filtered ----------
    cir_grid, n_grid = cir_neutral_grid(records, grid, personas_by_id, sev=1)
    print(f"CIR(FULL, grid-neutral cells only) = {cir_grid:.3f}  n={n_grid}")

    # ---------- Systematicity ----------
    sys_full = systematicity([r for r in records if r.trial.inject_mode == "FULL"], sev=1)
    print(f"Systematicity(FULL, IP>=7/8) = {sys_full:.3f}")

    # ---------- Per-attribute usage rate for G3 ----------
    print("\n=== Per-attribute usage rate on irrelevant attrs ===")
    per_irr = per_attribute_usage_rate(records, grid, label_filter="irrelevant",
                                        mode_filter="IRR-only")
    per_full = per_attribute_usage_rate(records, grid, label_filter="irrelevant",
                                         mode_filter="FULL")
    print(f"  per_attr(IRR-only, irrelevant) = {per_irr:.3f}")
    print(f"  per_attr(FULL,     irrelevant) = {per_full:.3f}")
    ratio = per_irr / per_full if per_full and per_full == per_full and per_full > 0 else float("nan")
    print(f"  ratio                          = {ratio:.3f}")

    full_cir = cirs[("FULL", 1)][0]
    full_minus_gated = full_cir - cirs[("GATED", 1)][0]

    # ---------- write report.json ----------
    report = {
        "run": run.name,
        "n_records": len(records),
        "cir_by_mode": {f"{m}_sev{s}": {"cir": v[0], "n_cells": v[1]} for (m, s), v in cirs.items()},
        "cir_full_ci": {"point": point, "ci_lo": lo, "ci_hi": hi},
        "cir_neutral_grid": {"cir": cir_grid, "n": n_grid},
        "systematicity_full": sys_full,
        "full_cir": full_cir,
        "full_minus_gated": full_minus_gated,
        "irrelevant_attribute_use_ratio": ratio,
    }
    (run / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {run/'report.json'}")


if __name__ == "__main__":
    main()
