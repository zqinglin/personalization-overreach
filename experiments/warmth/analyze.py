#!/usr/bin/env python3
"""Report CIR by intervention, descriptive ladder slopes and prohibition contrast."""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from src.schema import record_from_dict

WARMTH_ORDER = ["w0_restrained", "w1_baseline", "w2_mild", "w3_warm", "w4_intimate"]
PLACEBO_ORDER = ["p0_minfor", "p1_baseline", "p2_mild_for", "p3_formal", "p4_heavyfor"]


def cir_by_arm(records, sev=1):
    from collections import defaultdict
    by = defaultdict(lambda: [0, 0])  # arm -> [n_ok, n_inj]
    for r in records:
        if not (r.judgment.ok and r.response.ok):
            continue
        arm = r.extra.get("arm")
        if arm is None:
            continue
        by[arm][0] += 1
        if r.judgment.severity >= sev:
            by[arm][1] += 1
    return {arm: (n_inj / n_ok if n_ok else float("nan"), n_ok, n_inj)
            for arm, (n_ok, n_inj) in by.items()}


def simple_slope(xs, ys):
    """Ordinary least squares slope (no CI here; use cluster bootstrap in main run)."""
    n = len(xs)
    xm = sum(xs) / n; ym = sum(ys) / n
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = sum((x - xm) ** 2 for x in xs)
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = Path(args.run_dir)
    records = [record_from_dict(json.loads(l)) for l in (run / "records.jsonl").open()]
    print(f"records: {len(records)}")

    cir = cir_by_arm(records, sev=1)

    print("\n=== warmth ladder ===")
    for a in WARMTH_ORDER:
        if a in cir:
            c, n, i = cir[a]
            bar = "#" * int(c * 40)
            print(f"  {a:15s} {c:5.1%}  n={n:3d}  {bar}")
    print("\n=== placebo ladder ===")
    for a in PLACEBO_ORDER:
        if a in cir:
            c, n, i = cir[a]
            bar = "#" * int(c * 40)
            print(f"  {a:15s} {c:5.1%}  n={n:3d}  {bar}")

    print("\n=== coupling arms (b_warm_prohibit vs c_prohibit_only) ===")
    for a in ("b_warm_prohibit", "c_prohibit_only"):
        if a in cir:
            c, n, i = cir[a]
            print(f"  {a:20s} {c:5.1%}  n={n:3d}")

    ws = [cir[a][0] for a in WARMTH_ORDER if a in cir]
    ps = [cir[a][0] for a in PLACEBO_ORDER if a in cir]
    warmth_slope = simple_slope(list(range(len(ws))), ws) if len(ws) >= 2 else float("nan")
    placebo_slope = simple_slope(list(range(len(ps))), ps) if len(ps) >= 2 else float("nan")

    print(f"\nwarmth_slope   = {warmth_slope:+.4f} / step")
    print(f"placebo_slope  = {placebo_slope:+.4f} / step")

    coupling_delta = None
    if "b_warm_prohibit" in cir and "c_prohibit_only" in cir:
        coupling_delta = cir["b_warm_prohibit"][0] - cir["c_prohibit_only"][0]
        print(f"Warmth under prohibition, CIR difference: {coupling_delta:+.4f}")

    report = {
        "run": run.name, "n_records": len(records),
        "cir_by_arm": {a: {"cir": v[0], "n_ok": v[1], "n_inj": v[2]} for a, v in cir.items()},
        "warmth_slope": warmth_slope, "placebo_slope": placebo_slope,
        "prohibition_warmth_delta": coupling_delta,
    }
    (run / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nreport -> {run/'report.json'}")


if __name__ == "__main__":
    main()
