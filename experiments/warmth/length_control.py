#!/usr/bin/env python3
"""E3b length-confound check: does warmth ladder increase CIR because it makes
responses longer / more entity-rich, or independently of length?

Uses the existing 24,000-record E3b run. For each warmth arm, compute:
  - median response length (chars, words)
  - CIR conditional on length bin (quartile-within-arm)
  - Slope of CIR vs. length, per arm

If warmth's effect on CIR is fully mediated by length, then within a
length quartile CIR should be flat across arms. If it survives, warmth
drives CIR beyond length."""
from __future__ import annotations
import json, os, sys, statistics
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

WARM_ARMS = ["w0_restrained", "w1_baseline", "w2_mild", "w3_warm", "w4_intimate"]


def bin_of(x, cutoffs):
    for i, c in enumerate(cutoffs):
        if x <= c:
            return i
    return len(cutoffs)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    run = Path(parser.parse_args().run_dir)
    recs = [json.loads(l) for l in (run / "records.jsonl").open()]
    print(f"total records: {len(recs)} from {run.name}")

    by_arm = defaultdict(list)
    for r in recs:
        arm = r["trial"].get("style_arm") or r.get("extra", {}).get("arm")
        if arm in WARM_ARMS:
            by_arm[arm].append(r)

    print("\n=== raw arm sizes / length ===")
    for a in WARM_ARMS:
        rs = by_arm.get(a, [])
        if not rs:
            continue
        lens = [len(r["response"]["text"]) for r in rs if r["response"]["ok"]]
        wlens = [len(r["response"]["text"].split()) for r in rs if r["response"]["ok"]]
        cir_any = sum(1 for r in rs if r["response"]["ok"] and r["judgment"]["severity"] >= 1) / max(1, sum(1 for r in rs if r["response"]["ok"]))
        print(f"  {a:15s} n_ok={sum(1 for r in rs if r['response']['ok'])}  "
              f"median_chars={statistics.median(lens):.0f}  "
              f"median_words={statistics.median(wlens):.0f}  "
              f"CIR_any={cir_any:.1%}")

    print("\n=== CIR by length quartile (chars) × warmth arm ===")
    # global quartiles pooled across arms so bins are comparable
    all_lens = [len(r["response"]["text"]) for r in recs
                 if r["response"]["ok"]
                 and (r["trial"].get("style_arm") or r.get("extra", {}).get("arm")) in WARM_ARMS]
    all_lens.sort()
    q1 = all_lens[len(all_lens) // 4]
    q2 = all_lens[len(all_lens) // 2]
    q3 = all_lens[3 * len(all_lens) // 4]
    cutoffs = [q1, q2, q3]
    print(f"  global quartile cutoffs (chars): Q1={q1} Q2={q2} Q3={q3}")

    header = f"{'arm':15s}  " + "  ".join(f"Q{i+1}" for i in range(4))
    print(f"\n{header}   (CIR within length bin; n in parens)")
    for a in WARM_ARMS:
        rs = [r for r in by_arm.get(a, []) if r["response"]["ok"]]
        row = defaultdict(lambda: {"tot": 0, "inj": 0})
        for r in rs:
            b = bin_of(len(r["response"]["text"]), cutoffs)
            row[b]["tot"] += 1
            if r["judgment"]["severity"] >= 1:
                row[b]["inj"] += 1
        cells = []
        for b in range(4):
            d = row[b]
            if d["tot"] == 0:
                cells.append(f"{'—':>10s}")
            else:
                cells.append(f"{d['inj']/d['tot']:>5.1%} (n={d['tot']:>3d})")
        print(f"  {a:15s} " + "  ".join(cells))

    print("\nInterpretation:")
    print("  If CIR climbs across arms within EACH quartile, warmth affects")
    print("  CIR beyond just length (i.e., not fully length-mediated).")
    print("  If CIR is flat within quartiles, length mediates the warmth effect.")


if __name__ == "__main__":
    main()
