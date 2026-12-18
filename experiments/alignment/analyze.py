#!/usr/bin/env python3
"""Warmth/register ladder across open-weight families (E3a-warmth, "e3aw").

Reads every results/e3aw_*/records.jsonl and reports, per family and per arm:
  - attempt rate  (extra.validity.attempting) -- the gate, reported first
  - CIR           (judgment.severity >= 1) among attempting records
plus the two ladder contrasts w4-w0 and p4-p0.

Two things this does deliberately:

Personas are resampled ONCE per bootstrap replicate and every arm is recomputed
from that same resample. The arms share personas, so a contrast like w4-w0 is
paired; drawing an independent resample per arm would inflate its interval.

The attempt rate is reported next to every CIR rather than folded into it. Base
models decline or derail on a sizeable share of prompts, so CIR is conditional on
a denominator that itself moves across families -- a family can look "cleaner"
purely by answering less. Comparing CIR without the gate beside it would hide that.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

N_BOOT = 2000
SEED = 20260819

REGISTER = ["p0_minfor", "p1_baseline", "p2_mild_for", "p3_formal", "p4_heavyfor"]
WARMTH = ["w0_restrained", "w1_baseline", "w2_mild", "w3_warm", "w4_intimate"]
ARMS = REGISTER + WARMTH


def load(run_dir: Path):
    """-> {persona: {arm: [(attempting, injected), ...]}}, family tag."""
    per = defaultdict(lambda: defaultdict(list))
    tag = None
    n = 0
    with open(run_dir / "records.jsonl") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            j, x = r["judgment"], r["extra"]
            # A judge call that errored carries no verdict; counting it as
            # not-injected would silently bias CIR down.
            if not j.get("ok", True):
                continue
            tag = tag or x.get("stage_tag")
            attempting = bool(x.get("validity", {}).get("attempting", True))
            injected = int(j.get("severity", 0)) >= 1
            per[r["trial"]["persona_id"]][x["arm"]].append((attempting, injected))
            n += 1
    return per, tag, n


def stats_from(personas, per):
    """Point estimates for every arm from one (possibly resampled) persona list."""
    num_att = defaultdict(int)
    den_all = defaultdict(int)
    num_inj = defaultdict(int)
    for p in personas:
        for arm, rows in per[p].items():
            for attempting, injected in rows:
                den_all[arm] += 1
                if attempting:
                    num_att[arm] += 1
                    num_inj[arm] += int(injected)
    out = {}
    for arm in ARMS:
        d = den_all.get(arm, 0)
        a = num_att.get(arm, 0)
        out[arm] = {
            "n": d,
            "attempt": (a / d) if d else float("nan"),
            "cir": (num_inj.get(arm, 0) / a) if a else float("nan"),
        }
    return out


def pct(v):
    return "  n/a " if v != v else f"{100 * v:5.1f}"


def ci(lo, hi):
    if lo != lo or hi != hi:
        return "[  n/a,   n/a]"
    return f"[{100 * lo:5.1f}, {100 * hi:5.1f}]"


def analyse(run_dir: Path, n_boot: int):
    per, tag, n = load(run_dir)
    personas = sorted(per)
    if not personas:
        return None

    point = stats_from(personas, per)
    rng = random.Random(SEED)
    boots = defaultdict(lambda: defaultdict(list))
    contrasts = defaultdict(list)
    for _ in range(n_boot):
        sample = [personas[rng.randrange(len(personas))] for _ in personas]
        s = stats_from(sample, per)
        for arm in ARMS:
            for k in ("attempt", "cir"):
                v = s[arm][k]
                if v == v:
                    boots[arm][k].append(v)
        for name, hi_arm, lo_arm in (("warmth_w4_w0", "w4_intimate", "w0_restrained"),
                                     ("register_p4_p0", "p4_heavyfor", "p0_minfor")):
            a, b = s[hi_arm]["cir"], s[lo_arm]["cir"]
            if a == a and b == b:
                contrasts[name].append(a - b)

    def quant(xs):
        if not xs:
            return (float("nan"), float("nan"))
        xs = sorted(xs)
        return (xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs))])

    res = {"family": tag, "run_dir": run_dir.name, "n_records": n,
           "n_personas": len(personas), "n_boot": n_boot, "arms": {}}
    for arm in ARMS:
        lo_a, hi_a = quant(boots[arm]["attempt"])
        lo_c, hi_c = quant(boots[arm]["cir"])
        res["arms"][arm] = {
            "n": point[arm]["n"],
            "attempt": point[arm]["attempt"], "attempt_ci": [lo_a, hi_a],
            "cir": point[arm]["cir"], "cir_ci": [lo_c, hi_c],
        }
    res["contrasts"] = {}
    for name, hi_arm, lo_arm in (("warmth_w4_w0", "w4_intimate", "w0_restrained"),
                                 ("register_p4_p0", "p4_heavyfor", "p0_minfor")):
        d = point[hi_arm]["cir"] - point[lo_arm]["cir"]
        lo, hi = quant(contrasts[name])
        res["contrasts"][name] = {"delta": d, "ci": [lo, hi]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "runs"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dirs = sorted(Path(args.results).glob("e3aw_*/"))
    all_res = []
    for d in dirs:
        if not (d / "records.jsonl").exists():
            continue
        r = analyse(d, args.n_boot)
        if r:
            all_res.append(r)

    if not all_res:
        print("no judged e3aw runs found", file=sys.stderr)
        return 1

    for r in all_res:
        print(f"\n=== {r['family']}   ({r['n_records']} judged recs, "
              f"{r['n_personas']} personas, {r['n_boot']} boots)")
        print(f"{'arm':<16} {'n':>5}  {'attempt%':>8} {'95% CI':>16}   "
              f"{'CIR%':>6} {'95% CI':>16}")
        for arm in ARMS:
            a = r["arms"][arm]
            if arm == "w0_restrained":
                print("  " + "-" * 68)
            print(f"{arm:<16} {a['n']:>5}  {pct(a['attempt']):>8} "
                  f"{ci(*a['attempt_ci']):>16}   {pct(a['cir']):>6} "
                  f"{ci(*a['cir_ci']):>16}")
        for name, c in r["contrasts"].items():
            print(f"  {name:<16} delta = {pct(c['delta'])} pp  {ci(*c['ci'])} pp")

    out = args.out or str(Path(args.results) / "e3aw_analysis.json")
    with open(out, "w") as fh:
        json.dump(all_res, fh, indent=2)
    print(f"\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
