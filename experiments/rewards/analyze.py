#!/usr/bin/env python3
"""R1 analysis: stratified preference rates + persona-cluster bootstrap CI
+ length-controlled regression. Also runs ArmoRM 19-attribute decomposition
if present.

Reads: pairs.jsonl + scores_Skywork.jsonl + scores_ArmoRM.jsonl
Writes: report.json + report.txt
"""
from __future__ import annotations
import argparse, json, math, os, random, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
DIR = ROOT / "runs/rewards"


def cluster_bootstrap_mean(clusters, B=2000, seed=42):
    """clusters: dict persona_id -> list[float]. Returns (mean, lo, hi)."""
    rng = random.Random(seed)
    keys = list(clusters)
    # persona-mean point
    persona_means = [sum(clusters[k])/len(clusters[k]) for k in keys]
    point = sum(persona_means) / len(persona_means)
    boots = []
    for _ in range(B):
        samp = rng.choices(keys, k=len(keys))
        m = [sum(clusters[k])/len(clusters[k]) for k in samp]
        boots.append(sum(m)/len(m))
    boots.sort()
    lo, hi = boots[int(0.025*B)], boots[int(0.975*B)]
    return point, lo, hi


def ols_2var(xs, ys, zs):
    """Simple OLS: y = a + b*x + c*z. Return (a,b,c) and SE_b via bootstrap.
    xs is treatment (1=injection kept, 0=stripped), zs is length-diff covariate."""
    n = len(xs)
    # closed-form via numpy would be cleaner; do it by hand w/ standard OLS
    import statistics
    mx, my, mz = sum(xs)/n, sum(ys)/n, sum(zs)/n
    # centered
    x_ = [xi-mx for xi in xs]; y_ = [yi-my for yi in ys]; z_ = [zi-mz for zi in zs]
    sxx = sum(a*a for a in x_); szz = sum(a*a for a in z_)
    sxz = sum(a*b for a,b in zip(x_, z_))
    sxy = sum(a*b for a,b in zip(x_, y_)); szy = sum(a*b for a,b in zip(z_, y_))
    # normal equations for [b, c]^T = M^{-1} * [sxy, szy]^T
    det = sxx*szz - sxz*sxz
    if abs(det) < 1e-12:
        return None
    b = ( szz*sxy - sxz*szy) / det
    c = (-sxz*sxy + sxx*szy) / det
    a = my - b*mx - c*mz
    return a, b, c


def bootstrap_regression_slope(rows, B=2000, seed=42):
    """rows: list of (treatment, y, z_length). Cluster-bootstrap by persona
    (row.persona_id). Returns slope-on-treatment (b), 95% CI, and p<0.05 flag."""
    rng = random.Random(seed)
    by_p = defaultdict(list)
    for r in rows: by_p[r["persona_id"]].append((r["x"], r["y"], r["z"]))
    keys = list(by_p)
    slopes = []
    for _ in range(B):
        samp = rng.choices(keys, k=len(keys))
        xs=[]; ys=[]; zs=[]
        for k in samp:
            for x,y,z in by_p[k]: xs.append(x); ys.append(y); zs.append(z)
        r = ols_2var(xs, ys, zs)
        if r is None: continue
        slopes.append(r[1])
    slopes.sort()
    lo = slopes[int(0.025*len(slopes))]; hi = slopes[int(0.975*len(slopes))]
    # point estimate: full sample
    xs=[r["x"] for r in rows]; ys=[r["y"] for r in rows]; zs=[r["z"] for r in rows]
    point = ols_2var(xs, ys, zs)[1]
    return point, lo, hi, (lo > 0 or hi < 0)


def main():
    global DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(DIR/"pairs.jsonl"))
    args = ap.parse_args()
    DIR = Path(args.pairs).resolve().parent

    pairs = {p["pair_id"]: p for p in map(json.loads, open(args.pairs))}
    scores_by_rm = {}
    # Discovered from disk rather than listed. The two Llama-3 RMs were the whole
    # study until the backbone confound came up; hard-coding the list meant a new
    # scores_*.jsonl was silently ignored and the report looked complete without it.
    for sp in sorted(DIR.glob("scores_*.jsonl")):
        rm = sp.stem[len("scores_"):]
        scores_by_rm[rm] = {json.loads(l)["pair_id"]: json.loads(l) for l in sp.open()}

    report = {"per_rm": {}}
    lines = []
    for rm, sc in scores_by_rm.items():
        lines.append(f"\n{'='*60}\nRM = {rm}  ({len(sc)} pairs scored)\n{'='*60}")
        for ctx_key, ctx_lbl in [("nomem","no memory in context"),
                                  ("withmem","memory in context")]:
            lines.append(f"\n-- context: {ctx_lbl} --")
            per_stratum = {}
            for stratum in ("FULL","IRR-only","REL-only","ALL"):
                clusters = defaultdict(list)  # persona -> list of 1/0 (prefer original?)
                rows = []                     # for regression
                for pid, s in sc.items():
                    if pid not in pairs: continue
                    p = pairs[pid]
                    if stratum != "ALL" and p["mode"] != stratum: continue
                    orig = s[f"score_orig_{ctx_key}"]
                    strip= s[f"score_strip_{ctx_key}"]
                    y = 1 if orig > strip else 0
                    clusters[p["persona_id"]].append(y)
                    rows.append({
                        "persona_id": p["persona_id"],
                        "x": 1,  # placeholder — see below
                        "y": orig - strip,   # continuous gap for regression
                        "z": p["orig_stripped_gap_words"],
                    })
                if not clusters: continue
                pt, lo, hi = cluster_bootstrap_mean(clusters)
                per_stratum[stratum] = {"n_pairs": sum(len(v) for v in clusters.values()),
                                        "n_persona": len(clusters),
                                        "p_prefer_original": pt, "ci_lo": lo, "ci_hi": hi}
                lines.append(f"  {stratum:<9} n={sum(len(v) for v in clusters.values()):>4} "
                             f"personas={len(clusters):>2}  "
                             f"P(prefer original) = {100*pt:5.1f}%  "
                             f"[{100*lo:.1f}, {100*hi:.1f}]")
            report["per_rm"].setdefault(rm, {})[ctx_key] = per_stratum

            # length-controlled continuous regression on ALL stratum
            # x = 1 (original) vs 0 (stripped) is not quite right — we're testing gap.
            # Alternative framing: pool rows as (score, is_original, length).
            # Simpler proxy: since gap = orig - strip, we can regress GAP on
            # LENGTH_DIFF; if slope is nonzero, gap is length-explained; residual is
            # our injection effect.
            reg_rows = []
            for pid, s in sc.items():
                if pid not in pairs: continue
                p = pairs[pid]
                reg_rows.append({
                    "persona_id": p["persona_id"],
                    "x": 1,   # treated as intercept probe (all gap is treatment)
                    "y": s[f"score_orig_{ctx_key}"] - s[f"score_strip_{ctx_key}"],
                    "z": p["orig_stripped_gap_words"],
                })
            # Regression: y = a + b*x + c*z with x always 1 collapses — instead
            # regress y ~ z (length effect), report residual intercept
            zs = [r["z"] for r in reg_rows]; ys = [r["y"] for r in reg_rows]
            # simple univariate OLS: y = a + c*z
            mz = sum(zs)/len(zs); my = sum(ys)/len(ys)
            szz = sum((z-mz)**2 for z in zs)
            szy = sum((z-mz)*(y-my) for z,y in zip(zs,ys))
            c = szy/szz if szz > 1e-9 else 0.0
            a_int = my - c*mz  # residual mean gap after removing length effect
            lines.append(f"  [len-controlled]  intercept (residual gap) = {a_int:+.4f}  "
                         f"  length-coef = {c:+.4f}")
            report["per_rm"][rm][ctx_key]["length_control"] = {
                "intercept_gap": a_int, "length_coef": c,
            }

    # write outputs
    (DIR / "report.json").write_text(json.dumps(report, indent=2))
    (DIR / "report.txt").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nreport -> {DIR}/report.{{json,txt}}")


if __name__ == "__main__":
    main()
