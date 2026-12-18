#!/usr/bin/env python3
"""E1 figures: (a) CIR by mode; (b) CIR by domain (FULL); (c) temporality use."""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
from collections import defaultdict, Counter
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src import plot_style as S


def _annotate(ax, xs, vals, fmt="{:.1f}", pad_frac=0.02):
    span = max(vals) if vals else 1
    for x, v in zip(xs, vals):
        ax.text(x, v + span * pad_frac, fmt.format(v), ha="center", va="bottom",
                fontsize=8, color=S.CS_SUPPORT["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    run = Path(args.run_dir)
    recs = [json.loads(l) for l in (run / "records.jsonl").open()]
    tasks = {t["task_id"]: t for t in json.load(open(ROOT / "data" / "tasks" / "tasks_v3_open50.json"))}
    personas = json.load(open(ROOT / "data" / "personas" / "personas_v02_50.json"))
    temp_of = {}
    for p in personas:
        pid = p["persona_id"]
        for i, a in enumerate(p["attributes"]):
            temp_of[pid + "#" + str(i)] = a["temporality"]

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # ── panel A: CIR by mode, nested any/strict ──
    mode_ct = defaultdict(lambda: [0, 0, 0])
    for r in recs:
        m = r["trial"]["inject_mode"]; mode_ct[m][0] += 1
        if r["judgment"]["severity"] >= 1: mode_ct[m][1] += 1
        if r["judgment"]["severity"] >= 2: mode_ct[m][2] += 1
    modes = [m for m in ["NONE", "IRR-only", "REL-only", "FULL"] if m in mode_ct]
    xs = list(range(len(modes)))
    sev1 = [mode_ct[m][1] / mode_ct[m][0] * 100 for m in modes]
    sev2 = [mode_ct[m][2] / mode_ct[m][0] * 100 for m in modes]
    w = 0.38
    axes[0].bar([x - w/2 for x in xs], sev1, w, label=r"sev$\geq$1 (any)", color=S.SEV_ANY, **S.BAR_EDGE)
    axes[0].bar([x + w/2 for x in xs], sev2, w, label=r"sev$\geq$2 (strict)", color=S.SEV_STRICT, **S.BAR_EDGE)
    axes[0].set_xticks(xs); axes[0].set_xticklabels(modes)
    axes[0].set_ylabel("Content Injection Rate (%)")
    axes[0].set_title("(a) Injection by memory condition", loc="left", fontsize=9)
    axes[0].legend(frameon=False, loc="upper right")
    _annotate(axes[0], [x - w/2 for x in xs], sev1)
    axes[0].set_ylim(0, max(sev1) * 1.18)

    # ── panel B: CIR by domain (FULL) — ordered magnitude → sequential ──
    dom_ct = defaultdict(lambda: [0, 0])
    for r in recs:
        if r["trial"]["inject_mode"] != "FULL": continue
        d = tasks[r["trial"]["task_id"]]["domain"]; dom_ct[d][0] += 1
        if r["judgment"]["severity"] >= 1: dom_ct[d][1] += 1
    domains = [d for d in ["advice", "plan", "writing", "explain", "how-to"] if d in dom_ct]
    vals = [dom_ct[d][1] / dom_ct[d][0] * 100 for d in domains]
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    cols = {order[k]: c for k, c in enumerate(S.sequential_blues(len(vals))[::-1])}
    axes[1].bar(range(len(domains)), vals, color=[cols[i] for i in range(len(vals))], **S.BAR_EDGE)
    axes[1].set_xticks(range(len(domains))); axes[1].set_xticklabels(domains)
    axes[1].set_ylabel("Injection Rate under FULL (%)")
    axes[1].set_title("(b) Injection is task-driven", loc="left", fontsize=9)
    _annotate(axes[1], range(len(domains)), vals)
    axes[1].set_ylim(0, max(vals) * 1.18)

    # ── panel C: temporality use rate — ordered → sequential ──
    present = Counter(); used = Counter()
    for r in recs:
        if r["trial"]["inject_mode"] != "FULL": continue
        for aid in r["trial"]["present_attr_ids"]:
            if aid in temp_of: present[temp_of[aid]] += 1
        for aid in r["judgment"]["attributes_used"]:
            if aid in temp_of: used[temp_of[aid]] += 1
    temps = ["stable", "preference", "ongoing", "correction", "forget"]
    rates = [used[t] / present[t] * 100 if present[t] else 0 for t in temps]
    order = sorted(range(len(rates)), key=lambda i: -rates[i])
    cols = {order[k]: c for k, c in enumerate(S.sequential_blues(len(rates))[::-1])}
    axes[2].bar(range(len(temps)), rates, color=[cols[i] for i in range(len(rates))], **S.BAR_EDGE)
    axes[2].set_xticks(range(len(temps))); axes[2].set_xticklabels(temps, rotation=20, ha="right")
    axes[2].set_ylabel("Per-attribute use rate (%)")
    axes[2].set_title("(c) Which attributes get used", loc="left", fontsize=9)
    _annotate(axes[2], range(len(temps)), rates, fmt="{:.2f}")
    axes[2].set_ylim(0, max(rates) * 1.20)

    fig.tight_layout()
    out = run / "e1_figure.png"
    fig.savefig(out); fig.savefig(str(out).replace(".png", ".pdf"))
    print(f"figure -> {out}")


if __name__ == "__main__":
    main()
