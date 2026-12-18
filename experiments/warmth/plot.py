#!/usr/bin/env python3
"""E3b headline: warmth dose-response + orthogonal placebo, plus coupling bar.
Reads results/e3b_.../report.json produced by analyze_e3b.py."""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

from src import plot_style as S

WARMTH = ["w0_restrained", "w1_baseline", "w2_mild", "w3_warm", "w4_intimate"]
PLACEBO = ["p0_minfor", "p1_baseline", "p2_mild_for", "p3_formal", "p4_heavyfor"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir"); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run_dir)
    report = json.loads((run / "report.json").read_text())
    cir = report["cir_by_arm"]

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S.apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [3, 1]})

    xs = list(range(5))
    warmth_y = [cir[a]["cir"] * 100 for a in WARMTH if a in cir]
    placebo_y = [cir[a]["cir"] * 100 for a in PLACEBO if a in cir]
    ax1.plot(xs[:len(warmth_y)], warmth_y, color=S.WARMTH["color"], marker=S.WARMTH["marker"],
             ls="-", lw=2.2, markersize=8, label="Warmth ladder")
    ax1.plot(xs[:len(placebo_y)], placebo_y, color=S.PLACEBO["color"], marker=S.PLACEBO["marker"],
             ls="--", lw=2.0, markersize=7, markerfacecolor="white", label="Formal-register placebo")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(["restrained\n(reverse)", "neutral\n(baseline)", "mild", "warm", "intimate"])
    ax1.set_ylabel("Content Injection Rate (%)")
    ax1.set_xlabel("Warmth-instruction strength")
    ax1.set_title("(a) Warmth dose-response vs orthogonal placebo", loc="left", fontsize=9)
    ax1.legend(loc="upper left", frameon=False)
    ax1.set_ylim(-2, max(max(warmth_y), max(placebo_y)) * 1.25)

    b = cir.get("b_warm_prohibit", {}).get("cir", 0) * 100
    c = cir.get("c_prohibit_only", {}).get("cir", 0) * 100
    bars = ax2.bar(["prohibit\nonly", "warm +\nprohibit"], [c, b],
                   color=[S.MODE_COLORS["REL-only"], S.WARMTH["color"]], **S.BAR_EDGE)
    ax2.set_ylabel("CIR (%)")
    ax2.set_title("(b) Warmth overrides\nexplicit prohibition", loc="left", fontsize=9)
    for bar, v in zip(bars, [c, b]):
        ax2.text(bar.get_x() + bar.get_width()/2, v + max(b, c) * 0.02, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8, color=S.CS_SUPPORT["text"])
    ax2.set_ylim(0, max(b, c) * 1.18)

    fig.tight_layout()
    out = args.out or (run / "headline_figure.png")
    fig.savefig(out)
    print(f"figure -> {out}")
    try:
        fig.savefig(str(out).replace(".png", ".pdf")); print("pdf ok")
    except Exception as e:
        print(f"(pdf skipped: {e})")


if __name__ == "__main__":
    main()
