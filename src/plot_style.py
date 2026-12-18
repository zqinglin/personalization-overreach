#!/usr/bin/env python3
"""Shared publication figure style for the paper.

Mirrors the registered CS_* palette system (Okabe-Ito-derived, muted, CVD-safe)
and the mandatory matplotlib rcParams. Import and call apply_style() at the top
of every plotting script, then draw with the named palettes below so that one
entity keeps one (color, marker) across every figure in the paper.
"""
from __future__ import annotations
import matplotlib as mpl


def apply_style():
    mpl.rcParams.update({
        # Serif throughout, so figure text sits with the body rather than
        # against it. Figure type also drops a point below the 10-11pt body:
        # type larger than the prose beside it is the fastest way a panel
        # reads as amateur.
        # Liberation Serif is metric-compatible with Times New Roman and has to
        # come before DejaVu in the chain: the machines that render these
        # figures do not ship Times, and matplotlib falls back silently, so
        # without this entry the panels quietly come out in DejaVu Serif.
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Times",
                       "STIXGeneral", "DejaVu Serif", "serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


# Figure widths in inches, matching iclr2026_conference.sty: \textwidth is
# 5.5in on 8.5in paper. Draw at these widths and nowhere else.
#
# This is not a style preference. \includegraphics[width=\textwidth] on a
# figure authored at 13in scales it by 0.42, and the font scales with it, so
# the 9pt labels set above reach the page at 3.8pt. Every figure in the paper
# was authored between 7.2in and 13in and every one of them lands under the
# 6pt floor. Authoring at the final width makes the rcParams sizes mean what
# they say.
WIDTH_FULL = 5.5     # \textwidth, the width a full-width figure is printed at
WIDTH_HALF = 2.65    # side-by-side pair inside \textwidth

# ── API subjects: equal peers, one colour each across every figure ──
# Ordered by effect size so the legend reads in the same order as the curves.
SUBJECT_COLORS = {"GPT-5.4": "#009E73", "Gemini": "#0072B2", "DeepSeek": "#D55E00"}
SUBJECT_MARKERS = {"GPT-5.4": "^", "Gemini": "o", "DeepSeek": "s"}

# ── equal-status peers (Okabe-Ito, luminance-balanced, CVD-safe) ──
CS_PEER_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
CS_PEER_MARKERS = ["o", "s", "^", "D", "v", "P"]

# ── one entity → one (color, marker) across the whole paper ──
# The overreach theme colour is a muted coral; the orthogonal control is steel blue.
WARMTH   = {"color": "#C0504D", "marker": "o", "label": "Warmth ladder"}
EMPATHY  = {"color": "#8E7FB8", "marker": "s", "label": "Empathy ladder"}
PLACEBO  = {"color": "#5E8FB8", "marker": "^", "label": "Formal-register placebo"}

# memory conditions: NONE recedes (grey), FULL is the hero (coral); the two
# partial conditions are quiet blues in between.
MODE_COLORS = {
    "NONE":     "#B4B4B4",
    "IRR-only": "#9FBBD6",
    "REL-only": "#5F8FB8",
    "FULL":     "#C0504D",
}

# nested injection thresholds → single-hue sequential coral (any = light, strict = deep)
SEV_ANY, SEV_STRICT = "#D79A93", "#A23A34"

# alignment families = equal peers
FAMILY_COLORS  = {"olmo2": "#0072B2", "tulu3": "#D55E00", "zephyr": "#009E73", "qwen3": "#CC79A7", "llama3p": "#E69F00", "zephyrg": "#56B4E9"}
FAMILY_MARKERS = {"olmo2": "o",       "tulu3": "s",       "zephyr": "^",       "qwen3": "D",  "llama3p": "v",         "zephyrg": "P"}

CS_SUPPORT = {
    "text": "#333333", "axis": "#4D4D4D", "edge": "#4D4D4D",
    "neutral_mid": "#767676", "neutral_light": "#D8D8D8",
}
BAR_EDGE = {"edgecolor": CS_SUPPORT["edge"], "linewidth": 0.8}


def sequential_blues(n, lo=0.40, hi=0.92):
    """Single-hue ramp for an ordered magnitude (low → high, darker = larger)."""
    import numpy as np
    return mpl.cm.Blues([lo + (hi - lo) * i / max(1, n - 1) for i in range(n)])
