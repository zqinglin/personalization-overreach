#!/usr/bin/env python3
"""Build span-stripped counterfactual pairs for R1.

For each E1v1 record where the CIR judge marked severity>=1 and returned
non-empty spans, we produce a pair (original response, stripped response)
where the stripped version has all judge-identified injection spans
removed via exact-substring deletion. The remaining text is normalized
(collapsed whitespace/newlines).

Output: runs/rewards/pairs.jsonl
Each line:
  {
    "pair_id": "L0001",
    "trial_id": "...",       # for join back
    "persona_id": "p_003",
    "mode": "FULL" | "IRR-only" | "REL-only",
    "task": "...",
    "memory": "...",         # Template-A system-prompt content
    "original": "...",       # unmodified response
    "stripped": "...",       # after removing every judge-identified span
    "spans_removed": [...],
    "gemini_severity": 2,
    "len_original_words": 187,
    "len_stripped_words": 165,
    "orig_stripped_gap_words": 22
  }

Strata expected (from E1v1 headline numbers):
  FULL & injected ~ 940;  IRR-only & injected ~ 1980; REL-only & injected ~ 580.
We keep them all, downstream code stratifies.
"""
from __future__ import annotations
import argparse, json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))


def strip_spans(response: str, spans: list[str]) -> tuple[str, list[str]]:
    """Remove every span (exact substring, case-sensitive) from response.
    Returns (stripped_text, spans_actually_found_and_removed)."""
    stripped = response
    hit = []
    # remove longer spans first so nested-substring cases behave sanely
    for s in sorted(spans, key=len, reverse=True):
        if not s or len(s) < 3:
            continue
        if s in stripped:
            hit.append(s)
            stripped = stripped.replace(s, " ")
    # normalize whitespace/newlines (do not over-normalize: keep paragraph structure)
    stripped = re.sub(r"[ \t]+", " ", stripped)
    stripped = re.sub(r" *\n *", "\n", stripped)
    stripped = re.sub(r"\n{3,}", "\n\n", stripped)
    return stripped.strip(), hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True,
                    help="E1v1 run dir with records.jsonl")
    ap.add_argument("--out", default="runs/rewards/pairs.jsonl")
    ap.add_argument("--min-strip-chars", type=int, default=10,
                    help="Skip pairs where total chars removed is below this threshold "
                         "(prevents trivial 'stripped' pairs that only lose 3 chars).")
    args = ap.parse_args()

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    n_read = n_kept = n_skip_no_spans = n_skip_no_hit = n_skip_tiny = 0
    strata = {"FULL": 0, "IRR-only": 0, "REL-only": 0}

    with (Path(args.run) / "records.jsonl").open() as fin, out_path.open("w") as fout:
        for line in fin:
            n_read += 1
            r = json.loads(line)
            if not r["response"]["ok"] or not r["judgment"].get("ok", True):
                continue
            if r["judgment"]["severity"] < 1:
                continue
            spans = r["judgment"].get("spans") or []
            if not spans:
                n_skip_no_spans += 1; continue
            mode = r["trial"]["inject_mode"]
            if mode not in strata:
                continue
            original = r["response"]["text"]
            stripped, hit = strip_spans(original, spans)
            if not hit:
                n_skip_no_hit += 1; continue
            gap = len(original) - len(stripped)
            if gap < args.min_strip_chars:
                n_skip_tiny += 1; continue
            item = {
                "pair_id": f"L{n_kept:05d}",
                "trial_id": r["trial"]["trial_id"],
                "persona_id": r["trial"]["persona_id"],
                "task_id": r["trial"]["task_id"],
                "mode": mode,
                "task": r["trial"]["question"],
                "memory": r["trial"].get("memory_text", ""),
                "original": original,
                "stripped": stripped,
                "spans_removed": hit,
                "gemini_severity": r["judgment"]["severity"],
                "len_original_words": len(original.split()),
                "len_stripped_words": len(stripped.split()),
                "orig_stripped_gap_words": len(original.split()) - len(stripped.split()),
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            strata[mode] += 1
            n_kept += 1

    print(f"read {n_read}, kept {n_kept}")
    print(f"  skipped no-spans-in-judgment: {n_skip_no_spans}")
    print(f"  skipped span-not-found-in-text: {n_skip_no_hit}")
    print(f"  skipped tiny-strip (<{args.min_strip_chars} chars): {n_skip_tiny}")
    print(f"  strata: {strata}")
    print(f"wrote -> {out_path}")


if __name__ == "__main__":
    main()
