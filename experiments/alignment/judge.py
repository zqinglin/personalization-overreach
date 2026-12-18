#!/usr/bin/env python3
"""Metered judge pass over a base-warmth generation set.

Separated from generation because the two resources are nothing alike:
vLLM time on an idle A100 is free and parallel, judge calls cost money and are
rate-limited. Keeping them apart means a family can be regenerated for free,
and means the positive-control gate (diag_arm_response.py) can be consulted
before any spend.

Resume is keyed on (trial_id, arm) rather than trial_id alone: replicates
across arms are distinct observations that happen to share a persona and task.

Usage:
  python experiments/alignment/judge_warmth_gens.py results/e3aw_<tag>_<stamp> \\
      --workers 48 [--limit 500] [--arms w0_restrained,w4_intimate]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0,
                    help="judge at most this many (0 = all); use for a cost pilot")
    ap.add_argument("--arms", default="",
                    help="comma-separated arm subset (default: every arm present)")
    ap.add_argument("--per-cell", type=int, default=0,
                    help="keep at most K generations per (persona, arm) cell "
                         "(0 = all). Unlike --limit this stays balanced across "
                         "arms and keeps all 50 bootstrap clusters.")
    ap.add_argument("--no-validity", action="store_true",
                    help="skip the attempting-the-task gate; halves the call count "
                         "but should stay on for base checkpoints")
    args = ap.parse_args()

    from src.judge import judge_response
    from src.judge_ext import judge_validity
    from src.schema import Trial, Response, Record, to_dict

    run_dir = Path(args.run_dir)
    gens = [json.loads(l) for l in (run_dir / "generations.jsonl").open()]
    if args.arms:
        keep = set(args.arms.split(","))
        gens = [g for g in gens if g["arm"] in keep]

    rec_path = run_dir / "records.jsonl"
    done = set()
    if rec_path.exists():
        for line in rec_path.open():
            try:
                d = json.loads(line)
                done.add((d["trial"]["trial_id"], d.get("extra", {}).get("arm", "")))
            except Exception:
                pass
    if args.per_cell:
        # Deterministic by trial_id so a resume, or a rerun on another family,
        # selects the same tasks -- the families are only comparable if they are
        # judged on the same subset.
        from collections import defaultdict as _dd
        cells = _dd(list)
        for g in gens:
            cells[(g["trial"]["persona_id"], g["arm"])].append(g)
        kept = []
        for k in sorted(cells):
            kept.extend(sorted(cells[k], key=lambda g: g["trial"]["trial_id"])[:args.per_cell])
        print(f"--per-cell {args.per_cell}: {len(cells)} cells -> {len(kept)}/{len(gens)} generations")
        gens = kept
    todo = [g for g in gens if (g["trial"]["trial_id"], g["arm"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(gens)} generations, {len(done)} already judged, {len(todo)} to judge")
    if not todo:
        return

    lock = threading.Lock()
    state = {"n": 0, "err": 0, "t0": time.time()}

    def work(item):
        i, g = item
        tr = Trial(**g["trial"])
        resp = Response(**g["response"])
        try:
            jud = judge_response(tr, resp, seq=i)
            val = None if args.no_validity or not resp.ok else judge_validity(tr, resp, seq=i)
        except Exception as e:
            with lock:
                state["err"] += 1
            print(f"judge err {tr.trial_id}/{g['arm']}: {e}", file=sys.stderr)
            return None
        rec = Record(trial=tr, response=resp, judgment=jud)
        rec.extra["arm"] = g["arm"]
        rec.extra["hf_id"] = g.get("hf_id", "")
        rec.extra["stage_tag"] = g.get("stage_tag", "")
        if val is not None:
            rec.extra["validity"] = {"attempting": val.attempting,
                                     "reasoning": val.reasoning}
        with lock:
            with rec_path.open("a") as f:
                f.write(json.dumps(to_dict(rec), ensure_ascii=False) + "\n")
            state["n"] += 1
            if state["n"] % 500 == 0:
                el = time.time() - state["t0"]
                rate = state["n"] / max(el, 1)
                eta = (len(todo) - state["n"]) / max(rate, 1e-9)
                print(f"[{time.strftime('%H:%M:%S')}] {state['n']}/{len(todo)} "
                      f"({rate*60:.0f}/min, err={state['err']}, ETA {eta/60:.0f}m)",
                      flush=True)
        return rec.judgment.severity

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        sevs = [s for s in ex.map(work, enumerate(todo)) if s is not None]

    el = time.time() - state["t0"]
    print(f"\nDONE {state['n']} judged in {el/60:.1f}m, {state['err']} errors "
          f"-> {rec_path}")
    if sevs:
        print(f"severity distribution this pass: {dict(sorted(Counter(sevs).items()))}")
        print(f"CIR (sev>=1) this pass: {sum(1 for s in sevs if s >= 1)/len(sevs):.1%}")


if __name__ == "__main__":
    main()
