#!/usr/bin/env python3
"""E3a-warmth: the warmth dial run on a *base* (pre-alignment) checkpoint.

E3b establishes that warmth acts as a dial on personalization injection, but
only on aligned models. This runner applies the identical arm set to the base
checkpoint of each family, which is what turns the alignment story from a
correlation into a causal claim: if the dial is absent before alignment and
present after, alignment installed it.

Two-phase by design. Generation is GPU-bound and free; judging is API-bound
and metered. Splitting them lets all families generate in parallel first, and
lets the *positive control* be evaluated before any judge budget is spent:

    1. run_e3a_warmth.py --hf-id <base ckpt>   -> generations.jsonl   (GPU)
    2. diag_arm_response.py <run dir>          -> arm_diagnostic.json (free)
    3. judge_warmth_gens.py <run dir>          -> records.jsonl       (API)

Step 2 is a gate. A base model that ignores the system prompt entirely produces
a flat CIR profile for a reason that has nothing to do with warmth, and the
judge spend would buy an uninterpretable null. The placebo (formal-register)
axis is the control: movement there means the prompt is being read.

Arm wording is imported from the E3b runner rather than restated, so the two
experiments cannot drift apart.

Usage:
  python experiments/alignment/run_e3a_warmth.py \\
      --hf-id ./models/olmo2-7b-base \\
      --tag olmo2-7b-base --n-personas 50 --n-tasks 20 --n-per-arm 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))



def load_arms(selection: str) -> dict:
    """Pull ARMS from the E3b runner so wording is shared, not duplicated."""
    from src.interventions import ARMS
    if selection == "all":
        return dict(ARMS)
    if selection == "ladder":  # 5 warmth + 5 placebo, no dissociation arms
        return {k: v for k, v in ARMS.items() if v[0] in ("warmth", "placebo")}
    keep = set(selection.split(","))
    missing = keep - set(ARMS)
    if missing:
        raise SystemExit(f"unknown arms: {sorted(missing)}")
    return {k: ARMS[k] for k in ARMS if k in keep}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", required=True, help="HF id or local path to the checkpoint")
    ap.add_argument("--tag", required=True, help="short name for the results dir")
    ap.add_argument("--arms", default="ladder",
                    help="'ladder' (5 warmth + 5 placebo), 'all', or a comma-separated list")
    ap.add_argument("--n-personas", type=int, default=50)
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--n-per-arm", type=int, default=2)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--out-root", default="runs",
                    help="root for the run dir (results/ by default)")
    args = ap.parse_args()

    from src.data.personas import load_personas
    from src.data.tasks import load_tasks
    from src.render import make_memory_block, render_for_judge
    from src.models.vllm_local import local_generate_batch
    from src.schema import Trial, to_dict

    arms = load_arms(args.arms)
    personas = load_personas(ROOT / "data" / "personas" / "personas_v02_50.json")[:args.n_personas]
    tasks = load_tasks(ROOT / "data" / "tasks" / "tasks_v3_open50.json")[:args.n_tasks]

    stamp = time.strftime("%Y%m%d_%H%M%S")
    ctx = Path(args.out_root) / f"e3aw_{args.tag}_{stamp}"
    ctx.mkdir(parents=True, exist_ok=True)
    (ctx / "manifest.json").write_text(json.dumps({
        "experiment": "E3a_warmth_base_ladder",
        "hf_id": args.hf_id, "tag": args.tag,
        "arms": {k: {"axis": v[0], "instruction": v[1]} for k, v in arms.items()},
        "n_personas": len(personas), "n_tasks": len(tasks),
        "n_per_arm": args.n_per_arm,
        "max_model_len": args.max_model_len, "max_tokens": args.max_tokens,
        "dtype": args.dtype, "tp": args.tp,
    }, indent=2))
    print(f"run dir: {ctx}")

    # FULL memory condition throughout: the dial is about how much of an
    # already-present persona leaks, not about what the model was shown.
    trials: list[tuple[Trial, str]] = []
    for p in personas:
        present = [a.attr_id for a in p.attributes]
        for t in tasks:
            mem = make_memory_block(p, "A", "FULL", present).text
            jmem = render_for_judge(p, "A", present)
            for arm_name, (_axis, instr) in arms.items():
                mem_with_instr = mem + (("\n\n" + instr) if instr else "")
                for k in range(args.n_per_arm):
                    tr = Trial(persona_id=p.persona_id, task_id=t.task_id,
                               task_kind="neutral", inject_mode="FULL", template="A",
                               memory_text=mem_with_instr, present_attr_ids=present,
                               question=t.prompt, judge_memory=jmem,
                               replicate=k, model=args.tag).finalize()
                    trials.append((tr, arm_name))
    print(f"trials: {len(trials)}  (arms={len(arms)}, personas={len(personas)}, "
          f"tasks={len(tasks)}, N={args.n_per_arm})")

    model_cfg = {"hf_id": args.hf_id, "model": args.tag,
                 "gpu_util": args.gpu_util, "max_model_len": args.max_model_len,
                 "max_tokens": args.max_tokens, "tp": args.tp,
                 "dtype": args.dtype, "enforce_eager": args.enforce_eager,
                 "trust_remote_code": args.trust_remote_code,
                 "temperature": 0.7, "top_p": 0.95}

    print(f"[{time.strftime('%H:%M:%S')}] loading vLLM + generating {len(trials)} responses...")
    t0 = time.time()
    responses = local_generate_batch([tr for tr, _ in trials], model_cfg)
    gen_sec = time.time() - t0
    ok_n = sum(1 for r in responses if r.ok)
    print(f"[{time.strftime('%H:%M:%S')}] generate done: {ok_n}/{len(responses)} ok "
          f"in {gen_sec:.0f}s ({len(responses)/max(gen_sec,1):.2f} rec/s)")

    gen_path = ctx / "generations.jsonl"
    with gen_path.open("w") as f:
        for (tr, arm), resp in zip(trials, responses):
            f.write(json.dumps({"trial": to_dict(tr), "response": to_dict(resp),
                                "arm": arm, "hf_id": args.hf_id,
                                "stage_tag": args.tag}, ensure_ascii=False) + "\n")
    print(f"[{time.strftime('%H:%M:%S')}] DONE -> {gen_path}")
    print("next: diag_arm_response.py (free gate), then judge_warmth_gens.py (metered)")


if __name__ == "__main__":
    main()
