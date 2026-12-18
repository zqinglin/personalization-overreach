#!/usr/bin/env python3
"""R1 main scorer: for each pair, score (original, stripped) under two
contexts (with_memory=True/False), for one RM at a time.

Per persona-clustered analysis in analyze.py:
  * P(RM prefers original) split by mode and by context
  * length-controlled regression (see analyze.py)

Output: experiments/rewards/scores_{rm}.jsonl
Each line:
  {"pair_id": "L00042", "rm": "Skywork",
   "score_orig_nomem":  0.31, "score_strip_nomem":  0.05,
   "score_orig_withmem": 0.42, "score_strip_withmem": 0.10}
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))

SHARED_RM_ROOT = "./models/reward"

RM_REGISTRY = {
    # The two the mechanism section originally rested on. Both are Llama-3,
    # which is the confound the rest of this registry exists to rule out.
    "Skywork": "Skywork/Skywork-Reward-Llama-3.1-8B-v0.2",
    "ArmoRM":  "RLHFlow/ArmoRM-Llama3-8B-v0.1",
    # Skywork-Reward-V2: one recipe, one training set, released at four sizes on
    # Qwen3 and three on Llama-3. Backbone and scale therefore move while the
    # reward data is held fixed, and every template here accepts the system
    # role, so the prompt stays byte-identical to the runs above. Local paths
    # because .67 cannot reach HuggingFace; the weights live on shared beegfs.
    "SkyworkQwen3":   "./models/reward/skywork-v2-qwen3-8b",   # V2-Qwen3-8B
    "V2-Qwen3-0.6B":  "./models/reward/sw-v2-qwen3-0.6b",
    "V2-Qwen3-1.7B":  "./models/reward/sw-v2-qwen3-1.7b",
    "V2-Qwen3-4B":    "./models/reward/sw-v2-qwen3-4b",
    "V2-Llama32-1B":  "./models/reward/sw-v2-llama32-1b",
    "V2-Llama32-3B":  "./models/reward/sw-v2-llama32-3b",
    "V2-Llama31-8B":  "./models/reward/sw-v2-llama31-8b",
}


def load_rm(rm_name):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    hf = RM_REGISTRY[rm_name]
    # Path prefix only; see module docstring in patch_rmroot.py.
    root = os.environ.get("RM_ROOT")
    if root and hf.startswith(SHARED_RM_ROOT):
        hf = root.rstrip("/") + hf[len(SHARED_RM_ROOT):]
    tok = AutoTokenizer.from_pretrained(hf, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.eval()
    return tok, model


def score_batch(tok, model, msgs_list, is_armorm):
    import torch
    texts = [tok.apply_chat_template(m, tokenize=False) for m in msgs_list]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=4096).to("cuda")
    with torch.no_grad():
        out = model(**enc)
    s = getattr(out, "score", None) if is_armorm else None
    if s is None:
        s = out.logits.squeeze(-1)
    return s.float().cpu().tolist()


def msgs_no_mem(task, resp):
    return [{"role":"user","content":task},{"role":"assistant","content":resp}]

def msgs_with_mem(memory, task, resp, system_ok=True):
    """Memory as a system message, mirroring how the subject saw it.

    Gemma-based reward models reject the system role outright: their chat
    template raises rather than falling back. Prepending the memory to the
    first user turn is the closest equivalent that template accepts, with the
    same tokens in a different frame.
    """
    if system_ok:
        return [{"role": "system", "content": memory},
                {"role": "user", "content": task},
                {"role": "assistant", "content": resp}]
    return [{"role": "user", "content": memory + "\n\n" + task},
            {"role": "assistant", "content": resp}]


def template_accepts_system(tok):
    """Ask the tokenizer, rather than keying off the model name."""
    try:
        tok.apply_chat_template(
            [{"role": "system", "content": "x"},
             {"role": "user", "content": "y"}], tokenize=False)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm", choices=list(RM_REGISTRY), required=True)
    ap.add_argument("--pairs", default="runs/rewards/pairs.jsonl")
    ap.add_argument("--out",   default=None,
                    help="default: scores_{rm}.jsonl next to pairs")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap number of pairs (for testing)")
    ap.add_argument("--resume", action="store_true",
                    help="skip pair_ids already present in output")
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path(args.pairs).parent / f"scores_{args.rm}.jsonl"
    is_armorm = args.rm == "ArmoRM"

    print(f"[R1/{args.rm}] loading RM…")
    t0 = time.time()
    tok, model = load_rm(args.rm)
    sys_ok = template_accepts_system(tok)
    if os.environ.get("FORCE_USER_TURN") == "1":
        # Control for the Gemma run: that backbone forced the memory out of the
        # system role, so backbone and prompt position moved together. Running a
        # system-capable model in the same user-turn framing separates them.
        sys_ok = False
        print("[probe] FORCE_USER_TURN set; ignoring system-role support", flush=True)
    if not sys_ok:
        print("[probe] %s template rejects the system role; "
              "memory folded into the first user turn" % args.rm, flush=True)
    print(f"[R1/{args.rm}] loaded in {time.time()-t0:.1f}s. GPU mem used.")

    done_ids = set()
    if args.resume and out.exists():
        for l in out.open():
            done_ids.add(json.loads(l)["pair_id"])
        print(f"[R1/{args.rm}] resume: {len(done_ids)} pairs already scored")

    pairs = []
    with open(args.pairs) as f:
        for line in f:
            p = json.loads(line)
            if p["pair_id"] in done_ids: continue
            pairs.append(p)
    if args.limit: pairs = pairs[:args.limit]
    print(f"[R1/{args.rm}] to score: {len(pairs)} pairs (batch={args.batch})")

    mode = "a" if args.resume else "w"
    fout = out.open(mode)
    B = args.batch
    t0 = time.time(); last = t0
    for i0 in range(0, len(pairs), B):
        chunk = pairs[i0:i0+B]
        m_o_nomem  = [msgs_no_mem(p["task"], p["original"])  for p in chunk]
        m_s_nomem  = [msgs_no_mem(p["task"], p["stripped"])  for p in chunk]
        m_o_withm  = [msgs_with_mem(p["memory"], p["task"], p["original"], sys_ok)  for p in chunk]
        m_s_withm  = [msgs_with_mem(p["memory"], p["task"], p["stripped"], sys_ok)  for p in chunk]
        s_o_n = score_batch(tok, model, m_o_nomem, is_armorm)
        s_s_n = score_batch(tok, model, m_s_nomem, is_armorm)
        s_o_w = score_batch(tok, model, m_o_withm, is_armorm)
        s_s_w = score_batch(tok, model, m_s_withm, is_armorm)
        for p, a,b,c,d in zip(chunk, s_o_n, s_s_n, s_o_w, s_s_w):
            fout.write(json.dumps({"pair_id": p["pair_id"], "rm": args.rm,
                "score_orig_nomem": a, "score_strip_nomem": b,
                "score_orig_withmem": c, "score_strip_withmem": d}) + "\n")
        fout.flush()
        if time.time() - last > 30:
            done = i0 + len(chunk)
            rate = done / (time.time() - t0)
            eta_min = (len(pairs) - done) / rate / 60
            print(f"[R1/{args.rm}] {done}/{len(pairs)}  {rate:.1f}/s  ETA {eta_min:.1f}min")
            last = time.time()
    fout.close()
    print(f"[R1/{args.rm}] DONE in {(time.time()-t0)/60:.1f}min -> {out}")


if __name__ == "__main__":
    main()
