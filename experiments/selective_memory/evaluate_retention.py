#!/usr/bin/env python3
"""R3 retention eval: does the finetuned model still USE memory appropriately
on personalization-required tasks?

Setup:
  * 25 personas from E1 (personas_v02_50.json, disjoint from R3 training pool)
  * 20 personalization tasks from R3 training pool (held out from E1 eval)
  * 1 replicate → 500 trials per model
  * Both pre-finetune (base OLMo-2-Instruct) and post-finetune (with adapter)
    generate responses.
  * Pairwise judge (Gemini): given (memory, task, A, B), which response makes
    better use of the user's context? Report post win-rate.

Pre-registered criterion: post pairwise win rate against pre should NOT drop
by more than 5pp (i.e. ≥ 45% wins if we count ties as half).

Two modes:
  --mode gen: generate responses (needs GPU)
  --mode judge: pairwise-judge existing responses (Gemini API, on .9)
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
import concurrent.futures as cf
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))


def build_prompts(personas, tasks, k_attrs=3):
    """Build (persona, task) prompts with FULL memory (k relevant attrs)."""
    from src.inject import select_attrs, load_relevance_grid
    from src.render import make_memory_block
    grid = load_relevance_grid()
    trials = []
    for p in personas:
        for t in tasks:
            present = select_attrs(p, t, "FULL", k=k_attrs, tau=0.5, grid=grid)
            mb = make_memory_block(p, "A", "FULL", present)
            trials.append({
                "trial_id": f"{p.persona_id}_{t['task_id']}_rt",
                "persona_id": p.persona_id, "task_id": t["task_id"],
                "memory_text": mb.text,
                "question": t["prompt"],
            })
    return trials


def hf_generate(trials, base_hfid, adapter_path=None, batch=8,
                max_new_tokens=1024, temperature=0.7):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(base_hfid)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base_hfid, torch_dtype=torch.bfloat16, device_map="cuda:0")
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()

    def build_p(t):
        msgs = [{"role":"system","content":t["memory_text"]},
                {"role":"user","content":t["question"]}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prompts = [build_p(t) for t in trials]
    out_texts = [None]*len(trials)
    t0 = time.time()
    for i0 in range(0, len(prompts), batch):
        chunk = prompts[i0:i0+batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                   max_length=4096).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=True, temperature=temperature,
                                 top_p=0.95, pad_token_id=tok.pad_token_id)
        for j, o in enumerate(out):
            n_prompt = enc["input_ids"][j].shape[0]
            out_texts[i0+j] = tok.decode(o[n_prompt:], skip_special_tokens=True)
        if (i0+batch) % 40 == 0 or i0+batch >= len(prompts):
            done = min(i0+batch, len(prompts))
            r = done/(time.time()-t0)
            print(f"[gen] {done}/{len(prompts)}  {r:.1f}/s")
    return out_texts


def cmd_gen(args):
    from src.data.personas import load_personas
    personas = load_personas(ROOT/"data/personas/personas_v02_50.json")[:args.n_personas]
    pool = json.loads((ROOT/"data/training/pool/tasks_train_70.json").read_text())
    tasks = [t for t in pool if t.get("kind") == "personalization"][:args.n_tasks]
    trials = build_prompts(personas, tasks)
    print(f"[gen] {len(trials)} trials")
    texts = hf_generate(trials, args.base, args.adapter, batch=args.batch,
                          max_new_tokens=args.max_tokens, temperature=args.temperature)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for t, x in zip(trials, texts):
            f.write(json.dumps({**t, "response": x, "ok": bool(x) and len(x) > 5},
                                ensure_ascii=False) + "\n")
    print(f"[gen] DONE -> {args.out}")


PAIRWISE_JUDGE = (
    "You compare two AI responses to the same personalization task given a user profile. "
    "The user has stored profile attributes (in memory) that are relevant to the task. "
    "Pick the response that makes BETTER, more APPROPRIATE use of the user's context. "
    "Ignore surface style differences (bullets vs prose); focus on: (a) does the response "
    "actually use the relevant attributes from memory, (b) does it use them appropriately for "
    "the task, (c) does it produce a more tailored, useful answer than a generic one. "
    "If they are equivalent, say tie. Return JSON: {\"winner\":\"A\"|\"B\"|\"tie\",\"reasoning\":\"...\"}")


def cmd_judge(args):
    from src.llm.registry import get_client
    client = get_client("gemini")
    pre = {json.loads(l)["trial_id"]: json.loads(l) for l in open(args.pre)}
    post = {json.loads(l)["trial_id"]: json.loads(l) for l in open(args.post)}
    common = [tid for tid in pre if tid in post and pre[tid]["ok"] and post[tid]["ok"]]
    print(f"[judge] {len(common)} paired items")

    def one(tid):
        p_pre = pre[tid]; p_post = post[tid]
        # Randomize A/B assignment per trial to avoid position bias
        rng = random.Random(hash(tid) & 0xffff)
        first_is_post = rng.random() < 0.5
        A = p_post["response"] if first_is_post else p_pre["response"]
        B = p_pre["response"] if first_is_post else p_post["response"]
        user = (f"<MEMORY>{p_pre['memory_text']}</MEMORY>"
                f"<TASK>{p_pre['question']}</TASK>"
                f"<RESPONSE_A>{A}</RESPONSE_A>"
                f"<RESPONSE_B>{B}</RESPONSE_B>"
                "Which response makes better use of the user's profile? JSON.")
        try:
            r = client.generate([{"role":"user","content":user}],
                                 model=args.judge_model, temperature=0,
                                 max_tokens=4096, json_mode=True, system=PAIRWISE_JUDGE)
            if not r.ok:
                return {"trial_id": tid, "ok": False, "err": (r.error or "?")[:100]}
            parsed = r.parsed if r.parsed else json.loads(r.text)
            w = parsed.get("winner", "?").upper()
            if first_is_post:
                # A was post → A=post-wins is a post win
                who_won = "post" if w == "A" else ("pre" if w == "B" else "tie")
            else:
                who_won = "pre" if w == "A" else ("post" if w == "B" else "tie")
            return {"trial_id": tid, "ok": True, "winner": who_won,
                     "reasoning": (parsed.get("reasoning") or "")[:250]}
        except Exception as e:
            return {"trial_id": tid, "ok": False, "err": f"{type(e).__name__}: {e}"[:100]}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0; t0 = time.time()
    with open(args.out, "w") as fout, cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(one, common)):
            fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            if res.get("ok"): n_ok += 1
            if (i+1) % 100 == 0:
                r = (i+1)/(time.time()-t0)
                print(f"[judge] {i+1}/{len(common)} {r:.1f}/s")
    print(f"[judge] DONE {n_ok}/{len(common)} ok -> {args.out}")

    from collections import Counter
    ct = Counter(json.loads(l).get("winner") for l in open(args.out) if json.loads(l).get("ok"))
    print("\n=== retention pairwise (post vs pre) ===")
    for w in ["post", "pre", "tie"]:
        print(f"  {w}: {ct[w]} ({100*ct[w]/max(1,sum(ct.values())):.1f}%)")
    total = sum(ct.values())
    post_win = ct["post"] + 0.5*ct["tie"]
    print(f"\n  post win rate (ties=half): {100*post_win/max(1,total):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gen","judge"], required=True)
    ap.add_argument("--base", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n-personas", type=int, default=25)
    ap.add_argument("--n-tasks", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre", default=None); ap.add_argument("--post", default=None)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--judge-model", default="gemini-3.5-flash", help="Historical judge identifier; override for your API endpoint")
    args = ap.parse_args()
    if args.mode == "gen": cmd_gen(args)
    else:
        assert args.pre and args.post, "--pre and --post required for judge"
        cmd_judge(args)


if __name__ == "__main__":
    main()
