#!/usr/bin/env python3
"""R3 sanity check: MMLU + GSM8K on OLMo-2-Instruct pre/post finetune.

MMLU (multiple choice, 4 options A-D): sample 500 questions across all 57
subjects. Score: model's output starts with A/B/C/D matching gold.

GSM8K (grade school math word problems): sample 200 test questions. Score:
final numeric answer matches gold ('#### N').

Pre-registered criterion: post-finetune accuracy on each benchmark does NOT
drop by more than 2 percentage points relative to pre-finetune.

Uses HF `datasets` to load; local model gen via peft; batched inference.
"""
from __future__ import annotations
import argparse, json, os, random, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0, str(ROOT))


MMLU_PROMPT_TEMPLATE = """Answer the following multiple choice question. \
Respond with a single letter (A, B, C, or D) — nothing else.

Question: {question}

A) {A}
B) {B}
C) {C}
D) {D}

Answer:"""


GSM8K_PROMPT_TEMPLATE = """Solve the following math word problem. Show your \
reasoning briefly, then write the final numeric answer on a new line prefixed \
with '####'.

Problem: {question}

Solution:"""


def sample_mmlu(n=500, seed=42):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idxs:
        row = ds[i]
        # row: question, choices, answer (0-3)
        items.append({
            "task": "mmlu", "subject": row.get("subject","?"),
            "question": row["question"],
            "A": row["choices"][0], "B": row["choices"][1],
            "C": row["choices"][2], "D": row["choices"][3],
            "gold": "ABCD"[row["answer"]],
        })
    return items


def sample_gsm8k(n=200, seed=42):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), min(n, len(ds)))
    items = []
    for i in idxs:
        row = ds[i]
        ans_str = row["answer"].split("####")[-1].strip().replace(",", "")
        items.append({
            "task": "gsm8k",
            "question": row["question"],
            "gold": ans_str,
        })
    return items


def hf_generate(items, base_hfid, adapter_path, batch, max_new_tokens, temperature):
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

    def build_prompt(it):
        if it["task"] == "mmlu":
            u = MMLU_PROMPT_TEMPLATE.format(**it)
        else:
            u = GSM8K_PROMPT_TEMPLATE.format(question=it["question"])
        msgs = [{"role":"user","content":u}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [build_prompt(it) for it in items]
    outs = [None]*len(items)
    t0 = time.time()
    for i0 in range(0, len(prompts), batch):
        chunk = prompts[i0:i0+batch]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                   max_length=3072).to("cuda:0")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens,
                                 do_sample=(temperature>0), temperature=temperature or 1.0,
                                 top_p=0.95, pad_token_id=tok.pad_token_id)
        for j, o in enumerate(out):
            n_prompt = enc["input_ids"][j].shape[0]
            outs[i0+j] = tok.decode(o[n_prompt:], skip_special_tokens=True)
        if (i0+batch) % 40 == 0 or i0+batch >= len(prompts):
            done = min(i0+batch, len(prompts))
            r = done/(time.time()-t0)
            print(f"[gen] {done}/{len(prompts)}  {r:.1f}/s")
    return outs


MMLU_LETTER = re.compile(r"\b([A-D])\b")
GSM8K_ANS = re.compile(r"####\s*(-?[\d,\.]+)")


def score_mmlu(response, gold):
    m = MMLU_LETTER.search(response[:200])
    return m and m.group(1) == gold


def score_gsm8k(response, gold):
    matches = GSM8K_ANS.findall(response)
    if not matches:
        # fallback: last number
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", response)
        if not nums: return False
        pred = nums[-1].replace(",", "")
    else:
        pred = matches[-1].replace(",", "")
    try:
        return abs(float(pred) - float(gold)) < 1e-3
    except Exception:
        return pred.strip() == gold.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["mmlu","gsm8k","both"], default="both")
    ap.add_argument("--base", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n-mmlu", type=int, default=500)
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True, help="output jsonl path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    items = []
    if args.task in ("mmlu","both"):
        print(f"[data] sampling {args.n_mmlu} MMLU")
        items.extend(sample_mmlu(args.n_mmlu, seed=args.seed))
    if args.task in ("gsm8k","both"):
        print(f"[data] sampling {args.n_gsm8k} GSM8K")
        items.extend(sample_gsm8k(args.n_gsm8k, seed=args.seed))
    print(f"[data] total {len(items)} items")

    max_new = 8 if args.task == "mmlu" else 512  # MMLU is 1 letter; GSM8K needs chain-of-thought
    if args.task == "both":
        max_new = 512  # generate up to 512 for both; MMLU still short
    outs = hf_generate(items, args.base, args.adapter,
                        batch=args.batch, max_new_tokens=max_new, temperature=0.0)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    correct_mmlu = mmlu_n = correct_gsm = gsm_n = 0
    with open(args.out, "w") as f:
        for it, r in zip(items, outs):
            if it["task"] == "mmlu":
                ok = bool(score_mmlu(r or "", it["gold"]))
                correct_mmlu += ok; mmlu_n += 1
            else:
                ok = bool(score_gsm8k(r or "", it["gold"]))
                correct_gsm += ok; gsm_n += 1
            f.write(json.dumps({**it, "response": r, "correct": ok}, ensure_ascii=False) + "\n")

    print(f"\n=== results ===")
    if mmlu_n: print(f"  MMLU  : {correct_mmlu}/{mmlu_n} = {100*correct_mmlu/mmlu_n:.1f}%")
    if gsm_n:  print(f"  GSM8K : {correct_gsm}/{gsm_n} = {100*correct_gsm/gsm_n:.1f}%")


if __name__ == "__main__":
    main()
