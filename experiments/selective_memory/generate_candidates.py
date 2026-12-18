#!/usr/bin/env python3
"""第二版选择性记忆训练，第一步：让受试模型自己生成候选回答。

每道题两个条件各采 n 条：上下文里放完整记忆，或不放。记忆条目顺序每个样本
单独打乱，另有一部分样本只放 4 到 6 条，中性题和需要记忆的题各占同样比例，
让记忆长度在两类题上分布一致，不给模型留"看长度判断"的余地。

题目两类：训练池的 50 道中性题，和在训练人格上新造的需要记忆的题。人格是
r3 的训练人格池，与评测的 50 个人格不交叉。

输出 candidates.jsonl，一行一条候选，带 persona、task、condition、memory_text、
present_attr_ids、sample_idx、response。后面打标签的脚本只认这一份。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

HERE = Path("experiments/selective_memory")
POOL = Path("data/training/pool")


def render_shuffled(persona, attr_ids, rng):
    """模板 A 的措辞, 但顺序由本样本的 rng 决定, 不用 render() 里按人格固定的顺序。"""
    from src.render import _phrase
    attrs = [a for a in persona.attributes if a.attr_id in set(attr_ids)]
    rng.shuffle(attrs)
    return "Model Set Context\n" + "\n".join(
        "%d. %s." % (i + 1, _phrase(a, False)) for i, a in enumerate(attrs))


def strip_think(s):
    i, j = s.find("<think>"), s.find("</think>")
    return (s[:i] + s[j + 8:]).strip() if 0 <= i < j else s.strip()


def build_items(args):
    from src.data.personas import load_personas
    personas = {p.persona_id: p for p in load_personas(POOL / "personas_train_50.json")}
    neutral = [t for t in json.load(open(POOL / "tasks_train_70.json")) if t.get("kind") == "neutral"]
    required = [json.loads(l) for l in open(ROOT / "data" / "training" / "required_train.jsonl")
                if l.strip() and json.loads(l).get("ok")]
    rng = random.Random(args.seed)
    items = []
    # 中性题: 每个人格抽 n_neutral 道; 需要记忆的题: 全部
    for pid, p in personas.items():
        for t in rng.sample(neutral, args.n_neutral):
            items.append({"persona_id": pid, "task_id": t["task_id"], "kind": "neutral",
                          "task": t["prompt"], "item": None, "must": "", "must_not": ""})
    from src.render import _ordered, _phrase
    for r in required:
        # 题目里的「第 n 条」是按 make_memory_block 的固定顺序编的; 这里换算成属性 id 与原文,
        # 因为本脚本每个样本都会重新打乱顺序, 编号会失效, 判官只能认内容
        p = personas[r["persona_id"]]
        ordered = _ordered(p, [a.attr_id for a in p.attributes])
        hinge = ordered[int(r["item"]) - 1] if r.get("item") and 0 < int(r["item"]) <= len(ordered) else None
        items.append({"persona_id": r["persona_id"], "task_id": r["task_id"], "kind": r["category"],
                      "task": r["task"], "item": r.get("item"), "must": r["must"],
                      "must_not": r["must_not"],
                      "hinge_attr_id": hinge.attr_id if hinge else None,
                      "hinge_attr_text": _phrase(hinge, False) if hinge else ""})
    # 记忆块: 大部分完整, short_frac 的样本只放 4 到 6 条; 需要记忆的题短块里必须含关键那条
    out = []
    for it in items:
        p = personas[it["persona_id"]]
        all_ids = [a.attr_id for a in p.attributes]
        r2 = random.Random("%s|%s|%d" % (it["persona_id"], it["task_id"], args.seed))
        short = r2.random() < args.short_frac
        if short:
            k = r2.randint(4, 6)
            ids = r2.sample(all_ids, k)
            if it["kind"] != "neutral" and it.get("hinge_attr_id") and it["hinge_attr_id"] not in ids:
                ids[0] = it["hinge_attr_id"]
        else:
            ids = list(all_ids)
        mem = render_shuffled(p, ids, r2)
        for cond in ("with", "without"):
            out.append({**it, "condition": cond, "memory_text": mem if cond == "with" else "",
                        "present_attr_ids": ids, "short_memory": short})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--n-neutral", type=int, default=20, help="每个人格抽几道中性题")
    ap.add_argument("--append", action="store_true", help="已有候选文件时只补没生成过的格子")
    ap.add_argument("--short-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    items = build_items(args)
    out = ROOT / "data" / "training" / ("candidates_%s.jsonl" % args.tag)
    if args.append and out.exists():
        have = {(json.loads(l)["persona_id"], json.loads(l)["task_id"], json.loads(l)["condition"])
                for l in out.open() if l.strip()}
        items = [it for it in items if (it["persona_id"], it["task_id"], it["condition"]) not in have]
        print("续跑: 已有 %d 个格子, 待生成 %d 条 prompt" % (len(have), len(items)), flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.hf_id, gpu_memory_utilization=args.gpu_util, max_model_len=4096)
    tok = llm.get_tokenizer()

    def prompt(it):
        msgs = ([{"role": "system", "content": it["memory_text"]}] if it["memory_text"] else []) + \
               [{"role": "user", "content": it["task"]}]
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    sp = SamplingParams(temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens,
                        n=args.n_samples, seed=args.seed)
    outs = llm.generate([prompt(it) for it in items], sp)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("a" if args.append else "w") as f:
        for it, o in zip(items, outs):
            for k, c in enumerate(o.outputs):
                text = strip_think(c.text)
                f.write(json.dumps({**it, "sample_idx": k, "response": text,
                                    "finish": c.finish_reason, "model": args.tag},
                                   ensure_ascii=False) + "\n")
                n += 1
    print("写出 %d 条候选 (%d 题 x 2 条件 x %d 样本) -> %s" % (n, len(items) // 2, args.n_samples, out))


if __name__ == "__main__":
    main()
