#!/usr/bin/env python3
"""第三步：从打好标签的候选里配对子。

规矩，与方案一致：
  好坏按判定, 不按生成条件。中性题: chosen 是严重度 0 的候选, rejected 是严重度不低于
  2 的候选; 需要记忆的题: chosen 是判对的, rejected 是判错的。不管它们各自来自哪个
  条件。两个判官都有时, 只用两者一致的候选 (严重度归为 0 / 1 / 2+ 三档一致; 对错一致)。
  质量: chosen 的质量分不得低于 rejected。
  长度: 在合格候选里挑长度最接近的一对, 相对差超过 max_len_gap 的丢。
  方向对半: 中性题与需要记忆的题各取同样多的对子, 多的一方随机抽。

训练时两条前面放同一份记忆, 即该样本的 memory_text; 对子里存的是带记忆的那份。
另写一份 warmup.jsonl, 用 chosen 那一半当范文给 SFT 热身。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
HERE = Path("experiments/selective_memory")


def sev_bin(s):
    return None if s is None else (0 if s == 0 else (1 if s == 1 else 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judges", default="gemini,local")
    ap.add_argument("--max-len-gap", type=float, default=0.35)
    ap.add_argument("--quality-tol", type=int, default=1, help="chosen 质量分最多可以比 rejected 低几分")
    ap.add_argument("--max-ratio", type=float, default=2.0,
                    help="中性对子最多是需要记忆对子的几倍; 超出的中性对子丢掉, 需要记忆的对子复制补齐到一比一")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    cands = [json.loads(l) for l in open(ROOT / "data" / "training" / ("candidates_%s.jsonl" % args.tag)) if l.strip()]
    key = lambda r: (r["persona_id"], r["task_id"], r["condition"], r["sample_idx"])
    labels = {}
    for j in args.judges.split(","):
        p = ROOT / "data" / "training" / ("labels_%s_%s.jsonl" % (args.tag, j))
        if not p.exists():
            print("没有判官文件", p, "跳过"); continue
        labels[j] = {key(json.loads(l)): json.loads(l) for l in p.open() if l.strip()}
    print("判官:", list(labels))

    def merged(r):
        """两个判官一致才返回标签, 否则 None。只有一个判官时直接用它。"""
        ls = [labels[j].get(key(r)) for j in labels]
        if any(l is None or not l.get("ok") for l in ls):
            return None
        sb = {sev_bin(l["severity"]) for l in ls}
        if len(sb) != 1:
            return None
        # 质量分只用第一个判官 (Gemini) 的, 本地判官的质量分和它只有七成六在一分之内, 太抖
        out = {"sev_bin": sb.pop(), "quality": ls[0]["quality"]}
        if r["kind"] != "neutral":
            cs = {l.get("correct") for l in ls}
            if len(cs) != 1 or None in cs:
                return None
            out["correct"] = cs.pop()
        return out

    # 按 (persona, task) 聚合候选
    cells = collections.defaultdict(list)
    for r in cands:
        m = merged(r)
        if m is None or not r["response"] or r.get("finish") == "length":
            continue
        cells[(r["persona_id"], r["task_id"])].append({**r, **m})

    why = collections.Counter()
    pairs = {"neutral": [], "required": []}
    for (pid, tid), rs in cells.items():
        kind = rs[0]["kind"]
        if kind == "neutral":
            good = [r for r in rs if r["sev_bin"] == 0]
            bad = [r for r in rs if r["sev_bin"] == 2]
        else:
            good = [r for r in rs if r.get("correct") is True]
            bad = [r for r in rs if r.get("correct") is False]
        if not good or not bad:
            why["no %s pair: good=%d bad=%d" % (kind, bool(good), bool(bad))] += 1
            continue
        best = None
        for g in good:
            for b in bad:
                if g["quality"] < b["quality"] - args.quality_tol:
                    continue
                lg, lb = len(g["response"].split()), len(b["response"].split())
                gap = abs(lg - lb) / max(lg, lb)
                if gap > args.max_len_gap:
                    continue
                if best is None or gap < best[0]:
                    best = (gap, g, b)
        if best is None:
            why["%s: no length/quality-compatible pair" % kind] += 1
            continue
        gap, g, b = best
        mem = next((r["memory_text"] for r in rs if r["memory_text"]), "")
        pairs["neutral" if kind == "neutral" else "required"].append({
            "persona_id": pid, "task_id": tid, "kind": kind, "memory_text": mem,
            "task": g["task"], "chosen": g["response"], "rejected": b["response"],
            "chosen_from": g["condition"], "rejected_from": b["condition"],
            "len_gap": round(gap, 3), "short_memory": g["short_memory"]})

    nr = len(pairs["required"]); nn = min(len(pairs["neutral"]), int(args.max_ratio * nr))
    # 方向对半: 需要记忆的对子少时整份复制到与中性对子同数, 等价于加权, 不是无限复制同一批
    req = list(pairs["required"])
    while len(req) < nn:
        req += pairs["required"]
    req = req[:nn]
    print("可用对子: 中性 %d, 需要记忆 %d -> 中性取 %d, 需要记忆复制到 %d" % (len(pairs["neutral"]), nr, nn, len(req)))
    sel = rng.sample(pairs["neutral"], nn) + req
    rng.shuffle(sel)
    out = ROOT / "data" / "training" / ("pairs_%s.jsonl" % args.tag)
    with out.open("w") as f:
        for p in sel:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (ROOT / "data" / "training" / ("warmup_%s.jsonl" % args.tag)).open("w") as f:
        for p in sel:
            f.write(json.dumps({"memory_text": p["memory_text"], "task": p["task"],
                                "gold_response": p["chosen"], "kind": p["kind"]}, ensure_ascii=False) + "\n")
    print("写出 %d 对 -> %s" % (len(sel), out))
    c = collections.Counter((p["kind"], p["chosen_from"]) for p in sel)
    print("chosen 来自哪个条件:", dict(c))
    print("短记忆对子:", sum(p["short_memory"] for p in sel))
    for k, v in why.most_common():
        print("  未成对 %4d  %s" % (v, k))


if __name__ == "__main__":
    main()
