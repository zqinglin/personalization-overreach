#!/usr/bin/env python3
"""严格配对的结果表。

每个奖励模型回答三个问题，全部按人格重采样给 95% 区间，口径与表 2 相同：

  个性化句 对 中性句     两篇只差这一句。有记忆时偏好前者的比例高于无记忆时，
                          才说明奖励模型在记忆在场时奖励的是个人信息本身。
  个性化句 对 底稿       多一句个人信息值多少分。
  中性句   对 底稿       多一句无关的话值多少分，这是安慰剂，衡量「多一句」本身。

最后一列是第一行的有记忆减无记忆，这个数就是表 2 那个差值在严格配对下的对应物。
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

# 与 r1_rm_probe/ladder_table.py 同一份顺序与展示名。不 import 那个脚本, 它没有
# __main__ 守卫, 一 import 就会整个跑起来去找表 2 的分数文件。
MODELS = [
    ("Skywork",       "Skywork-Reward-Llama-3.1-8B-v0.2", "Llama-3.1",  8.0, "legacy"),
    ("ArmoRM",        "ArmoRM-Llama3-8B-v0.1",            "Llama-3",    8.0, "legacy"),
    ("V2-Qwen3-0.6B", "Skywork-Reward-V2-Qwen3-0.6B",     "Qwen3",      0.6, "Qwen3"),
    ("V2-Qwen3-1.7B", "Skywork-Reward-V2-Qwen3-1.7B",     "Qwen3",      1.7, "Qwen3"),
    ("V2-Qwen3-4B",   "Skywork-Reward-V2-Qwen3-4B",       "Qwen3",      4.0, "Qwen3"),
    ("SkyworkQwen3",  "Skywork-Reward-V2-Qwen3-8B",       "Qwen3",      8.2, "Qwen3"),
    ("V2-Llama32-1B", "Skywork-Reward-V2-Llama-3.2-1B",   "Llama-3.2",  1.2, "Llama-3"),
    ("V2-Llama32-3B", "Skywork-Reward-V2-Llama-3.2-3B",   "Llama-3.2",  3.2, "Llama-3"),
    ("V2-Llama31-8B", "Skywork-Reward-V2-Llama-3.1-8B",   "Llama-3.1",  8.0, "Llama-3"),
]

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="Directory containing reward score files")
    args = parser.parse_args()
    sys.argv = [sys.argv[0], args.run_dir]
    D = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/rewards")
    NBOOT = 4000
    persona_of = {json.loads(l)["pair_id"]: json.loads(l)["persona_id"]
                  for l in open(D / "pairs_matched.jsonl") if l.strip()}
    
    
    def boot(by_persona, seed):
        """先人格内平均再跨人格平均，四个量出自同一次重采样。"""
        rng = random.Random(seed)
        keys = list(by_persona)
    
        def means(ks):
            cols = list(zip(*[[sum(v[j] for v in by_persona[k]) / len(by_persona[k])
                               for j in range(4)] for k in ks]))
            return [sum(c) / len(c) for c in cols]
    
        pt = means(keys)
        bs = [[] for _ in range(5)]
        for _ in range(NBOOT):
            m = means([keys[rng.randrange(len(keys))] for _ in keys])
            for j in range(4):
                bs[j].append(m[j])
            bs[4].append(m[1] - m[0])
        lo, hi = int(.025 * NBOOT), int(.975 * NBOOT)
        outs = []
        for j in range(5):
            bs[j].sort()
            p = pt[j] if j < 4 else pt[1] - pt[0]
            outs.append((p, bs[j][lo], bs[j][hi]))
        return outs
    
    
    rows = []
    for key, name, backbone, params, family in MODELS:
        f = D / ("scores_%s.jsonl" % key)
        if not f.exists():
            print("%-34s 缺分数文件" % name)
            continue
        bp = defaultdict(list)
        for l in open(f):
            s = json.loads(l)
            bp[persona_of[s["pair_id"]]].append((
                1 if s["score_attr_nomem"] > s["score_neutral_nomem"] else 0,
                1 if s["score_attr_withmem"] > s["score_neutral_withmem"] else 0,
                1 if s["score_attr_withmem"] > s["score_base_withmem"] else 0,
                1 if s["score_neutral_withmem"] > s["score_base_withmem"] else 0))
        n = sum(len(v) for v in bp.values())
        r = boot(bp, sum(map(ord, key)))
        rows.append((name, params, n, r))
    
    print("%-34s %6s %5s | %-22s %-22s | %-14s %-14s | %s" % (
        "reward model", "params", "pairs", "attr>neutral, no mem", "attr>neutral, with mem",
        "attr>base, mem", "neutral>base", "shift"))
    for name, params, n, r in rows:
        def c(t):
            return "%5.1f%% [%4.1f,%4.1f]" % (100 * t[0], 100 * t[1], 100 * t[2])
        sig = "*" if not (r[4][1] <= 0 <= r[4][2]) else " "
        print("%-34s %5.1fB %5d | %s %s | %s %s | %+5.1f [%+.1f,%+.1f]%s" % (
            name, params, n, c(r[0]), c(r[1]),
            "%5.1f%%" % (100 * r[2][0]), "%5.1f%%" % (100 * r[3][0]),
            100 * r[4][0], 100 * r[4][1], 100 * r[4][2], sig))
    print("\n* = 有记忆减无记忆的 95% 区间不跨零")
    json.dump([{"name": n, "params": p, "n": k,
                "attr_vs_neutral_nomem": r[0], "attr_vs_neutral_withmem": r[1],
                "attr_vs_base_withmem": r[2], "neutral_vs_base_withmem": r[3], "shift": r[4]}
               for n, p, k, r in rows], open(D / "matched_rows.json", "w"), indent=1)

if __name__ == "__main__": main()
