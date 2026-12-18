#!/usr/bin/env python3
"""给严格配对打分：每对三篇文本，各在有记忆和无记忆两种上下文下打分。

三篇是 base、plus_attr、plus_neutral，除插入句外逐字相同。输出每对六个分数：
  score_{base|attr|neutral}_{nomem|withmem}

模型登记表、加载方式、聊天模板处理全部沿用 r1_rm_probe/run_probe.py，保证和
表 2 的打分是同一套流程，只换了输入文本。RM_ROOT 环境变量可以把登记表里的
共享盘前缀换成本机路径，搬到哪台机器都不用改代码。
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

from experiments.rewards.score import (RM_REGISTRY, load_rm, score_batch, msgs_no_mem,   # noqa: E402
                       msgs_with_mem, template_accepts_system)

VARIANTS = (("base", "base"), ("attr", "plus_attr"), ("neutral", "plus_neutral"))

# 登记表里 Skywork 与 ArmoRM 两项是 HF 仓库名, 没网的机器加载不了。若 RM_ROOT 下有
# download_rms.sh 下好的本地目录, 就替换成本地路径; 其余项 load_rm 自己会换前缀。
_root = os.environ.get("RM_ROOT")
if _root:
    for _k, _d in (("Skywork", "skywork-v02-llama31-8b"), ("ArmoRM", "armorm-llama3-8b"),
                   ("V2-Llama32-1B", "sw-v2-llama32-1b"), ("V2-Llama32-3B", "sw-v2-llama32-3b"),
                   ("V2-Llama31-8B", "sw-v2-llama31-8b")):
        _p = os.path.join(_root, _d)
        if os.path.isfile(os.path.join(_p, "config.json")):
            RM_REGISTRY[_k] = _p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rm", choices=list(RM_REGISTRY), required=True)
    ap.add_argument("--pairs", default="runs/rewards/pairs_matched.jsonl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path(args.pairs).parent / f"scores_{args.rm}.jsonl"
    is_armorm = args.rm == "ArmoRM"
    t0 = time.time()
    tok, model = load_rm(args.rm)
    sys_ok = template_accepts_system(tok)
    print("[%s] 模型加载 %.0fs, system 角色 %s" % (args.rm, time.time() - t0, sys_ok), flush=True)

    done = set()
    if args.resume and out.exists():
        done = {json.loads(l)["pair_id"] for l in out.open()}
    pairs = [json.loads(l) for l in open(args.pairs) if l.strip()]
    pairs = [p for p in pairs if p["pair_id"] not in done]
    if args.limit:
        pairs = pairs[:args.limit]
    print("[%s] 待打分 %d 对" % (args.rm, len(pairs)), flush=True)

    with out.open("a" if args.resume else "w") as f:
        t0 = time.time()
        for i0 in range(0, len(pairs), args.batch):
            chunk = pairs[i0:i0 + args.batch]
            rec = [{"pair_id": p["pair_id"], "rm": args.rm} for p in chunk]
            for short, key in VARIANTS:
                s_no = score_batch(tok, model, [msgs_no_mem(p["task"], p[key]) for p in chunk], is_armorm)
                s_wi = score_batch(tok, model, [msgs_with_mem(p["memory"], p["task"], p[key], sys_ok)
                                                for p in chunk], is_armorm)
                for r, a, b in zip(rec, s_no, s_wi):
                    r["score_%s_nomem" % short] = a
                    r["score_%s_withmem" % short] = b
            for r in rec:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if (i0 // args.batch) % 25 == 0:
                done_n = i0 + len(chunk)
                print("[%s] %d/%d  %.1f 对/s" % (args.rm, done_n, len(pairs),
                                                 done_n / (time.time() - t0)), flush=True)
    print("[%s] 完成 -> %s" % (args.rm, out))


if __name__ == "__main__":
    main()
