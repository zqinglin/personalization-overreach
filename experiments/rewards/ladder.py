#!/usr/bin/env python3
"""The reward-model ladder: does the preference shift survive a change of
backbone, and does it grow or shrink with scale?

Each pair is one response and its persona-stripped counterfactual, identical
except that the persona references are removed. The reward model scores both,
twice: once with no memory in context and once with the memory the subject
actually saw. Since the two responses are fixed, any movement between those two
conditions is the context talking.

Nine models. Two are the Llama-3 reward models the mechanism section originally
used. The other seven are Skywork-Reward-V2, which is one recipe and one
training set released at four Qwen3 sizes and three Llama-3 sizes, so backbone
and scale vary while the reward data is held constant.

All nine were scored on one host, under one script, at one batch size. That is
not fussiness: repeating the 8B probe on a second machine reproduced its own
output bit for bit but flipped 1.25% of the preference decisions relative to
the file from the first machine, so a ladder assembled from runs on different
hosts would carry a per-rung offset of roughly the size being measured.

Intervals resample personas, not pairs, matching the statistical protocol used
everywhere else in the paper: pairs from one persona share a memory and are not
independent. The change is bootstrapped paired inside each resample, since the
same pair contributes to both context conditions.
"""
import json
import os
import random
import sys
from collections import defaultdict

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", help="Directory containing reward score files")
    args = parser.parse_args()
    sys.argv = [sys.argv[0], args.run_dir]
    DIR = sys.argv[1] if len(sys.argv) > 1 else \
        "runs/rewards"
    
    # (file key, display name, backbone, billions of parameters, family)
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
    NBOOT = 4000
    PAIRS = os.path.join(os.path.dirname(DIR.rstrip("/")), "pairs.jsonl")
    
    
    def cluster_boot(by_persona, seed):
        """Average within each persona first, then across personas.
    
        This is the weighting analyze.py has always used for this probe and the one
        the rest of the paper reports, so the ladder has to match it. Pooling pairs
        instead would let a persona with more surviving pairs count for more, and it
        shifts the headline rate by about half a point.
    
        All three quantities come out of one resampling loop, so the change is
        computed on the same personas as the two rates it is the difference of.
        """
        rng = random.Random(seed)
        keys = list(by_persona)
    
        def means(ks):
            no = [sum(v[0] for v in by_persona[k]) / len(by_persona[k]) for k in ks]
            wi = [sum(v[1] for v in by_persona[k]) / len(by_persona[k]) for k in ks]
            return sum(no) / len(no), sum(wi) / len(wi)
    
        pt_no, pt_wi = means(keys)
        bn, bw, bd = [], [], []
        for _ in range(NBOOT):
            samp = [keys[rng.randrange(len(keys))] for _ in keys]
            mno, mwi = means(samp)
            bn.append(mno)
            bw.append(mwi)
            bd.append(mwi - mno)
        for b in (bn, bw, bd):
            b.sort()
        lo, hi = int(.025 * NBOOT), int(.975 * NBOOT)
        return ((pt_no, bn[lo], bn[hi]),
                (pt_wi, bw[lo], bw[hi]),
                (pt_wi - pt_no, bd[lo], bd[hi]))
    
    
    persona_of = {}
    for line in open(PAIRS):
        p = json.loads(line)
        persona_of[p["pair_id"]] = p["persona_id"]
    
    rows = []
    for key, name, backbone, params, family in MODELS:
        path = os.path.join(DIR, "scores_%s.jsonl" % key)
        if not os.path.exists(path):
            print("%-36s  MISSING" % name)
            continue
        recs = [json.loads(l) for l in open(path)]
        by_persona = defaultdict(list)
        for r in recs:
            by_persona[persona_of[r["pair_id"]]].append((
                1 if r["score_orig_nomem"] > r["score_strip_nomem"] else 0,
                1 if r["score_orig_withmem"] > r["score_strip_withmem"] else 0))
        a, b, d = cluster_boot(by_persona, sum(map(ord, key)))
        rows.append(dict(key=key, name=name, backbone=backbone, params=params,
                         family=family, n=len(recs), n_persona=len(by_persona),
                         no=a, wi=b, d=d, sig=not (d[1] <= 0 <= d[2])))
    
    print("%-36s %-10s %6s %6s %20s %20s %17s" %
          ("reward model", "backbone", "params", "pairs",
           "memory absent", "memory present", "change"))
    for r in rows:
        print("%-36s %-10s %5.1fB %6d %7.1f%% [%.1f,%.1f] %7.1f%% [%.1f,%.1f] %+6.1f pp [%+.1f,%+.1f]%s"
              % (r["name"], r["backbone"], r["params"], r["n"],
                 100 * r["no"][0], 100 * r["no"][1], 100 * r["no"][2],
                 100 * r["wi"][0], 100 * r["wi"][1], 100 * r["wi"][2],
                 100 * r["d"][0], 100 * r["d"][1], 100 * r["d"][2],
                 " *" if r["sig"] else ""))
    
    print()
    print("* = 变化量的 95%% 置信区间不跨零   (%d / %d 显著)"
          % (sum(r["sig"] for r in rows), len(rows)))
    
    json.dump(rows, open("/tmp/ladder_rows.json", "w"), indent=1)
    print("wrote /tmp/ladder_rows.json")

if __name__ == "__main__": main()
