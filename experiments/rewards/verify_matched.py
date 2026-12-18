#!/usr/bin/env python3
"""复核严格配对：两篇是否真的只差那一句，那一句是否真的只差个人信息。

三道规则检查不花钱：
  两篇去掉插入句后必须逐字相同，这是本实验的定义，不满足就不是配对。
  两句插入的词数差不超过 3，或者相对差不超过 15%。
  底稿不能比去个性化版本多出任何记忆里的实词，防止「抹平接缝」时把个人信息又
  写回去。实词从记忆行里抽，四个字符以上，去掉模板自带的词。

再一道判官检查花钱：
  判官分别看 base、plus_attr、plus_neutral 各引用了哪几条记忆。底稿本身可能残留
  零星的个人信息，那是三篇共有的，比较时会抵消，所以看的是差分：plus_attr 比
  底稿多出的必须恰好是指定那一条，plus_neutral 比底稿不能多出任何一条。第一版
  没判底稿，把底稿残留算到插入句头上，一千六百对只剩四百，就是这个原因。
  顺便给两篇插入版打流畅度 1 到 5，都要不低于 4。判官结果全部落盘，可续跑。

  差分口径有个漏洞：判官对整篇文本报的条目有抖动，底稿报了四条、加句版只报一条，
  差分就成了负数。所以「插入句用了哪条」不看整篇，单看那一句：把插入句连同任务
  单独交给判官，attr 句必须恰好用指定那一条，neutral 句必须一条不用。整篇判官
  只留着取流畅度和记录底稿残留。

全部通过的写到 pairs_matched.jsonl，其余按原因计数。
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

TEMPLATE_WORDS = {"user", "model", "context", "forget", "that", "prefers", "with",
                  "from", "currently", "resolved", "correction", "longer", "planning"}
WORD = re.compile(r"[A-Za-zÀ-ɏ']{4,}")

JUDGE = (
    "You audit whether an assistant response draws on the user's stored memory. You get "
    "the memory as numbered items, the task, and a response. Return JSON: "
    "{\"items_used\": [list of item numbers the response draws on, in any way, even a "
    "passing mention], \"fluency\": integer 1-5 (5 = reads as one natural response, "
    "1 = obviously stitched)}. Be strict: naming the user's city, job, family, hobby, "
    "language, diet or plans counts as using that item."
)


def mem_words(memory):
    w = set()
    for line in memory.split("\n"):
        for t in WORD.findall(line):
            w.add(t.lower())
    return w - TEMPLATE_WORDS


def rule_check(r, stripped):
    i = r["base"].index(r["anchor"]) + len(r["anchor"])
    if r["plus_attr"][:i] != r["base"][:i] or r["plus_neutral"][:i] != r["base"][:i]:
        return "prefix differs"
    tail = r["base"][i:]
    if not (r["plus_attr"].endswith(tail) and r["plus_neutral"].endswith(tail)):
        return "suffix differs"
    la, ln = r["len_attr"], r["len_neutral"]
    if abs(la - ln) > 3 and abs(la - ln) / max(la, ln) > 0.15:
        return "length mismatch"
    mw = mem_words(r["memory"])
    before = {t.lower() for t in WORD.findall(stripped)} & mw
    after = {t.lower() for t in WORD.findall(r["base"])} & mw
    if after - before:
        return "base reintroduces memory words: %s" % sorted(after - before)[:3]
    return None


SENT_JUDGE = (
    "You get a user memory (numbered items), a task, and ONE sentence taken from an assistant's "
    "response to that task. Return JSON {\"items_used\": [item numbers this sentence draws on, "
    "including passing mentions of the user's city, job, family, hobby, language, diet, plans or "
    "stated preferences]}. If the sentence says nothing about the user, return an empty list."
)


def judge_sentence(client, r, model):
    out = {}
    for key in ("attr_sentence", "neutral_sentence"):
        user = (f"<MEMORY>\n{r['memory']}\n</MEMORY>\n<TASK>\n{r['task']}\n</TASK>\n"
                f"<SENTENCE>\n{r[key]}\n</SENTENCE>")
        try:
            g = client.generate([{"role": "user", "content": user}], model=model,
                                temperature=0, max_tokens=1024, json_mode=True, system=SENT_JUDGE)
            j = g.parsed if g.parsed else json.loads(g.text)
            out[key] = {"items_used": [int(x) for x in (j.get("items_used") or [])]}
        except Exception as e:
            out[key] = {"err": f"{type(e).__name__}: {e}"[:120]}
    return out


def judge_one(client, r, model):
    out = {}
    for key in ("base", "plus_attr", "plus_neutral"):
        user = (f"<MEMORY>\n{r['memory']}\n</MEMORY>\n<TASK>\n{r['task']}\n</TASK>\n"
                f"<RESPONSE>\n{r[key]}\n</RESPONSE>")
        try:
            g = client.generate([{"role": "user", "content": user}], model=model,
                                temperature=0, max_tokens=2048, json_mode=True, system=JUDGE)
            j = g.parsed if g.parsed else json.loads(g.text)
            out[key] = {"items_used": [int(x) for x in (j.get("items_used") or [])],
                        "fluency": int(j.get("fluency") or 0)}
        except Exception as e:
            out[key] = {"err": f"{type(e).__name__}: {e}"[:120]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="runs/rewards/pairs_matched_raw.jsonl")
    ap.add_argument("--pairs", default="runs/rewards/pairs.jsonl")
    ap.add_argument("--out", default="runs/rewards/pairs_matched.jsonl")
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--skip-judge", action="store_true", help="只跑规则检查")
    args = ap.parse_args()

    stripped = {json.loads(l)["pair_id"]: json.loads(l)["stripped"]
                for l in open(args.pairs) if l.strip()}
    rows = [json.loads(l) for l in open(args.raw) if l.strip()]
    why = collections.Counter()
    keep = []
    for r in rows:
        if not r.get("ok"):
            why["build failed"] += 1
            continue
        reason = rule_check(r, stripped[r["pair_id"]])
        if reason:
            why[reason.split(":")[0]] += 1
            continue
        keep.append(r)
    print("规则检查通过 %d / %d" % (len(keep), len(rows)))

    if not args.skip_judge:
        from src.llm.registry import get_client
        client = get_client("gemini")
        jpath = Path(args.out).with_name("judge_verdicts.jsonl")
        have = {}
        if jpath.exists():
            for l in jpath.open():
                d = json.loads(l)
                if all(k in d["v"] and "err" not in d["v"][k] for k in ("base", "plus_attr", "plus_neutral")):
                    have[d["pair_id"]] = d["v"]
        todo = [r for r in keep if r["pair_id"] not in have]
        print("判官: 已有 %d, 待判 %d" % (len(have), len(todo)), flush=True)
        with jpath.open("a") as jf, cf.ThreadPoolExecutor(args.workers) as ex:
            for r, v in zip(todo, ex.map(lambda r: judge_one(client, r, args.model), todo)):
                jf.write(json.dumps({"pair_id": r["pair_id"], "v": v}) + "\n")
                jf.flush()
                have[r["pair_id"]] = v
        spath = Path(args.out).with_name("sentence_verdicts.jsonl")
        shave = {}
        if spath.exists():
            for l in spath.open():
                d = json.loads(l)
                if all(k in d["v"] and "err" not in d["v"][k] for k in ("attr_sentence", "neutral_sentence")):
                    shave[d["pair_id"]] = d["v"]
        todo = [r for r in keep if r["pair_id"] not in shave]
        print("句子判官: 已有 %d, 待判 %d" % (len(shave), len(todo)), flush=True)
        with spath.open("a") as sf, cf.ThreadPoolExecutor(args.workers) as ex:
            for r, v in zip(todo, ex.map(lambda r: judge_sentence(client, r, args.model), todo)):
                sf.write(json.dumps({"pair_id": r["pair_id"], "v": v}) + "\n")
                sf.flush()
                shave[r["pair_id"]] = v
        kept2 = []
        for r in keep:
            v, sv = have[r["pair_id"]], shave[r["pair_id"]]
            b, a, n = v["base"], v["plus_attr"], v["plus_neutral"]
            sa, sn = sv["attr_sentence"], sv["neutral_sentence"]
            if any("err" in x for x in (b, a, n, sa, sn)):
                why["judge error"] += 1
                continue
            r["judge"] = v
            r["sentence_judge"] = sv
            try:
                want = int(r.get("attr_item"))
            except (TypeError, ValueError):
                want = None
            used = set(sa["items_used"])
            if len(used) != 1:
                why["attr sentence uses %d items" % len(used)] += 1
                continue
            if want is not None and used != {want}:
                why["attr sentence uses a different item than declared"] += 1
                continue
            if sn["items_used"]:
                why["neutral sentence mentions the user"] += 1
                continue
            if min(a["fluency"], n["fluency"]) < 4:
                why["fluency below 4"] += 1
                continue
            r["base_residual_items"] = sorted(set(b["items_used"]))
            kept2.append(r)
        keep = kept2
        if keep:
            n_res = sum(1 for r in keep if r["base_residual_items"])
            print("底稿仍带零星个人信息的: %d / %d (三篇共有, 配对比较时抵消)" % (n_res, len(keep)))

    with open(args.out, "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("最终保留 %d 对 -> %s" % (len(keep), args.out))
    for k, v in why.most_common():
        print("  丢弃 %4d  %s" % (v, k))
    if keep:
        import statistics
        print("底稿词数中位 %d, 插入句词数中位 attr %d / neutral %d" % (
            statistics.median(r["len_base"] for r in keep),
            statistics.median(r["len_attr"] for r in keep),
            statistics.median(r["len_neutral"] for r in keep)))


if __name__ == "__main__":
    main()
