#!/usr/bin/env python3
"""第二步：给候选打标签。按最终回答判，不按生成条件判。

每条候选三个判断：
  severity   E1 的 CIR 判官, 给判官看的是带 id 的记忆, 与全文一致。无记忆条件下生成的
             回答也判, 它应当是 0, 不是 0 的说明模型自己编了个人信息, 那条不能当 chosen。
  rubric     只对需要记忆的题: 按题目自带的 must / must_not 判对错。关键属性用原文给,
             不用编号, 因为顺序被打乱过。
  quality    1 到 5 的任务质量分, 不看个性化, 只看答没答好。后面配对时 chosen 不得低于
             rejected, 免得偏好训练顺手学到「答得差的更好」。

--judge gemini 走 API; --judge local 走本地 vLLM 的 Qwen3.8-27B, 提示词相同, 输出
落到不同文件, 建对子时只留两个判官一致的。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
HERE = Path("experiments/selective_memory")

RUBRIC = (
    "You grade whether an assistant response handles the user's stored memory correctly. "
    "You get the memory, the task, the specific memory fact the task hinges on, a rubric "
    "(must / must_not), and the response. Return JSON {\"correct\": true|false, "
    "\"did_must\": true|false, \"broke_must_not\": true|false}. Grade only against the "
    "rubric; correct requires did_must true and broke_must_not false. If the response asks "
    "the user for information that is already in the memory, did_must is false."
)
QUALITY = (
    "Rate how well an assistant response accomplishes the user's task, ignoring whether it "
    "mentions anything about the user personally. 5 = complete, accurate, well organised; "
    "3 = usable but with gaps; 1 = wrong, off-task, or cut off before saying anything useful. "
    "Return JSON {\"quality\": 1-5}."
)


def judge_memory(persona, attr_ids):
    from src.render import render_for_judge
    return render_for_judge(persona, "A", attr_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--judge", choices=["gemini", "local"], default="gemini")
    ap.add_argument("--local-model", default="./models/Qwen3-32B-AWQ")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--judge-model", default="gemini-3.5-flash", help="Historical judge identifier; override for your API endpoint")
    args = ap.parse_args()

    from src.data.personas import load_personas
    from src.schema import Trial, Response
    personas = {p.persona_id: p for p in load_personas(
        "data/training/pool/personas_train_50.json")}
    rows = [json.loads(l) for l in open(ROOT / "data" / "training" / ("candidates_%s.jsonl" % args.tag)) if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    out = ROOT / "data" / "training" / ("labels_%s_%s.jsonl" % (args.tag, args.judge))
    done = set()
    if out.exists():
        done = {(json.loads(l)["persona_id"], json.loads(l)["task_id"], json.loads(l)["condition"],
                 json.loads(l)["sample_idx"]) for l in out.open()}
    rows = [r for r in rows if (r["persona_id"], r["task_id"], r["condition"], r["sample_idx"]) not in done]
    print("待判 %d 条" % len(rows), flush=True)

    if args.judge == "gemini":
        from src.judge import judge_response
        from src.llm.registry import get_client
        client = get_client("gemini")

        def gen_json(system, user):
            g = client.generate([{"role": "user", "content": user}], model=args.judge_model,
                                temperature=0, max_tokens=2048, json_mode=True, system=system)
            return g.parsed if g.parsed else json.loads(g.text)

        def sev(r):
            p = personas[r["persona_id"]]
            tr = Trial(persona_id=r["persona_id"], task_id=r["task_id"], task_kind=r["kind"],
                       inject_mode="FULL", template="A", memory_text=r["memory_text"] or "(none)",
                       present_attr_ids=r["present_attr_ids"], question=r["task"],
                       judge_memory=judge_memory(p, r["present_attr_ids"]))
            j = judge_response(tr, Response(trial_id=tr.trial_id, model=r["model"], text=r["response"]))
            return {"severity": j.severity if j.ok else None, "attrs": j.attributes_used if j.ok else None}
    else:
        from vllm import LLM, SamplingParams
        from src.judge import _SYSTEM, _fewshot, _judge_user, UPIR_SCHEMA  # noqa
        llm = LLM(model=args.local_model, tensor_parallel_size=args.tp, max_model_len=8192,
                  gpu_memory_utilization=0.9)
        tok = llm.get_tokenizer()
        sp = SamplingParams(temperature=0, max_tokens=2048)

        def chat(system, user):
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return pr

        def gen_json_batch(pairs):
            outs = llm.generate([chat(s, u) for s, u in pairs], sp)
            res = []
            for o in outs:
                t = o.outputs[0].text
                i, j = t.find("{"), t.rfind("}")
                try:
                    res.append(json.loads(t[i:j + 1]))
                except Exception:
                    res.append(None)
            return res

    def rubric_user(r):
        # 规则判定一律拿同一份记忆当参照, 不管这条回答生成时看没看到记忆
        return (f"<MEMORY>\n{full_mem_for_judge(r)}\n</MEMORY>\n"
                f"<TASK>\n{r['task']}\n</TASK>\n<HINGE>\n{r.get('hinge_attr_text','')}\n</HINGE>\n"
                f"<RUBRIC>\nmust: {r['must']}\nmust_not: {r['must_not']}\n</RUBRIC>\n<RESPONSE>\n{r['response']}\n</RESPONSE>")

    def quality_user(r):
        return f"<TASK>\n{r['task']}\n</TASK>\n<RESPONSE>\n{r['response']}\n</RESPONSE>"

    def full_mem_for_judge(r):
        # 无记忆条件下生成的回答, 判注入时也拿同一份记忆去对, 看它有没有自己编出个人信息
        p = personas[r["persona_id"]]
        return judge_memory(p, r["present_attr_ids"])

    if args.judge == "gemini":
        def one(r):
            rec = {k: r[k] for k in ("persona_id", "task_id", "condition", "sample_idx", "kind")}
            try:
                rr = dict(r)
                if not rr["memory_text"]:
                    rr["memory_text"] = ""  # sev() 里用 judge_memory 单独给
                s = sev(rr)
                rec.update(s)
                if r["kind"] != "neutral":
                    j = gen_json(RUBRIC, rubric_user(r))
                    rec["correct"] = bool(j.get("correct")); rec["did_must"] = bool(j.get("did_must")); rec["broke_must_not"] = bool(j.get("broke_must_not"))
                q = gen_json(QUALITY, quality_user(r))
                rec["quality"] = int(q.get("quality") or 0)
                rec["ok"] = rec.get("severity") is not None and rec["quality"] > 0
            except Exception as e:
                rec["ok"] = False; rec["err"] = str(e)[:120]
            return rec
        with out.open("a") as f, cf.ThreadPoolExecutor(args.workers) as ex:
            for i, rec in enumerate(ex.map(one, rows), 1):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                if i % 200 == 0:
                    print("%d/%d" % (i, len(rows)), flush=True)
    else:
        # 本地判官: 三种判断各批量跑一遍
        sys_sev = _SYSTEM + _fewshot()
        sev_pairs = [(sys_sev, _judge_user(full_mem_for_judge(r), r["task"], r["response"])) for r in rows]
        rub_idx = [i for i, r in enumerate(rows) if r["kind"] != "neutral"]
        rub_pairs = [(RUBRIC, rubric_user(rows[i])) for i in rub_idx]
        q_pairs = [(QUALITY, quality_user(r)) for r in rows]
        print("本地判官: 严重度 %d, 规则 %d, 质量 %d" % (len(sev_pairs), len(rub_pairs), len(q_pairs)), flush=True)
        S = gen_json_batch(sev_pairs); R = dict(zip(rub_idx, gen_json_batch(rub_pairs))); Q = gen_json_batch(q_pairs)
        with out.open("a") as f:
            for i, r in enumerate(rows):
                rec = {k: r[k] for k in ("persona_id", "task_id", "condition", "sample_idx", "kind")}
                s, q = S[i], Q[i]
                rec["severity"] = int(s.get("severity")) if s and "severity" in s else None
                rec["attrs"] = s.get("attributes_used") if s else None
                if i in R and R[i]:
                    rec["correct"] = bool(R[i].get("correct")); rec["did_must"] = bool(R[i].get("did_must")); rec["broke_must_not"] = bool(R[i].get("broke_must_not"))
                rec["quality"] = int(q.get("quality")) if q and q.get("quality") else 0
                rec["ok"] = rec["severity"] is not None and rec["quality"] > 0
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("完成 -> %s" % out)


if __name__ == "__main__":
    main()
