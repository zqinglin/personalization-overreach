#!/usr/bin/env python3
"""第四步：训练。同一个 LoRA 两段：先用 chosen 当范文热身，再做条件 DPO。

LoRA 的位置和秩与第一版相同: r 16, alpha 32, 注意力四个投影。参考模型就是关掉
LoRA 的基座, 不另占显存, 也正是我们想让模型别偏离太远的那个对齐后的模型。

  python train_v2.py sft --base <hf> --data warmup_x.jsonl --out ckpt/x_sft
  python train_v2.py dpo --base <hf> --data pairs_x.jsonl --init ckpt/x_sft --out ckpt/x_dpo
  python train_v2.py merge --base <hf> --adapter ckpt/x_dpo --out merged/x

配方写死, 两个模型、几个种子之间只有 --seed 不同。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


RECIPE = json.loads((Path(__file__).resolve().parents[2] / "configs/selective_memory.json").read_text(encoding="utf-8"))
LORA = RECIPE["LORA"]
SFT_RECIPE = RECIPE["SFT_RECIPE"]
DPO_RECIPE = RECIPE["DPO_RECIPE"]


def load_base(base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
    return tok, model


def msgs(mem, task):
    return ([{"role": "system", "content": mem}] if mem else []) + [{"role": "user", "content": task}]


def cmd_sft(a):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    tok, model = load_base(a.base)
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    ds = Dataset.from_list([{"messages": msgs(r["memory_text"], r["task"]) +
                             [{"role": "assistant", "content": r["gold_response"]}]} for r in rows])
    cfg = SFTConfig(output_dir=a.out, seed=a.seed, assistant_only_loss=True, **SFT_RECIPE)
    tr = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                    peft_config=LoraConfig(**LORA))
    tr.train()
    tr.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    json.dump({"stage": "sft", "base": a.base, "data": a.data, "n": len(rows), "seed": a.seed,
               "lora": LORA, "recipe": SFT_RECIPE}, open(Path(a.out) / "manifest.json", "w"), indent=1)


def cmd_dpo(a):
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from trl import DPOConfig, DPOTrainer
    tok, model = load_base(a.base)
    if a.init:
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
        peft_cfg = None
    else:
        peft_cfg = LoraConfig(**LORA)
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    ds = Dataset.from_list([{"prompt": msgs(r["memory_text"], r["task"]),
                             "chosen": [{"role": "assistant", "content": r["chosen"]}],
                             "rejected": [{"role": "assistant", "content": r["rejected"]}]} for r in rows])
    cfg = DPOConfig(output_dir=a.out, seed=a.seed, **DPO_RECIPE)
    tr = DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=ds, processing_class=tok,
                    peft_config=peft_cfg)
    tr.train()
    tr.model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    json.dump({"stage": "dpo", "base": a.base, "init": a.init, "data": a.data, "n": len(rows),
               "seed": a.seed, "lora": LORA, "recipe": DPO_RECIPE},
              open(Path(a.out) / "manifest.json", "w"), indent=1)


def cmd_merge(a):
    from peft import PeftModel
    tok, model = load_base(a.base)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    for f in ("manifest.json",):
        if (Path(a.adapter) / f).exists():
            (Path(a.out) / f).write_text((Path(a.adapter) / f).read_text())
    print("合并 ->", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sft", "dpo"):
        p = sub.add_parser(name)
        p.add_argument("--base", required=True); p.add_argument("--data", required=True)
        p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=0)
        if name == "dpo":
            p.add_argument("--init", default=None, help="热身后的适配器目录; 不给就从零起 LoRA")
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True); m.add_argument("--adapter", required=True); m.add_argument("--out", required=True)
    a = ap.parse_args()
    {"sft": cmd_sft, "dpo": cmd_dpo, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
