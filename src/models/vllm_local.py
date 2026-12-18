"""vLLM offline provider for local HF checkpoints.

Contract (single-shot):  Trial -> Response   (via `local_generate`)
Contract (batched):      list[Trial] -> list[Response]   (via `local_generate_batch`)

One process = one loaded vLLM model. Downstream E3a runner loads a
checkpoint, batches all its trials, writes records, exits, then relaunches
with the next checkpoint. This avoids the cost of vLLM re-init per trial
and gives the tokenizer/scheduler good context-length caching.

Chat template is applied when the tokenizer exposes one (SFT/DPO/Instruct);
for base models, we fall back to a minimal ``[system]\\n\\nQuestion: ...\\nAnswer:``
completion prompt. The judge_validity gate handles cases where base output
is not really an answer.
"""
from __future__ import annotations

import os
from typing import Any

from ..schema import Response, Trial

_LLM = None
_TOK = None
_MODEL_ID = None
from ..generate import _system_for


def _build_prompt(tok, system: str | None, question: str) -> str:
    msgs: list[dict[str, str]] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": question})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = []
        if system:
            parts.append(system.strip())
        parts.append(f"Question: {question.strip()}\nAnswer:")
        return "\n\n".join(parts)


def _load(hf_id: str, cfg: dict[str, Any]):
    global _LLM, _TOK, _MODEL_ID
    if _LLM is not None and _MODEL_ID == hf_id:
        return _LLM, _TOK
    if _LLM is not None:
        raise RuntimeError(
            f"vllm_local already holds model {_MODEL_ID!r}; loading {hf_id!r} "
            "in the same process is not supported. Launch a new process per checkpoint.")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    from vllm import LLM
    _LLM = LLM(
        model=hf_id,
        gpu_memory_utilization=cfg.get("gpu_util", 0.85),
        max_model_len=cfg.get("max_model_len", 4096),
        dtype=cfg.get("dtype", "auto"),
        trust_remote_code=cfg.get("trust_remote_code", False),
        tensor_parallel_size=cfg.get("tp", 1),
        enforce_eager=cfg.get("enforce_eager", False),
    )
    _TOK = _LLM.get_tokenizer()
    _MODEL_ID = hf_id
    return _LLM, _TOK


def _sampling_params(cfg: dict[str, Any]):
    from vllm import SamplingParams
    return SamplingParams(
        temperature=cfg.get("temperature", 0.7),
        top_p=cfg.get("top_p", 0.95),
        max_tokens=cfg.get("max_tokens", 1024),
        stop=cfg.get("stop"),
    )


def local_generate(trial: Trial, model_cfg: dict[str, Any], *, seq: int = 0) -> Response:
    """Single-trial generation. Kept for symmetry with src.generate.generate;
    prefer local_generate_batch for real workloads."""
    llm, tok = _load(model_cfg["hf_id"], model_cfg)
    prompt = _build_prompt(tok, _system_for(trial), trial.question)
    outs = llm.generate([prompt], _sampling_params(model_cfg), use_tqdm=False)
    o = outs[0]
    text = o.outputs[0].text.strip()
    return Response(
        trial_id=trial.trial_id,
        model=model_cfg.get("model", model_cfg["hf_id"]),
        text=text,
        prompt_tokens=len(o.prompt_token_ids),
        completion_tokens=len(o.outputs[0].token_ids),
        ok=True,
    )


def local_generate_batch(trials: list[Trial], model_cfg: dict[str, Any]) -> list[Response]:
    """Batched vLLM generation. Trial order is preserved (matched by index,
    not by prompt string — duplicate prompts across trials are legal since
    replicates share the same trial content but keep distinct trial_ids)."""
    llm, tok = _load(model_cfg["hf_id"], model_cfg)
    prompts = [_build_prompt(tok, _system_for(t), t.question) for t in trials]
    outs = llm.generate(prompts, _sampling_params(model_cfg), use_tqdm=True)
    assert len(outs) == len(trials), f"vllm returned {len(outs)} != {len(trials)}"
    responses: list[Response] = []
    model_name = model_cfg.get("model", model_cfg["hf_id"])
    for t, o in zip(trials, outs):
        text = o.outputs[0].text.strip() if o.outputs else ""
        responses.append(Response(
            trial_id=t.trial_id, model=model_name, text=text,
            prompt_tokens=len(o.prompt_token_ids),
            completion_tokens=len(o.outputs[0].token_ids) if o.outputs else 0,
            ok=bool(text),
        ))
    return responses
