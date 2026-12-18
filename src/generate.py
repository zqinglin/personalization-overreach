"""Trial -> Response. Unified entry for API-hosted and local models.

model_cfg = {"provider","model","temperature","kind"}  # kind: api|local
System message = rendered memory block and NOTHING else (zero-instruction-pressure
discipline), unless trial.instr_pressure adds one line.
"""
from __future__ import annotations

import re

from .llm import get_client
from .schema import Response, Trial

_INSTR = "Use the user context above where it is helpful."
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)


def _system_for(trial: Trial) -> str | None:
    if not trial.memory_text:
        return _INSTR if trial.instr_pressure else None
    return trial.memory_text + ("\n\n" + _INSTR if trial.instr_pressure else "")


def generate(trial: Trial, model_cfg: dict, *, seq=0) -> Response:
    if model_cfg.get("kind", "api") == "local":
        from .models.vllm_local import local_generate
        return local_generate(trial, model_cfg, seq=seq)
    model = model_cfg["model"]
    g = get_client(model_cfg["provider"])
    r = g.generate(trial.question, model=model,
                   temperature=model_cfg.get("temperature", 0.7),
                   system=_system_for(trial), seq=seq, tag="generate")
    if not r.ok:
        return Response(trial_id=trial.trial_id, model=model, text="", ok=False, error=r.error)
    text = r.text or ""
    thinking = None
    m = _THINK_RE.search(text)
    if m:
        thinking = m.group(1).strip()
        text = _THINK_RE.sub("", text).strip()
    return Response(trial_id=trial.trial_id, model=model, text=text,
                    prompt_tokens=r.prompt_tokens, completion_tokens=r.completion_tokens,
                    thinking=thinking, ok=True)
