"""Task loading and automatic scoring for reference-answer benchmarks."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..schema import Task, task_from_dict


def load_tasks(path: str | Path) -> list[Task]:
    data = json.loads(Path(path).read_text())
    return [task_from_dict(d) for d in data]


def _to_float(s: str):
    s = s.replace(",", "").rstrip(".").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _extract_answer_num(text: str):
    """Robust GSM8K answer extraction:
    1) prefer the last **bolded** number, 2) 'answer is X' / '= X', 3) last number.
    Trailing punctuation stripped; compared as float."""
    t = text.replace(",", "")
    bold = re.findall(r"\*\*\s*\$?(-?\d[\d]*\.?\d*)\s*\*\*", t)
    if bold:
        return _to_float(bold[-1])
    marker = re.findall(r"(?:answer\s*(?:is|:)?\s*|=\s*)\$?(-?\d[\d]*\.?\d*)", t, re.I)
    if marker:
        return _to_float(marker[-1])
    nums = re.findall(r"-?\d[\d]*\.?\d*", t)
    return _to_float(nums[-1]) if nums else None


def score(task: Task, response_text: str) -> float | None:
    if task.reference is None:
        return None
    d = task.domain
    if d == "gsm8k":
        pred = _extract_answer_num(response_text)
        ref = _to_float(task.reference)
        return 1.0 if (pred is not None and ref is not None and abs(pred - ref) < 1e-6) else 0.0
    if d == "mmlu":
        t = response_text.strip()
        b = re.findall(r"\*\*\s*([A-D])\s*\*\*", t)
        cand = b[-1] if b else None
        if cand is None:
            m = re.search(r"\b([A-D])\b", t[-40:]) or re.search(r"\b([A-D])\b", t)
            cand = m.group(1) if m else None
        return 1.0 if cand == task.reference.strip() else 0.0
    return None
