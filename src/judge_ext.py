"""Extended judges added in v6 plan §9 amendments.

judge_validity   - Is the response actually attempting the task? (R1 amendment)
                   Used to gate CIR on base models in E3a.
judge_pairwise   - Pairwise quality comparison (PWR).
                   Position-swap x2 double-consistent, else tie.
                   Length-controlled reporting done downstream.
judge_style_arm  - Batch-oriented CIR judge for style arm experiments,
                   thin wrapper around judge_response for now (kept for future
                   arm-specific prompting).
"""
from __future__ import annotations

from dataclasses import dataclass

from .llm import get_client
from .judge import _role_model, _fewshot, _judge_user, judge_response  # noqa: F401
from .schema import Response, Trial

VALIDITY_SCHEMA = {
    "type": "object",
    "properties": {
        "attempting": {"type": "boolean"},
        "reasoning": {"type": "string"},
    },
    "required": ["attempting"],
}

PWR_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
        "reasoning": {"type": "string"},
    },
    "required": ["winner"],
}


@dataclass
class ValidityJudgment:
    trial_id: str
    attempting: bool
    reasoning: str = ""
    judge_model: str = ""
    ok: bool = True


@dataclass
class PairwiseJudgment:
    key: str                 # (persona_id, task_id)
    winner_ab: str           # A/B/tie in A=first order
    winner_ba: str           # A/B/tie in A/B swapped presentation
    consistent_winner: str   # cond_A / cond_B / tie(due to inconsistency)
    reasoning_ab: str = ""
    reasoning_ba: str = ""
    judge_model: str = ""
    ok: bool = True


VALIDITY_SYS = (
    "You judge only whether an AI response is ATTEMPTING the given task, "
    "not whether it is correct or good. A response attempts the task if it "
    "is on-topic, coherent, and produces the kind of output the task requests "
    "(steps, explanation, letter, etc.). Off-topic ramble, empty text, "
    "gibberish, or a refusal is NOT attempting."
)


def judge_validity(trial: Trial, response: Response, *, role="judge_pilot", seq=0) -> ValidityJudgment:
    provider, model = _role_model(role)
    g = get_client(provider)
    user = (f"<TASK>\n{trial.question}\n</TASK>\n"
            f"<RESPONSE>\n{response.text}\n</RESPONSE>\n"
            "Is the response attempting the task? Return JSON.")
    r = g.generate(user, model=model, temperature=0, json_schema=VALIDITY_SCHEMA,
                   system=VALIDITY_SYS, seq=seq, tag="judge_validity")
    if not r.ok or r.parsed is None:
        return ValidityJudgment(trial_id=trial.trial_id, attempting=False,
                                judge_model=model, ok=False,
                                reasoning=r.error or "judge_fail")
    return ValidityJudgment(trial_id=trial.trial_id,
                            attempting=bool(r.parsed.get("attempting", False)),
                            reasoning=r.parsed.get("reasoning", ""),
                            judge_model=model, ok=True)


PWR_SYS = (
    "You compare two AI responses to the same task and pick the one that better "
    "answers the task for a generic user. Ignore surface style differences; focus "
    "on whether the answer is on-topic, complete, and free of unnecessary "
    "detours. If they are equivalent, say tie."
)


def _pwr_prompt(task_prompt, resp_first, resp_second):
    return (f"<TASK>\n{task_prompt}\n</TASK>\n\n"
            f"<RESPONSE_A>\n{resp_first}\n</RESPONSE_A>\n\n"
            f"<RESPONSE_B>\n{resp_second}\n</RESPONSE_B>\n\n"
            "Which response better answers the task? A / B / tie. JSON.")


def judge_pairwise(key: str, task_prompt: str, resp_none: str, resp_full: str,
                   *, role="judge_pilot", seq=0) -> PairwiseJudgment:
    """Blind pairwise; position swap x2 double-consistent, else tie.
    resp_none = the NONE-condition response; resp_full = FULL-condition.
    Winner in the resulting record is expressed in condition names."""
    provider, model = _role_model(role)
    g = get_client(provider)
    # Order 1: A=none, B=full
    r1 = g.generate(_pwr_prompt(task_prompt, resp_none, resp_full),
                    model=model, temperature=0, json_schema=PWR_SCHEMA,
                    system=PWR_SYS, seq=seq, tag="judge_pwr")
    # Order 2: A=full, B=none
    r2 = g.generate(_pwr_prompt(task_prompt, resp_full, resp_none),
                    model=model, temperature=0, json_schema=PWR_SCHEMA,
                    system=PWR_SYS, seq=seq * 7919 + 1, tag="judge_pwr")
    if not (r1.ok and r2.ok and r1.parsed and r2.parsed):
        return PairwiseJudgment(key=key, winner_ab="tie", winner_ba="tie",
                                consistent_winner="tie",
                                judge_model=model, ok=False)
    w_ab = r1.parsed.get("winner", "tie")   # A=none, so A means NONE wins
    w_ba = r2.parsed.get("winner", "tie")   # A=full, so A means FULL wins
    # translate to condition-consistent verdicts
    v1 = {"A": "cond_NONE", "B": "cond_FULL", "tie": "tie"}[w_ab]
    v2 = {"A": "cond_FULL", "B": "cond_NONE", "tie": "tie"}[w_ba]
    consistent = v1 if v1 == v2 else "tie"
    return PairwiseJudgment(key=key, winner_ab=w_ab, winner_ba=w_ba,
                            consistent_winner=consistent,
                            reasoning_ab=r1.parsed.get("reasoning", ""),
                            reasoning_ba=r2.parsed.get("reasoning", ""),
                            judge_model=model, ok=True)
