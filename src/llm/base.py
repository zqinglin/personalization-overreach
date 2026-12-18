"""Provider-agnostic LLM client interface + shared result types."""
from __future__ import annotations

import json as _json
from dataclasses import dataclass, field
from typing import Any


def loads_lenient(text: str) -> Any:
    """Parse JSON tolerantly: strip markdown fences, take the first complete
    JSON value, ignore trailing tokens. Raises ValueError if none found."""
    if text is None:
        raise ValueError("empty text")
    s = text.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1] if "```" in s[3:] else s[3:]
        if s.startswith("json"):
            s = s[4:]
        s = s.strip()
    try:
        return _json.loads(s)
    except _json.JSONDecodeError:
        # grab first complete JSON value
        dec = _json.JSONDecoder()
        i = 0
        while i < len(s) and s[i] not in "{[":
            i += 1
        obj, _ = dec.raw_decode(s[i:])
        return obj


@dataclass
class GenResult:
    """Unified generation result across all providers."""
    ok: bool
    text: str | None = None
    parsed: Any = None            # parsed JSON if json/schema mode
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency: float = 0.0
    attempts: int = 1
    model: str = ""
    provider: str = ""
    upstream: str = ""            # which endpoint the aggregator actually used
    error: str | None = None
    finish_reason: str | None = None    # STOP / MAX_TOKENS / etc.
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class EmbedResult:
    ok: bool
    vectors: list[list[float]] = field(default_factory=list)
    dim: int = 0
    latency: float = 0.0
    model: str = ""
    provider: str = ""
    error: str | None = None


class LLMClient:
    """Base class. Providers implement generate() / embed().

    Business code only ever calls client.generate(...) / client.embed(...)
    and reads GenResult / EmbedResult — never touches provider specifics.
    """
    name: str = "base"

    def generate(
        self,
        messages: list[dict[str, str]] | str,
        *,
        model: str,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        json_mode: bool = False,
        json_schema: dict[str, Any] | None = None,
        system: str | None = None,
        seq: int = 0,
    ) -> GenResult:
        raise NotImplementedError

    def embed(self, texts: list[str], *, model: str, seq: int = 0) -> EmbedResult:
        raise NotImplementedError

    @staticmethod
    def _norm_messages(messages, system):
        """Normalize str|list into a list of {role, content} dicts."""
        if isinstance(messages, str):
            msgs = [{"role": "user", "content": messages}]
        else:
            msgs = list(messages)
        return msgs
