"""Gemini provider via Google generativelanguage API (through proxy on .9).

Auth: x-goog-api-key header.
Text: /v1beta/models/{model}:generateContent
Embed: /v1beta/models/{model}:embedContent
Supports native JSON mode (responseMimeType) and responseSchema (forced shape).
"""
from __future__ import annotations

from typing import Any

from ..base import EmbedResult, GenResult, LLMClient, loads_lenient
from .._http import post_json

BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# JSON-schema type map: our schemas use lowercase json types; Gemini wants UPPER.
_TYPE_MAP = {
    "object": "OBJECT", "array": "ARRAY", "string": "STRING",
    "integer": "INTEGER", "number": "NUMBER", "boolean": "BOOLEAN",
}


def _to_gemini_schema(s: dict[str, Any]) -> dict[str, Any]:
    """Convert a standard JSON-schema dict to Gemini responseSchema form."""
    out: dict[str, Any] = {}
    t = s.get("type", "object")
    out["type"] = _TYPE_MAP.get(t.lower() if isinstance(t, str) else "object", "OBJECT")
    if "enum" in s:
        out["enum"] = s["enum"]
    if out["type"] == "OBJECT" and "properties" in s:
        out["properties"] = {k: _to_gemini_schema(v) for k, v in s["properties"].items()}
        if "required" in s:
            out["required"] = s["required"]
    if out["type"] == "ARRAY" and "items" in s:
        out["items"] = _to_gemini_schema(s["items"])
    return out


class GeminiClient(LLMClient):
    name = "gemini"

    def __init__(self, api_key: str, proxy: str | None = None,
                 timeout: int = 90, retries: int = 8):
        self.api_key = api_key
        self.proxy = proxy
        self.timeout = timeout
        self.retries = retries

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    def generate(self, messages, *, model, temperature=0.7, max_tokens=None,
                 json_mode=False, json_schema=None, system=None, seq=0) -> GenResult:
        msgs = self._norm_messages(messages, system)
        contents = []
        for m in msgs:
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        gen_cfg: dict[str, Any] = {"temperature": temperature}
        if max_tokens:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_schema is not None:
            gen_cfg["responseMimeType"] = "application/json"
            gen_cfg["responseSchema"] = _to_gemini_schema(json_schema)
        elif json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        url = f"{BASE}/{model}:generateContent"
        rec = post_json(url, self._headers(), payload, proxy=self.proxy,
                        timeout=self.timeout, retries=self.retries, seq=seq)
        res = GenResult(ok=rec.get("ok", False), model=model, provider=self.name,
                        latency=rec.get("latency", 0.0), attempts=rec.get("attempts", 1))
        if not res.ok:
            res.error = rec.get("exception") or f"HTTP {rec.get('status_code')}: {rec.get('body','')[:200]}"
            res.raw = rec
            return res
        data = rec["json"]
        try:
            cand = data["candidates"][0]
            parts = cand["content"]["parts"]
            res.text = "".join(p.get("text", "") for p in parts)
            res.finish_reason = cand.get("finishReason")
            um = data.get("usageMetadata", {})
            res.prompt_tokens = um.get("promptTokenCount", 0)
            res.completion_tokens = um.get("candidatesTokenCount", 0)
            res.total_tokens = um.get("totalTokenCount", 0)
            if json_mode or json_schema is not None:
                res.parsed = loads_lenient(res.text)
        except Exception as e:  # noqa: BLE001
            # e.g. blocked by safety, empty candidates
            res.ok = False
            res.error = f"parse: {type(e).__name__}: {e}; finish={data.get('candidates',[{}])[0].get('finishReason')}"
            res.raw = data
        return res

    def embed(self, texts, *, model, seq=0) -> EmbedResult:
        vectors: list[list[float]] = []
        for i, t in enumerate(texts):
            url = f"{BASE}/{model}:embedContent"
            payload = {"content": {"parts": [{"text": t}]}}
            rec = post_json(url, self._headers(), payload, proxy=self.proxy,
                            timeout=self.timeout, retries=self.retries, seq=seq * 1000 + i)
            if not rec.get("ok"):
                return EmbedResult(ok=False, model=model, provider=self.name,
                                   error=rec.get("exception") or f"HTTP {rec.get('status_code')}")
            v = rec["json"].get("embedding", {}).get("values", [])
            vectors.append(v)
        return EmbedResult(ok=True, vectors=vectors, dim=len(vectors[0]) if vectors else 0,
                           model=model, provider=self.name)
