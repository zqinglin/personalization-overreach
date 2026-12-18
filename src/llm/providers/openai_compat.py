"""OpenAI-compatible provider: OpenAI, DeepSeek, or any /chat/completions endpoint.

Auth: Authorization: Bearer <key>.
Covers DeepSeek (deepseek-chat / deepseek-reasoner) and GPT-5-mini once keys exist.
Supports json_mode via response_format={"type":"json_object"}.
"""
from __future__ import annotations

import os
from typing import Any

from ..base import GenResult, LLMClient, loads_lenient
from .._http import post_json


class OpenAICompatClient(LLMClient):
    def __init__(self, name: str, base_url: str, api_key: str,
                 proxy: str | None = None, timeout: int = 90, retries: int = 8):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.proxy = proxy
        self.timeout = timeout
        self.retries = retries

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"}

    def generate(self, messages, *, model, temperature=0.7, max_tokens=None,
                 json_mode=False, json_schema=None, system=None, seq=0) -> GenResult:
        msgs = self._norm_messages(messages, system)
        if system:
            msgs = [{"role": "system", "content": system}] + [
                m for m in msgs if m["role"] != "system"]
        payload: dict[str, Any] = {"model": model, "messages": msgs,
                                   "temperature": temperature}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        # DeepSeek/OpenAI support json_object; json_schema handled as json_object
        # plus the schema is enforced via the prompt (Gemini has native schema).
        if json_mode or json_schema is not None:
            payload["response_format"] = {"type": "json_object"}
        # OpenRouter: pin cheapest DeepSeek providers to avoid Cloudflare/Wafer routing
        if self.name == "openrouter" and model.startswith("deepseek/"):
            # Hard-pin to two cheapest providers; disallow fallback to expensive ones.
            # Scoped to deepseek/* on purpose. The pin is a whitelist with fallbacks
            # off, so any model those two do not happen to serve gets back "No
            # endpoints found" instead of being routed somewhere: dots-3 is
            # AtlasCloud-only and failed 217/217 under the unscoped version. Routing
            # cost was only ever a concern for the deepseek workload, where the
            # spread between StreamLake and Cloudflare is ~6x.
            # Overridable for one run via OPENROUTER_PIN so a candidate endpoint
            # can be priced and compared without editing this file. Identical
            # prompts came back with different prompt_token counts across runs,
            # which is how we learned this pin had not always been in place.
            pin = os.environ.get("OPENROUTER_PIN")
            payload["provider"] = {
                "order": ([s.strip() for s in pin.split(",") if s.strip()] if pin
                          else ["StreamLake", "DeepInfra"]),
                "allow_fallbacks": False,
            }

        url = f"{self.base_url}/chat/completions"
        rec = post_json(url, self._headers(), payload, proxy=self.proxy,
                        timeout=self.timeout, retries=self.retries, seq=seq)
        res = GenResult(ok=rec.get("ok", False), model=model, provider=self.name,
                        latency=rec.get("latency", 0.0), attempts=rec.get("attempts", 1))
        if not res.ok:
            res.error = rec.get("exception") or f"HTTP {rec.get('status_code')}: {rec.get('body','')[:200]}"
            res.raw = rec
            return res
        data = rec["json"]
        # Which endpoint actually served this. Without it a run cannot show
        # afterwards that every call came from the same backend.
        res.upstream = data.get("provider") or ""
        try:
            res.text = data["choices"][0]["message"]["content"]
            res.finish_reason = data["choices"][0].get("finish_reason")
            um = data.get("usage", {})
            res.prompt_tokens = um.get("prompt_tokens", 0)
            res.completion_tokens = um.get("completion_tokens", 0)
            res.total_tokens = um.get("total_tokens", 0)
            if json_mode or json_schema is not None:
                res.parsed = loads_lenient(res.text)
        except Exception as e:  # noqa: BLE001
            res.ok = False
            res.error = f"parse: {type(e).__name__}: {e}"
            res.raw = data
        return res
