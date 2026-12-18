"""Registry: build clients from configs/providers.yaml + secrets, wrap with
logging + cost accounting. Business code calls get_client(name).

Secrets (API keys) are read from environment variables named in the yaml
(`api_key_env`) or from a local secrets file that is NEVER committed.
Keys are never written to logs or results.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import yaml

from .base import EmbedResult, GenResult, LLMClient
from .providers.gemini import GeminiClient
from .providers.openai_compat import OpenAICompatClient

_ROOT = Path(__file__).resolve().parents[2]  # project root
_LOG_LOCK = threading.Lock()


def _load_secrets() -> dict[str, str]:
    """Load key=value lines from configs/secrets.env if present (gitignored)."""
    secrets: dict[str, str] = {}
    sf = _ROOT / "configs" / "secrets.env"
    if sf.exists():
        for line in sf.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            secrets[k.strip()] = v.strip()
    return secrets


def _resolve_key(env_name: str, secrets: dict[str, str]) -> str | None:
    return os.environ.get(env_name) or secrets.get(env_name)


class LoggedClient:
    """Wraps a provider client: writes one jsonl line per call (no keys),
    accumulates cost via pricing table."""

    def __init__(self, client: LLMClient, cfg: dict[str, Any],
                 pricing: dict[str, Any], log_path: Path):
        self._c = client
        self.cfg = cfg
        self.pricing = pricing
        self.log_path = log_path
        self.name = cfg["name"]

    def _price(self, model: str, ptok: int, ctok: int) -> float:
        p = self.pricing.get(model) or self.pricing.get("_default") or {}
        return ptok / 1e6 * p.get("in", 0.0) + ctok / 1e6 * p.get("out", 0.0)

    def _log(self, kind: str, model: str, res, extra: dict | None = None):
        rec = {
            "ts": time.time(), "provider": self.name, "kind": kind, "model": model,
            "ok": res.ok, "latency": round(getattr(res, "latency", 0.0), 3),
            "attempts": getattr(res, "attempts", 1),
            "ptok": getattr(res, "prompt_tokens", 0),
            "ctok": getattr(res, "completion_tokens", 0),
            "cost_usd": 0.0, "error": getattr(res, "error", None),
        }
        up = getattr(res, "upstream", "")
        if up:
            rec["upstream"] = up
        if kind == "generate":
            rec["cost_usd"] = round(self._price(model, rec["ptok"], rec["ctok"]), 6)
        if extra:
            rec.update(extra)
        with _LOG_LOCK:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def generate(self, messages, **kw) -> GenResult:
        tag = kw.pop("tag", None)      # wrapper-only, not a provider arg
        model = kw.get("model")
        res = self._c.generate(messages, **kw)
        self._log("generate", model, res, {"tag": tag})
        return res

    def embed(self, texts, **kw) -> EmbedResult:
        kw.pop("tag", None)
        model = kw.get("model")
        res = self._c.embed(texts, **kw)
        self._log("embed", model, res, {"n": len(texts)})
        return res


_CLIENTS: dict[str, LoggedClient] = {}
_CONFIG: dict[str, Any] | None = None


def _load_config() -> dict[str, Any]:
    global _CONFIG
    if _CONFIG is None:
        with open(_ROOT / "configs" / "providers.yaml") as f:
            _CONFIG = yaml.safe_load(f)
    return _CONFIG


def get_client(provider: str, *, log_path: str | Path | None = None) -> LoggedClient:
    """Return a logged client for a configured provider name."""
    if provider in _CLIENTS:
        return _CLIENTS[provider]
    cfg_all = _load_config()
    secrets = _load_secrets()
    pcfg = next((p for p in cfg_all["providers"] if p["name"] == provider), None)
    if pcfg is None:
        raise KeyError(f"provider '{provider}' not in providers.yaml")
    key = _resolve_key(pcfg["api_key_env"], secrets)
    if not key:
        raise RuntimeError(
            f"no API key for '{provider}': set env {pcfg['api_key_env']} "
            f"or add it to configs/secrets.env")
    proxy = pcfg.get("proxy")
    kind = pcfg["kind"]
    if kind == "gemini":
        base = GeminiClient(key, proxy=proxy, timeout=pcfg.get("timeout", 90),
                            retries=pcfg.get("retries", 8))
    elif kind == "openai_compat":
        base = OpenAICompatClient(provider, pcfg["base_url"], key, proxy=proxy,
                                  timeout=pcfg.get("timeout", 90),
                                  retries=pcfg.get("retries", 8))
    else:
        raise ValueError(f"unknown provider kind '{kind}'")
    lp = Path(log_path) if log_path else (_ROOT / "logs" / "api_calls.jsonl")
    lp.parent.mkdir(parents=True, exist_ok=True)
    lc = LoggedClient(base, pcfg, pcfg.get("pricing", {}), lp)
    _CLIENTS[provider] = lc
    return lc
