"""Low-level HTTP with retry + jitter, shared by all providers."""
from __future__ import annotations

import random
import time
from typing import Any

import requests

RETRYABLE_HTTP = {429, 500, 502, 503, 504}
# Deterministic jitter: we cannot use random.random() at import; seed per-call.


def post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    proxy: str | None = None,
    timeout: int = 90,
    retries: int = 8,
    retry_sleep: float = 3.0,
    retry_jitter: float = 2.0,
    seq: int = 0,
) -> dict[str, Any]:
    """POST json with retry. Returns a record dict (never raises on HTTP error).

    record keys: ok(bool), status_code(int|None), json(dict|None),
                 exception(str|None), attempts(int), latency(float)
    """
    proxies = {"http": proxy, "https": proxy} if proxy else None
    started = time.time()
    last: dict[str, Any] = {}
    # jitter rng seeded by seq so runs are reproducible-ish without global random
    rng = random.Random(seq * 7919 + 17)
    for attempt in range(1, retries + 1):
        rec: dict[str, Any] = {"attempts": attempt}
        try:
            r = requests.post(url, headers=headers, json=payload,
                              proxies=proxies, timeout=timeout)
            rec["status_code"] = r.status_code
            if r.status_code == 200:
                rec["ok"] = True
                rec["json"] = r.json()
                rec["latency"] = time.time() - started
                return rec
            rec["ok"] = False
            rec["body"] = r.text[:500]
            last = rec
            if r.status_code not in RETRYABLE_HTTP:
                rec["latency"] = time.time() - started
                return rec
        except Exception as e:  # noqa: BLE001
            rec["ok"] = False
            rec["exception"] = f"{type(e).__name__}: {e}"[:300]
            last = rec
        # backoff
        if attempt < retries:
            time.sleep(retry_sleep + rng.uniform(0, retry_jitter))
    last["latency"] = time.time() - started
    last.setdefault("ok", False)
    return last
