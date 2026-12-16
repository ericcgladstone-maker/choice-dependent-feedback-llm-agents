"""Google Gemini Developer API provider (extension, decision log 10.83), over REST with the standard library.

Stateless: each call sends the rendered system text as systemInstruction and one user turn. No sampling parameter is
sent (no temperature, topP, topK, seed), so the provider's defaults apply, as in the evaluation protocol. The reply
schema is sent as generationConfig.responseJsonSchema with responseMimeType application/json, so the provider enforces
it. The thinking configuration is passed explicitly (for example {"thinkingBudget": 0}) and is part of the provider
identity. Thought tokens, if any, are measured from usageMetadata.thoughtsTokenCount and billed at the output price.
Parts marked as thoughts are never included in the reply text.

No SDK is needed. The transport is injectable, so the adapter is tested without a network. The key is sent in the
x-goog-api-key header, never in the URL, and is never logged. Credentials: GEMINI_API_KEY from the environment or the
env file named by M2M_ENV_FILE (anthropic_provider.load_env).

Errors. 429 and 5xx responses are retried with exponential backoff (honoring a RetryInfo delay when given), up to
max_retries. A per-day quota, a billing failure or a permission failure raises QuotaStop, so that the world stops
cleanly at a checkpoint. Anything else is raised.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, Optional, Tuple

from .anthropic_provider import load_env
from .base import Provider, ProviderResponse, QuotaStop
from .ledger import Price

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
STOP = {"STOP": "end_turn", "MAX_TOKENS": "max_tokens"}
QUOTA_RE = re.compile(r"per[ _-]?day|billing|prepayment|credits? (are )?depleted|spend(ing)? cap", re.I)


class GeminiHTTPError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status, self.body = status, body


def urllib_transport(url: str, headers: Dict[str, str], body: bytes, timeout: float) -> Tuple[int, str]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as ex:
        return ex.code, ex.read().decode("utf-8", "replace")


def _retry_delay(body: str) -> Optional[float]:
    try:
        for d in json.loads(body).get("error", {}).get("details", []):
            if str(d.get("@type", "")).endswith("RetryInfo") and str(d.get("retryDelay", "")).endswith("s"):
                return float(d["retryDelay"][:-1])
    except (ValueError, AttributeError, TypeError):
        return None
    return None


class GeminiProvider(Provider):
    name = "gemini"
    structured = True

    def __init__(self, model: str, price: Price, thinking: Dict, caps: Optional[Dict[str, int]] = None,
                 max_input_tokens: int = 100_000, timeout: float = 120.0, max_retries: int = 8,
                 transport: Optional[Callable] = None, sleep: Callable[[float], None] = time.sleep,
                 api_key: Optional[str] = None, schema_field: str = "responseJsonSchema"):
        """schema_field: "responseJsonSchema" (generationConfig.responseMimeType plus responseJsonSchema) or
        "responseFormat" (generationConfig.responseFormat.text with mimeType APPLICATION_JSON and schema). Google's
        reference documents both. The choice is fixed before any call and is part of the provider identity."""
        if schema_field not in ("responseJsonSchema", "responseFormat"):
            raise ValueError(schema_field)
        self.schema_field = schema_field
        load_env()
        self.model, self.price = model, price
        self.thinking = dict(thinking)
        if caps:
            self.caps = dict(caps)
        self.max_input_tokens = max_input_tokens
        self.timeout, self.max_retries = timeout, max_retries
        self.decoding = {"thinkingConfig": self.thinking, "sampling": "provider default, no parameter sent",
                         "schema_field": schema_field}
        self._transport = transport or urllib_transport
        self._sleep = sleep
        self._key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not self._key:
            raise RuntimeError("GEMINI_API_KEY is not set")

    def identity(self) -> Dict:
        return dict(super().identity(), endpoint=ENDPOINT.format(model=self.model))

    def request(self, system: str, user: str, max_tokens: int, schema: Optional[Dict] = None) -> dict:
        gc = {"maxOutputTokens": max_tokens, "thinkingConfig": dict(self.thinking)}
        if schema is not None and self.schema_field == "responseJsonSchema":
            gc["responseMimeType"] = "application/json"
            gc["responseJsonSchema"] = schema
        elif schema is not None:
            gc["responseFormat"] = {"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gc}

    def _post(self, body: dict) -> dict:
        url = ENDPOINT.format(model=self.model)
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key}
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.max_retries + 1):
            try:
                status, text = self._transport(url, headers, data, self.timeout)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as ex:
                status, text = -1, str(ex)
            if status == 200:
                return json.loads(text)
            if status in (402, 403) or (status in (400, 429) and QUOTA_RE.search(text)):
                raise QuotaStop(f"HTTP {status}: {text[:500]}")
            if status in (-1, 429, 500, 502, 503, 504) and attempt < self.max_retries:
                d = _retry_delay(text) if status == 429 else None
                self._sleep(d if d is not None else min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
                continue
            raise GeminiHTTPError(status, text)
        raise AssertionError("unreachable")

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema: Optional[Dict] = None) -> ProviderResponse:
        t0 = time.time()
        r = self._post(self.request(system, user, max_tokens, schema))
        cands = r.get("candidates") or []
        c = cands[0] if cands else {}
        parts = (c.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = r.get("usageMetadata") or {}
        reas = int(u.get("thoughtsTokenCount", 0) or 0)
        usage = {"input": int(u.get("promptTokenCount", 0) or 0), "output": int(u.get("candidatesTokenCount", 0) or 0),
                 "cached": int(u.get("cachedContentTokenCount", 0) or 0), "reasoning": reas}
        fr = c.get("finishReason") or ("BLOCKED:" + str((r.get("promptFeedback") or {}).get("blockReason")))
        return ProviderResponse(text=text, stop_reason=STOP.get(fr, fr), usage=usage,
                                model=r.get("modelVersion") or self.model, request_id=r.get("responseId") or "",
                                latency=time.time() - t0,
                                metadata={"finish_reason": fr, "thought_parts": sum(1 for p in parts if p.get("thought")),
                                          "n_candidates": len(cands)})
