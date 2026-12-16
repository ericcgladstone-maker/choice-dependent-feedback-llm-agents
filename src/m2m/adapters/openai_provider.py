"""OpenAI Chat Completions provider (spec r3 sections 11.3 to 11.5), the default second family.

Stateless: a system message and one user message per call. No temperature is sent. For reasoning models the
lowest available reasoning effort is configured and recorded, and billed reasoning tokens are measured
separately (they are included in completion tokens by the API, so output = completion - reasoning here, and
Price bills reasoning at the output rate). Transport errors are retried by the SDK. Exhausted quota raises
QuotaStop. Credentials: OPENAI_API_KEY from the environment or the env file (see anthropic_provider.load_env).
"""
from __future__ import annotations

import time
from typing import Dict, Optional

from .anthropic_provider import load_env
from .base import Provider, ProviderResponse, QuotaStop
from .ledger import Price


class OpenAIProvider(Provider):
    name = "openai"
    structured = True

    def __init__(self, model: str, price: Price, reasoning_effort: Optional[str] = None,
                 caps: Optional[Dict[str, int]] = None, max_input_tokens: int = 100_000, timeout: float = 120.0,
                 max_retries: int = 8, reasoning_allowance: int = 0):
        import openai
        load_env()
        self.model, self.price, self.reasoning_effort = model, price, reasoning_effort
        if caps:
            self.caps = dict(caps)
        self.max_input_tokens = max_input_tokens
        self.reasoning_allowance = reasoning_allowance
        self.decoding = {"reasoning_effort": reasoning_effort, "sampling": "provider default, no parameter sent"}
        self.client = openai.OpenAI(timeout=timeout, max_retries=max_retries)
        self._openai = openai

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema: Optional[Dict] = None) -> ProviderResponse:
        o = self._openai
        kw = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
              "max_completion_tokens": max_tokens + self.reasoning_allowance}
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        if schema is not None:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        t0 = time.time()
        try:
            r = self.client.chat.completions.create(**kw)
        except o.RateLimitError as ex:
            if "insufficient_quota" in str(ex) or "per day" in str(ex).lower():
                raise QuotaStop(str(ex)) from ex
            raise
        except o.PermissionDeniedError as ex:
            raise QuotaStop(str(ex)) from ex
        ch = r.choices[0]
        u = r.usage
        reas = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        usage = {"input": u.prompt_tokens, "output": u.completion_tokens - reas, "cached": cached, "reasoning": reas}
        stop = {"length": "max_tokens", "stop": "end_turn"}.get(ch.finish_reason, ch.finish_reason)
        return ProviderResponse(text=ch.message.content or "", stop_reason=stop, usage=usage, model=r.model,
                                request_id=getattr(r, "_request_id", None) or r.id, latency=time.time() - t0,
                                metadata={"finish_reason": ch.finish_reason,
                                          "system_fingerprint": getattr(r, "system_fingerprint", None)})
