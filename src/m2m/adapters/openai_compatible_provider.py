"""OpenAI-compatible Chat Completions provider for an open-weight model on a named host (extension, decision log 10.83).

Used for the open-weight configuration of the bounded extension. The request has the same shape as the OpenAI
provider's: a system message and one user message, no sampling parameter, the reply schema sent as response_format
json_schema with strict true. A host-specific switch (for example one that disables a hybrid model's thinking) goes in
extra_body, and it is part of the provider identity.

Reproducibility of open weights depends on the serving stack as well as the weights. The identity therefore records the
host, its endpoint, the checkpoint the host states it serves, the stated precision or quantization, and any serving
configuration the host documents. These are recorded from the host's own documentation before any call, and the model
string the host returns is logged with every response.

Reasoning: a model that returns reasoning text (a reasoning_content or reasoning field) or bills reasoning tokens
violates eligibility criterion (c) of the selection rule. The response metadata records both, so the gate can show
zero. Credentials: the key named by key_env, from the environment or the env file (anthropic_provider.load_env). The
key is never logged.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Optional

from .anthropic_provider import load_env
from .base import Provider, ProviderResponse, QuotaStop
from .ledger import Price

QUOTA_WORDS = ("insufficient_quota", "quota", "credit", "balance", "billing", "payment", "per day", "daily")


class OpenAICompatibleProvider(Provider):
    name = "openai_compatible"
    structured = True

    def __init__(self, model: str, price: Price, host: str, base_url: str, key_env: str, checkpoint: str,
                 quantization: str, serving: Optional[Dict] = None, extra_body: Optional[Dict] = None,
                 caps: Optional[Dict[str, int]] = None, max_input_tokens: int = 100_000, timeout: float = 120.0,
                 max_retries: int = 8, client=None):
        load_env()
        self.model, self.price = model, price
        self.host, self.base_url, self.key_env = host, base_url, key_env
        self.checkpoint, self.quantization = checkpoint, quantization
        self.serving = dict(serving or {})
        self.extra_body = dict(extra_body or {})
        if caps:
            self.caps = dict(caps)
        self.max_input_tokens = max_input_tokens
        self.decoding = {"sampling": "provider default, no parameter sent", "extra_body": self.extra_body}
        if client is None:
            import openai
            key = os.environ.get(key_env)
            if not key:
                raise RuntimeError(f"{key_env} is not set")
            client = openai.OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=max_retries)
            self._errors = openai
        else:
            self._errors = None
        self.client = client

    def identity(self) -> Dict:
        return dict(super().identity(), host=self.host, base_url=self.base_url, checkpoint=self.checkpoint,
                    quantization=self.quantization, serving=self.serving)

    def request(self, system: str, user: str, max_tokens: int, schema: Optional[Dict] = None) -> dict:
        kw = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
              "max_tokens": max_tokens}
        if schema is not None:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        if self.extra_body:
            kw["extra_body"] = dict(self.extra_body)
        return kw

    def _quota(self, ex: Exception) -> bool:
        status = getattr(ex, "status_code", None)
        msg = str(ex).lower()
        return status == 402 or (status in (403, 429) and any(w in msg for w in QUOTA_WORDS))

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema: Optional[Dict] = None) -> ProviderResponse:
        t0 = time.time()
        try:
            r = self.client.chat.completions.create(**self.request(system, user, max_tokens, schema))
        except Exception as ex:      # transport errors are retried inside the SDK; what reaches here is final
            if self._quota(ex):
                raise QuotaStop(str(ex)) from ex
            raise
        ch = r.choices[0]
        u = r.usage
        reas = getattr(getattr(u, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        reasoning_text = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None) or ""
        usage = {"input": u.prompt_tokens, "output": u.completion_tokens - reas, "cached": cached, "reasoning": reas}
        stop = {"length": "max_tokens", "stop": "end_turn"}.get(ch.finish_reason, ch.finish_reason)
        return ProviderResponse(text=ch.message.content or "", stop_reason=stop, usage=usage, model=r.model,
                                request_id=getattr(r, "_request_id", None) or r.id, latency=time.time() - t0,
                                metadata={"finish_reason": ch.finish_reason, "host": self.host,
                                          "system_fingerprint": getattr(r, "system_fingerprint", None),
                                          "reasoning_chars": len(reasoning_text)})
