"""Anthropic Messages API provider (spec r3 sections 11.3 to 11.5).

Stateless: each call sends the rendered system text and one user message. Hidden reasoning is disabled where the
model accepts that, and the setting is part of the provider identity. No sampling parameter is sent, so the
provider's default sampling applies (sending temperature is rejected on current models). Transport errors are
retried by the SDK. A billing or quota failure raises QuotaStop so that the world stops cleanly at a checkpoint.
No parsing happens here: the raw text goes to the schema validator.

Credentials: ANTHROPIC_API_KEY from the environment, or from an env file named by M2M_ENV_FILE (default
~/NonDrive_Scratch/M2M_Network_Platform/.env). The file is read, never written or copied.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Optional

from .base import Provider, ProviderResponse, QuotaStop
from .ledger import Price

DEFAULT_ENV = Path.home() / "NonDrive_Scratch" / "M2M_Network_Platform" / ".env"


def load_env(path: Optional[Path] = None) -> Optional[Path]:
    p = Path(os.environ.get("M2M_ENV_FILE", path or DEFAULT_ENV))
    if not p.exists():
        return None
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return p


class AnthropicProvider(Provider):
    name = "anthropic"
    structured = True

    def __init__(self, model: str, price: Price, thinking: str = "disabled", effort: Optional[str] = None,
                 caps: Optional[Dict[str, int]] = None, max_input_tokens: int = 90_000, timeout: float = 120.0,
                 max_retries: int = 8):
        """price: nominal $/M tokens, verified from provider documentation and recorded in the gate report.
        max_input_tokens: kept below 100K because some models bill longer prompts at a higher rate."""
        import anthropic
        load_env()
        self.model, self.price = model, price
        self.thinking, self.effort = thinking, effort
        if caps:
            self.caps = dict(caps)
        self.max_input_tokens = max_input_tokens
        self.decoding = {"thinking": thinking, "effort": effort, "sampling": "provider default, no parameter sent"}
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)
        self._anthropic = anthropic

    def _kwargs(self, system: str, user: str, max_tokens: int, schema: Optional[Dict] = None) -> dict:
        kw = {"model": self.model, "max_tokens": max_tokens, "system": system,
              "messages": [{"role": "user", "content": user}], "thinking": {"type": self.thinking}}
        oc = {}
        if self.effort:
            oc["effort"] = self.effort
        if schema is not None:
            oc["format"] = {"type": "json_schema", "schema": schema}
        if oc:
            kw["output_config"] = oc
        return kw

    def count_tokens(self, system: str, user: str) -> int:
        kw = self._kwargs(system, user, 1)
        kw.pop("max_tokens")
        return self.client.messages.count_tokens(**kw).input_tokens

    def call(self, system: str, user: str, max_tokens: int, meta: Dict, schema: Optional[Dict] = None) -> ProviderResponse:
        a = self._anthropic
        t0 = time.time()
        try:
            r = self.client.messages.create(**self._kwargs(system, user, max_tokens, schema))
        except a.RateLimitError as ex:
            msg = str(ex).lower()
            if "daily" in msg or "quota" in msg or "credit" in msg or "billing" in msg:
                raise QuotaStop(str(ex)) from ex
            raise
        except a.BadRequestError as ex:
            if "credit balance" in str(ex).lower() or "billing" in str(ex).lower():
                raise QuotaStop(str(ex)) from ex
            raise
        except a.PermissionDeniedError as ex:
            raise QuotaStop(str(ex)) from ex
        text = "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
        u = r.usage
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        usage = {"input": u.input_tokens + cache_read + cache_write, "output": u.output_tokens,
                 "cached": cache_read, "reasoning": 0}
        meta_out = {"content_types": [getattr(b, "type", None) for b in r.content],
                    "stop_details": getattr(getattr(r, "stop_details", None), "category", None)}
        return ProviderResponse(text=text, stop_reason=r.stop_reason, usage=usage, model=r.model,
                                request_id=getattr(r, "_request_id", None) or r.id, latency=time.time() - t0,
                                metadata=meta_out)
