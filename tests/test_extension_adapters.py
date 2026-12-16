"""Extension adapters (decision log 10.83): Gemini REST and OpenAI-compatible hosts. No network, no key.

Each adapter is driven through a fake transport or client. The fakes answer with the mock provider's replies, so a full
world can run through the adapter and be compared with the same world run on the mock provider directly.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from m2m.adapters.base import QuotaStop
from m2m.adapters.gemini_provider import ENDPOINT, GeminiHTTPError, GeminiProvider
from m2m.adapters.ledger import Price, SpendLedger
from m2m.adapters.mock import MockProvider
from m2m.adapters.openai_compatible_provider import OpenAICompatibleProvider
from m2m.config import cell
from m2m.engine import run_world
from m2m.events import read_events
from m2m.schemas import reply_schema
from m2m.verify import verify_world

SAMPLING = ("temperature", "topP", "topK", "top_p", "top_k", "seed", "presencePenalty", "frequencyPenalty",
            "presence_penalty", "frequency_penalty", "candidateCount", "n")
PRICE = Price(0.30, 2.50)


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def _gemini_ok(text, prompt=1200, out=50, thoughts=None, parts_extra=()):
    u = {"promptTokenCount": prompt, "candidatesTokenCount": out, "totalTokenCount": prompt + out}
    if thoughts is not None:
        u["thoughtsTokenCount"] = thoughts
    return 200, json.dumps({"candidates": [{"content": {"role": "model", "parts": list(parts_extra) + [{"text": text}]},
                                            "finishReason": "STOP"}],
                            "usageMetadata": u, "modelVersion": "gemini-test-001", "responseId": "resp-1"})


class FakeTransport:
    def __init__(self, replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, url, headers, body, timeout):
        self.sent.append((url, headers, json.loads(body)))
        return self.replies.pop(0)


def gemini(transport, **kw):
    return GeminiProvider("gemini-test", PRICE, thinking={"thinkingBudget": 0}, transport=transport,
                          sleep=lambda s: None, api_key="test-key-0000", **kw)


# --- Gemini ------------------------------------------------------------------------------------------------------

def test_gemini_request_shape():
    t = FakeTransport([_gemini_ok('{"choices": ["AB"]}')])
    p = gemini(t)
    sch = reply_schema("choice", "assessment")
    p.call("SYSTEM TEXT", "USER TEXT", 333, {"purpose": "choice"}, schema=sch)
    url, headers, body = t.sent[0]
    assert url == ENDPOINT.format(model="gemini-test")
    assert "key=" not in url and "test-key-0000" not in url
    assert headers["x-goog-api-key"] == "test-key-0000"
    assert body["systemInstruction"] == {"parts": [{"text": "SYSTEM TEXT"}]}
    assert body["contents"] == [{"role": "user", "parts": [{"text": "USER TEXT"}]}]
    gc = body["generationConfig"]
    assert gc["maxOutputTokens"] == 333
    assert gc["responseMimeType"] == "application/json" and gc["responseJsonSchema"] == sch
    assert gc["thinkingConfig"] == {"thinkingBudget": 0}
    assert not set(_keys(body)) & set(SAMPLING)
    assert set(body) == {"systemInstruction", "contents", "generationConfig"}


def test_gemini_response_format_variant():
    t = FakeTransport([_gemini_ok("{}")])
    p = GeminiProvider("gemini-test", PRICE, thinking={"thinkingBudget": 0}, transport=t, sleep=lambda s: None,
                       api_key="k", schema_field="responseFormat")
    sch = reply_schema("choice", "assessment")
    p.call("S", "U", 10, {}, schema=sch)
    gc = t.sent[0][2]["generationConfig"]
    assert gc["responseFormat"] == {"text": {"mimeType": "APPLICATION_JSON", "schema": sch}}
    assert "responseJsonSchema" not in gc and "responseMimeType" not in gc
    assert p.identity() != gemini(FakeTransport([])).identity()
    with pytest.raises(ValueError):
        GeminiProvider("g", PRICE, thinking={}, transport=t, api_key="k", schema_field="responseSchema")


def test_gemini_response_parsing_excludes_thoughts_and_measures_them():
    t = FakeTransport([_gemini_ok('{"x": 1}', prompt=1000, out=40, thoughts=7,
                                  parts_extra=[{"text": "hidden reasoning", "thought": True}])])
    r = gemini(t).call("s", "u", 100, {"purpose": "choice"})
    assert r.text == '{"x": 1}'
    assert r.usage == {"input": 1000, "output": 40, "cached": 0, "reasoning": 7}
    assert r.metadata["thought_parts"] == 1
    assert r.stop_reason == "end_turn" and r.model == "gemini-test-001" and r.request_id == "resp-1"
    assert PRICE.cost(r.usage) == pytest.approx((1000 * 0.30 + 47 * 2.50) / 1e6)


def test_gemini_max_tokens_and_blocked():
    body = {"candidates": [{"content": {"parts": [{"text": '{"a'}]}, "finishReason": "MAX_TOKENS"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 9}}
    r = gemini(FakeTransport([(200, json.dumps(body))])).call("s", "u", 9, {})
    assert r.stop_reason == "max_tokens" and r.usage["reasoning"] == 0
    blocked = {"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {"promptTokenCount": 5}}
    r = gemini(FakeTransport([(200, json.dumps(blocked))])).call("s", "u", 9, {})
    assert r.text == "" and r.stop_reason == "BLOCKED:SAFETY"


def test_gemini_retries_rate_limit_then_succeeds():
    rl = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "rate limit",
                               "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"}]}})
    slept = []
    t = FakeTransport([(429, rl), (503, "unavailable"), _gemini_ok("{}")])
    p = GeminiProvider("g", PRICE, thinking={"thinkingBudget": 0}, transport=t, sleep=slept.append, api_key="k")
    p.call("s", "u", 10, {})
    assert len(t.sent) == 3 and slept[0] == 3.0


@pytest.mark.parametrize("status,body", [
    (429, json.dumps({"error": {"code": 429, "message": "Quota exceeded for metric generate_requests_per_day"}})),
    (429, json.dumps({"error": {"code": 429, "message": "Your prepayment credits are depleted"}})),
    (403, json.dumps({"error": {"code": 403, "status": "PERMISSION_DENIED"}})),
    (400, json.dumps({"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "billing not enabled"}})),
])
def test_gemini_quota_stops(status, body):
    with pytest.raises(QuotaStop):
        gemini(FakeTransport([(status, body)])).call("s", "u", 10, {})


def test_gemini_other_errors_raise_after_retries():
    with pytest.raises(GeminiHTTPError):
        gemini(FakeTransport([(400, '{"error": {"code": 400, "message": "bad schema"}}')])).call("s", "u", 10, {})
    t = FakeTransport([(503, "x")] * 3)
    with pytest.raises(GeminiHTTPError):
        GeminiProvider("g", PRICE, thinking={"thinkingBudget": 0}, transport=t, sleep=lambda s: None, api_key="k",
                       max_retries=2).call("s", "u", 10, {})
    assert len(t.sent) == 3


def test_gemini_identity_separates_configurations():
    a = gemini(FakeTransport([])).identity()
    b = GeminiProvider("gemini-test", PRICE, thinking={"thinkingBudget": 512}, transport=FakeTransport([]),
                       api_key="k").identity()
    c = GeminiProvider("gemini-other", PRICE, thinking={"thinkingBudget": 0}, transport=FakeTransport([]),
                       api_key="k").identity()
    assert a != b and a != c and a["provider"] == "gemini" and a["structured"]
    assert "test-key-0000" not in json.dumps(a)


def test_gemini_requires_key(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("M2M_ENV_FILE", str(tmp_path / "absent.env"))
    with pytest.raises(RuntimeError):
        GeminiProvider("g", PRICE, thinking={"thinkingBudget": 0}, transport=FakeTransport([]))


# --- OpenAI-compatible host --------------------------------------------------------------------------------------

class FakeCompletions:
    def __init__(self, answer, reasoning_content=None, reasoning_tokens=None, error=None):
        self.answer, self.rc, self.rt, self.error, self.sent = answer, reasoning_content, reasoning_tokens, error, []

    def create(self, **kw):
        self.sent.append(kw)
        if self.error is not None:
            raise self.error
        sys_, user = kw["messages"][0]["content"], kw["messages"][1]["content"]
        text, out = self.answer(sys_, user, kw)
        msg = SimpleNamespace(content=text, reasoning_content=self.rc)
        details = SimpleNamespace(reasoning_tokens=self.rt) if self.rt is not None else None
        u = SimpleNamespace(prompt_tokens=(len(sys_) + len(user)) // 4, completion_tokens=out + (self.rt or 0),
                            completion_tokens_details=details, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=u,
                               model=kw["model"], id="cmpl-1", system_fingerprint=None)


def compat(fake, **kw):
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return OpenAICompatibleProvider("org/model-x", Price(0.20, 0.60), host="host-x", base_url="https://host.invalid/v1",
                                    key_env="HOST_X_KEY", checkpoint="org/model-x@rev123", quantization="FP8",
                                    serving={"engine": "documented-by-host"}, client=client, **kw)


def test_compat_request_shape_and_identity():
    fake = FakeCompletions(lambda s, u, kw: ('{"choices": []}', 5))
    p = compat(fake, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    sch = reply_schema("judgment", "assessment")
    r = p.call("S", "U", 77, {"purpose": "judgment"}, schema=sch)
    kw = fake.sent[0]
    assert kw["messages"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert kw["max_tokens"] == 77
    assert kw["response_format"] == {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": sch}}
    assert kw["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert not set(_keys({k: v for k, v in kw.items() if k != "response_format"})) & set(SAMPLING)
    ident = p.identity()
    for k in ("host", "base_url", "checkpoint", "quantization", "serving"):
        assert k in ident
    assert ident["decoding"]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert r.metadata["reasoning_chars"] == 0 and r.usage["reasoning"] == 0
    assert compat(FakeCompletions(lambda s, u, kw: ("{}", 1)), extra_body={}).identity() != ident


def test_compat_measures_reasoning():
    fake = FakeCompletions(lambda s, u, kw: ("{}", 10), reasoning_content="thinking...", reasoning_tokens=12)
    r = compat(fake).call("S", "U", 50, {})
    assert r.metadata["reasoning_chars"] == len("thinking...")
    assert r.usage == {"input": 0, "output": 10, "cached": 0, "reasoning": 12}


@pytest.mark.parametrize("status,msg,quota", [(402, "payment required", True), (429, "insufficient credit balance", True),
                                              (429, "rate limited, slow down", False), (500, "server", False)])
def test_compat_quota_mapping(status, msg, quota):
    err = RuntimeError(msg)
    err.status_code = status
    p = compat(FakeCompletions(None, error=err))
    with pytest.raises(QuotaStop if quota else RuntimeError) as ei:
        p.call("S", "U", 5, {})
    assert (ei.type is QuotaStop) == quota


# --- full worlds through each adapter ----------------------------------------------------------------------------

class MockBehindGemini:
    """Transport that answers as the mock provider would, in the Gemini response format."""

    def __init__(self, seed):
        self.mock = MockProvider(seed=seed)

    def __call__(self, url, headers, body, timeout):
        b = json.loads(body)
        system = b["systemInstruction"]["parts"][0]["text"]
        user = b["contents"][0]["parts"][0]["text"]
        r = self.mock.call(system, user, b["generationConfig"]["maxOutputTokens"], _CURRENT["meta"])
        return _gemini_ok(r.text, prompt=r.usage["input"], out=r.usage["output"], thoughts=0)


_CURRENT = {}


class MetaCapture(GeminiProvider):
    def call(self, system, user, max_tokens, meta, schema=None):
        _CURRENT["meta"] = meta
        return super().call(system, user, max_tokens, meta, schema)


def _choices(w):
    return [(e["episode_id"], e["payload"]["chooser"], tuple(e["payload"]["selected"]))
            for e in read_events(Path(w) / "events.jsonl") if e["type"] == "choice"]


def test_world_through_gemini_adapter_matches_mock_and_verifies(tmp_path):
    p = MetaCapture("gemini-test", PRICE, thinking={"thinkingBudget": 0}, transport=MockBehindGemini(seed=5),
                    sleep=lambda s: None, api_key="k")
    led = SpendLedger(tmp_path / "ledger.jsonl", ceiling=5.0)
    w = run_world(cell("W4"), 7, tmp_path / "g", agent="llm", provider=p, ledger=led)
    assert verify_world(w) == []
    ref = run_world(cell("W4"), 7, tmp_path / "m", agent="llm", provider=MockProvider(seed=5))
    assert _choices(w) == _choices(ref)
    calls = [json.loads(x) for x in (Path(w) / "calls.jsonl").read_text().splitlines() if x.strip()]
    assert calls and all(c["usage"]["reasoning"] == 0 for c in calls)
    assert led.committed > 0
    man = next(read_events(Path(w) / "events.jsonl"))["payload"]
    assert man["provider_identity"]["decoding"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_world_through_compat_adapter_matches_mock_and_verifies(tmp_path):
    mock = MockProvider(seed=6)

    class Answer:
        def __call__(self, s, u, kw):
            r = mock.call(s, u, kw["max_tokens"], _CURRENT["meta"])
            return r.text, r.usage["output"]

    fake = FakeCompletions(Answer())

    class Capture(OpenAICompatibleProvider):
        def call(self, system, user, max_tokens, meta, schema=None):
            _CURRENT["meta"] = meta
            return super().call(system, user, max_tokens, meta, schema)

    p = Capture("org/model-x", Price(0.2, 0.6), host="host-x", base_url="https://host.invalid/v1", key_env="K",
                checkpoint="org/model-x@rev", quantization="BF16", client=SimpleNamespace(chat=SimpleNamespace(completions=fake)))
    w = run_world(cell("W4"), 8, tmp_path / "c", agent="llm", provider=p)
    assert verify_world(w) == []
    ref = run_world(cell("W4"), 8, tmp_path / "m", agent="llm", provider=MockProvider(seed=6))
    assert _choices(w) == _choices(ref)
    assert all("temperature" not in kw for kw in fake.sent)
    assert all(kw.get("response_format", {}).get("type") == "json_schema" for kw in fake.sent)
