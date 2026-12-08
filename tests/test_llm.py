"""LLM layer, offline: JSON validation + retry, rate limiter, provider adapters via MockTransport."""

import json

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from app.config import Settings
from app.llm import FakeLLM, GeminiClient, GroqClient, LLMClient, LLMError, LLMOutputError, RateLimiter, get_llm
from app.llm.base import parse_json
from app.llm.http import post_json


class Out(BaseModel):
    answer: int


# --- JSON + retry ---------------------------------------------------------------------


def test_parse_json_accepts_code_fence():
    assert parse_json('```json\n{"answer": 4}\n```', Out) == Out(answer=4)


def test_valid_reply_needs_one_call():
    llm = FakeLLM.scripted([{"answer": 1}])
    assert isinstance(llm, LLMClient)
    assert llm.generate_json("q", Out) == Out(answer=1)
    assert len(llm.prompts) == 1 and len(llm.calls) == 1


@pytest.mark.parametrize("bad", ["not json at all", '{"answer": "seven"}', '{"wrong": 1}', '{"answer": 1'])
def test_invalid_json_is_retried_once(bad):
    llm = FakeLLM.scripted([bad, {"answer": 2}])
    assert llm.generate_json("q", Out) == Out(answer=2)
    assert len(llm.prompts) == 2
    assert "could not be used" in llm.prompts[1] and llm.prompts[1].startswith("q")


def test_second_invalid_reply_raises():
    llm = FakeLLM.scripted(["nope", "still nope"])
    with pytest.raises(LLMOutputError, match="after retry"):
        llm.generate_json("q", Out)
    assert len(llm.prompts) == 2  # exactly one retry


def test_calls_record_tokens_and_latency():
    ticks = iter([0.0, 0.25])
    llm = FakeLLM(script=[{"answer": 1}], clock=lambda: next(ticks))
    llm.generate_json("x" * 400, Out)
    (call,) = llm.calls
    assert call.ok and call.latency_ms == 250
    assert call.prompt_tokens == 100 and call.completion_tokens == len('{"answer": 1}') // 4


# --- rate limiter ------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.now += s


def test_rate_limiter_requests_per_minute():
    clock = Clock()
    lim = RateLimiter(rpm=2, clock=clock, sleep=clock.sleep)
    lim.acquire()
    clock.now = 10
    lim.acquire()
    clock.now = 20
    lim.acquire()  # 3rd within the minute waits until the 1st is 60s old
    assert clock.slept == [40.0]
    assert lim.waited_s == 40.0


def test_rate_limiter_tokens_per_minute():
    clock = Clock()
    lim = RateLimiter(rpm=100, tpm=1000, clock=clock, sleep=clock.sleep)
    lim.acquire(600)
    clock.now = 5
    lim.acquire(300)
    clock.now = 6
    lim.acquire(300)  # 1200 > 1000: wait until the first (600) leaves the window
    assert clock.slept == [54.0]


def test_limiter_is_used_by_generate_json():
    clock = Clock()
    llm = FakeLLM(script=[{"answer": 1}], limiter=RateLimiter(rpm=1, clock=clock, sleep=clock.sleep))
    llm.generate_json("a", Out)
    llm.generate_json("b", Out)
    assert clock.slept == [60.0]


# --- adapters ------------------------------------------------------------------------------


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_gemini_request_and_usage():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": '{"answer": 3}'}]}}],
            "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 4},
        })

    llm = GeminiClient(model="gemini-test", api_key="k-123", http=_client(handler))
    assert llm.generate_json("hello", Out) == Out(answer=3)
    req = seen[0]
    assert str(req.url) == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert req.headers["x-goog-api-key"] == "k-123" and "key=" not in str(req.url)
    body = json.loads(req.content)
    assert body["contents"][0]["parts"][0]["text"] == "hello"
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert (llm.calls[0].prompt_tokens, llm.calls[0].completion_tokens) == (11, 4)


def test_groq_request_and_usage():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={
            "choices": [{"message": {"content": '{"answer": 5}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6},
        })

    llm = GroqClient(model="llama-test", api_key="g-456", http=_client(handler))
    assert llm.generate_json("hi", Out) == Out(answer=5)
    req = seen[0]
    assert str(req.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer g-456"
    body = json.loads(req.content)
    assert body["model"] == "llama-test" and body["response_format"] == {"type": "json_object"}
    assert "reasoning_effort" not in body  # only sent to gpt-oss models
    assert (llm.calls[0].prompt_tokens, llm.calls[0].completion_tokens) == (20, 6)


def test_http_429_retried_once_then_succeeds():
    replies = iter([httpx.Response(429, headers={"Retry-After": "3"}, text="slow down"),
                    httpx.Response(200, json={"ok": True})])
    slept = []
    out = post_json(_client(lambda r: next(replies)), "https://x.test", {}, headers={}, sleep=slept.append)
    assert out == {"ok": True} and slept == [3.0]


def test_timeout_retried_then_gives_up():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    slept = []
    with pytest.raises(LLMError, match="gave up"):
        post_json(_client(handler), "https://x.test", {}, headers={}, sleep=slept.append)
    assert len(slept) == 1


def test_client_error_message_never_contains_key():
    llm = GroqClient(model="m", api_key="secret-key-789",
                     http=_client(lambda r: httpx.Response(401, json={"error": "invalid api key"})))
    with pytest.raises(LLMError) as exc:
        llm.generate_json("x", Out)
    assert "401" in str(exc.value) and "secret-key-789" not in str(exc.value)
    assert "secret-key-789" not in repr(llm)


# --- factory ----------------------------------------------------------------------------------


def _settings(**kw):
    return Settings(database_url="postgresql://x/y", _env_file=None, **kw)


def test_get_llm_by_provider():
    assert isinstance(get_llm(_settings(llm_provider="fake")), FakeLLM)
    g = get_llm(_settings(llm_provider="groq", groq_api_key=SecretStr("k")))
    assert isinstance(g, GroqClient) and g.model_name == "openai/gpt-oss-120b"
    assert g.limiter.rpm == 30
    m = get_llm(_settings(llm_provider="gemini", gemini_api_key=SecretStr("k"), llm_model="gemini-x", llm_rpm=5))
    assert isinstance(m, GeminiClient) and m.model_name == "gemini-x" and m.limiter.rpm == 5


def test_get_llm_without_key_fails_clearly():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        get_llm(_settings(llm_provider="gemini"))


def test_groq_json_validate_failed_goes_through_the_json_retry():
    replies = iter([
        httpx.Response(400, json={"error": {"code": "json_validate_failed", "message": "Failed to generate JSON",
                                            "failed_generation": '{"answer": "seven"'}}),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"answer": 7}'}}], "usage": {}}),
    ])
    llm = GroqClient(model="m", api_key="k", http=_client(lambda r: next(replies)))
    assert llm.generate_json("q", Out) == Out(answer=7)
    assert len(llm.calls) == 2


def test_other_groq_400_is_an_error():
    llm = GroqClient(model="m", api_key="k",
                     http=_client(lambda r: httpx.Response(400, json={"error": {"code": "context_length"}})))
    with pytest.raises(LLMError, match="400"):
        llm.generate_json("q", Out)


def test_rerank_batch_unwraps_lists():
    from app.matching.schemas import RerankBatch
    job = {"job_id": "12", "fit_score": 6, "reasons": [], "concerns": []}
    assert RerankBatch.model_validate([{"results": [job]}]).results[0].job_id == 12
    assert RerankBatch.model_validate([job, {**job, "job_id": 13}]).results[1].job_id == 13
    assert RerankBatch.model_validate({"results": [job]}).results[0].low_confidence is False
    double = RerankBatch.model_validate({"results": [{"results": [job, {**job, "job_id": 14}]}]})
    assert [r.job_id for r in double.results] == [12, 14]
