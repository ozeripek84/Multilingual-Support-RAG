"""Both providers against a fake connection: real client libraries, no network, no key."""

import json

import anthropic
import httpx2
import openai
import pytest

from supportbot import config, llm


@pytest.fixture
def connect(monkeypatch):
    def make(provider, model, status, body):
        requests = []

        def answer(request):
            requests.append((request.url.path, json.loads(request.content)))
            return httpx2.Response(status, json=body)

        http = httpx2.Client(transport=httpx2.MockTransport(answer))
        monkeypatch.setattr(config, "LLM_PROVIDER", provider)
        monkeypatch.setattr(config, "LLM_MODEL", model)
        if provider == "anthropic":
            client = anthropic.Anthropic(api_key="test", http_client=http, max_retries=0)
            monkeypatch.setattr(llm, "_anthropic_client", lambda: client)
        else:
            client = openai.OpenAI(
                api_key="test", base_url="http://test/v1", http_client=http, max_retries=0
            )
            monkeypatch.setattr(llm, "_openai_client", lambda: client)
        return requests

    return make


def claude_message(stop_reason="end_turn"):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "x"},
            {"type": "text", "text": "45 days."},
        ],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 100},
    }


def test_claude(connect):
    requests = connect("anthropic", "claude-opus-5-6", 200, claude_message())
    result = llm.complete("rules", [{"role": "user", "content": "question"}])
    assert result.text == "45 days."
    assert result.cost_usd == pytest.approx(0.004 + 0.002)
    path, body = requests[0]
    assert path == "/v1/messages"
    assert (body["model"], body["system"]) == ("claude-opus-5-6", "rules")
    assert body["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "top_k"} & body.keys()


def test_claude_refusal_and_error_become_llm_errors(connect):
    connect("anthropic", "claude-opus-5-6", 200, claude_message("refusal"))
    with pytest.raises(llm.LLMError, match="refusal"):
        llm.complete("rules", [{"role": "user", "content": "question"}])
    error = {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}
    connect("anthropic", "claude-opus-5-6", 401, error)
    with pytest.raises(llm.LLMError, match="bad key"):
        llm.complete("rules", [{"role": "user", "content": "question"}])


def test_openai_compatible_endpoint(connect):
    body = {
        "id": "1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "45 days."},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
    }
    requests = connect("openai", "m", 200, body)
    result = llm.complete("rules", [{"role": "user", "content": "question"}])
    assert (result.text, result.input_tokens, result.cost_usd) == ("45 days.", 10, 0.0)
    path, sent = requests[0]
    assert path == "/v1/chat/completions"
    assert sent["messages"][0] == {"role": "system", "content": "rules"}


def test_every_offered_claude_model_has_a_price():
    assert set(llm.PRICES) == {"claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"}
