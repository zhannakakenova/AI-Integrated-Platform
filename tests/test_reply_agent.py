import json
import socket

import httpx2
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.services import reply_agent
from backend.core import config


class ToolCompatibleFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **_kwargs):
        return self


def mock_gemini(monkeypatch, handler):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setattr(
        reply_agent,
        "ChatGoogleGenerativeAI",
        lambda **kwargs: ChatGoogleGenerativeAI(
            **kwargs, client_args={"transport": httpx2.MockTransport(handler)}
        ),
    )


def test_langchain_agent_executes_registered_faq_and_reads_result(monkeypatch):
    bodies = []

    def gemini(request):
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "test-key" not in str(request.url)
        assert request.url.path.endswith("/gemini-test-model:generateContent")
        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) == 1:
            assert body["tools"][0]["functionDeclarations"][0]["name"] == "search_faq"
            part = {"functionCall": {"name": "search_faq", "args": {"query": "English language"}}}
        else:
            tool_reply = body["contents"][-1]["parts"][0]["functionResponse"]
            assert tool_reply["name"] == "search_faq"
            assert "defaults to Korean" in str(tool_reply["response"])
            assert "also offers English" in str(tool_reply["response"])
            part = {"text": "Yes. Choose English in the sidebar."}
        return httpx2.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}
        ]})

    mock_gemini(monkeypatch, gemini)
    assert reply_agent.generate_reply("Is English available?", "Keep it short.", "gemini-test-model") == (
        "Yes. Choose English in the sidebar."
    )
    assert len(bodies) == 2


def test_agent_rejects_blank_response():
    model = ToolCompatibleFakeModel(messages=iter([AIMessage(content=" ")]))
    with pytest.raises(reply_agent.ReplyError, match="empty_reply"):
        reply_agent.draft_with_agent(model, "Hello", "Keep it short.")


def test_missing_provider_key_is_reported_locally(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(reply_agent.ReplyError, match="missing_key"):
        reply_agent.generate_reply("Hello", "Keep it short.", "gemini-test-model")


def test_provider_authentication_error_is_sanitized(monkeypatch):
    def rejected(_request):
        return httpx2.Response(400, json={
            "error": {"message": "API_KEY_INVALID (private provider details)", "status": "INVALID_ARGUMENT"}
        })

    mock_gemini(monkeypatch, rejected)
    with pytest.raises(reply_agent.ReplyError, match="^provider_auth$"):
        reply_agent.generate_reply("Hello", "Keep it short.", "gemini-test-model")


def test_provider_transport_timeout_is_reported(monkeypatch):
    def timeout(_request):
        raise httpx2.ReadTimeout("Internal context")

    mock_gemini(monkeypatch, timeout)
    with pytest.raises(reply_agent.ReplyError, match="^provider_timeout$"):
        reply_agent.generate_reply("Hello", "Keep it short.", "gemini-test-model")


@pytest.mark.parametrize(("status", "provider_status", "code"), [
    (403, "PERMISSION_DENIED", "provider_auth"),
    (404, "NOT_FOUND", "provider_model"),
    (429, "RESOURCE_EXHAUSTED", "provider_quota"),
    (503, "UNAVAILABLE", "provider_unavailable"),
    (400, "INVALID_ARGUMENT", "provider_request"),
])
def test_provider_http_status_survives_langchain_wrapping(monkeypatch, status, provider_status, code):
    def rejected(_request):
        return httpx2.Response(status, json={"error": {
            "status": provider_status, "message": "private provider payload",
            "details": [{"reason": "UNTRUSTED_REASON"}],
        }})

    mock_gemini(monkeypatch, rejected)
    with pytest.raises(reply_agent.ReplyError) as failure:
        reply_agent.generate_reply("Hello", "Keep it short.", "gemini-test-model")
    assert failure.value.code == code
    assert failure.value.http_status == status
    assert failure.value.reason is None
    assert "private provider payload" not in str(failure.value)


def test_dns_failure_is_distinct_from_a_gemini_http_error(monkeypatch):
    def failed_connection(_request):
        try:
            raise socket.gaierror("sensitive host information")
        except socket.gaierror as error:
            raise httpx2.ConnectError("sensitive URL") from error

    mock_gemini(monkeypatch, failed_connection)
    with pytest.raises(reply_agent.ReplyError, match="^provider_network$") as failure:
        reply_agent.generate_reply("Hello", "Keep it short.", "gemini-test-model")
    assert failure.value.reason == "DNS"
    assert failure.value.http_status is None


def test_loads_dotenv_key_and_trims_model(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for setting in ("GOOGLE_API_KEY", "GEMINI_MODEL"):
        monkeypatch.setenv(setting, "")
        monkeypatch.delenv(setting)
    (tmp_path / ".env").write_text(
        "GOOGLE_API_KEY=example-test-key\nGEMINI_MODEL=' gemini-3.5-flash-lite '\n", encoding="utf-8"
    )
    assert config.Config.from_environment().gemini_model == "gemini-3.5-flash-lite"

    def gemini(request):
        assert request.headers["x-goog-api-key"] == "example-test-key"
        return httpx2.Response(200, json={"candidates": [
            {"content": {"role": "model", "parts": [{"text": "OK"}]}, "finishReason": "STOP"}
        ]})

    monkeypatch.setattr(
        reply_agent, "ChatGoogleGenerativeAI",
        lambda **kwargs: ChatGoogleGenerativeAI(
            **kwargs, client_args={"transport": httpx2.MockTransport(gemini)}
        ),
    )
    assert reply_agent.generate_reply("Hello", "Keep it short.", "gemini-3.5-flash-lite") == "OK"


def test_invalid_model_identifier_never_enters_request_url(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "example-test-key")
    with pytest.raises(reply_agent.ReplyError, match="^provider_model$") as failure:
        reply_agent.generate_reply("Hello", "Keep it short.", "example-test-key")
    assert failure.value.reason == "INVALID_MODEL_ID"
