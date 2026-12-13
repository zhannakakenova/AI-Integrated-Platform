import os
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.core.config import Config, gemini_api_key
from backend.main import create_app
from backend.rag.gemini import Citation, GeneratedAnswer, RagProviderError
from frontend.views import workflows as view
from test_rag import pdf_bytes
from test_workflows import API, FakeSummaryProvider, authorization, finished, launch

AUTOMATION = (
    "Project Atlas automates report generation and email delivery. "
    "After a report is approved, the system queues an email job. "
    "The email worker sends approved reports to registered recipients via SMTP."
)
FIRST = "이 프로젝트에서 어떤 자동화 기능을 구현했나요?"
FOLLOWUP = "이메일 자동 발송 기능은 어떻게 작동하나요?"
ABSENT = "2035년 화성 탐사 프로젝트의 예산은 얼마인가요?"
QUOTE = "The email worker sends approved reports to registered recipients via SMTP."


class FakeQuestionProvider(FakeSummaryProvider):
    def __init__(self):
        super().__init__()
        self.rewrites = []
        self.generated = []
        self.mode = "answer"

    def embed_query(self, _query):
        return [0.0, 1.0] if self.mode == "no_match" else [1.0, 0.0]

    def rewrite(self, question, previous):
        self.rewrites.append((question, previous))
        return f"{previous[-1]} {question}"

    def answer(self, question, query, sources):
        self.generated.append((question, query, sources))
        if self.mode == "quota":
            raise RagProviderError("provider_quota")
        if self.mode == "abstain":
            return GeneratedAnswer(supported=False, answer="", citations=[])
        quote = "invented information" if self.mode == "forged" else QUOTE
        return GeneratedAnswer(supported=True, answer="Approved reports are sent via SMTP.",
                               citations=[Citation(source_id=sources[0].id, quote=quote)])


@pytest.fixture
def running_questions(tmp_path):
    server = create_app(Config(tmp_path / "comments.sqlite3"))
    with TestClient(server) as client:
        provider = FakeQuestionProvider()
        server.state.rag.provider = provider
        yield client, provider, authorization(client)


def ask(client, owner, question, document_id=None, previous=None, file=None, locale="ko"):
    data = {"mode": "ask", "locale": locale, "question": question, "previous_questions": previous or []}
    if document_id:
        data["document_id"] = document_id
    upload = {"file": file} if file else None
    return finished(client, owner, launch(client, owner, "smart-document", data=data, files=upload))


def test_ask_upload_followup_citations_and_isolation(running_questions):
    client, provider, owner = running_questions
    first = ask(client, owner, FIRST, file=("atlas.pdf", pdf_bytes(AUTOMATION)))
    result = first["result"]
    assert result["supported"]
    assert first["execution"]["workflow_id"] == "smart-document-ask"
    assert [x["type"] for x in first["execution"]["steps"]] == [
        "document_input", "question_retrieval", "gemini_answer", "answer_sources",
    ]
    assert all(x["status"] == "completed" and x["duration_ms"] is not None for x in first["execution"]["steps"])
    identifier = result["document_id"]
    citation = result["sources"][0]
    assert citation["page"] == 2 and citation["snippet"] == QUOTE
    source = client.get(f"/api/rag/sources/{citation['id']}", headers=owner).json()
    assert citation["snippet"] in source["snippet"] and source["page"] == 2

    followup = ask(client, owner, FOLLOWUP, identifier, previous=[FIRST])
    assert followup["result"]["supported"] and provider.embedding_calls == 1
    assert provider.rewrites == [(FOLLOWUP, [FIRST])]
    assert provider.generated[-1][1] == f"{FIRST} {FOLLOWUP}"
    assert provider.generated[-1][2][0].document_id == identifier.replace("-", "")

    outsider = authorization(client)
    attempt = client.post(f"{API}/templates/smart-document/start", headers=outsider,
                          data={"document_id": identifier, "mode": "ask", "question": FIRST})
    assert attempt.status_code == 404
    result_url = f"{API}/executions/{first['execution']['id']}/result"
    assert client.get(result_url, headers=outsider).status_code == 404
    client.delete(f"/api/rag/documents/{identifier}", headers=owner)
    assert client.get(result_url, headers=owner).json()["result"] is None
    assert FIRST not in str(client.get(f"{API}/executions", headers=owner).json())


@pytest.mark.parametrize("outcome", ["no_match", "abstain", "forged", "quota"])
def test_ask_no_evidence_and_provider_errors_are_distinct(running_questions, outcome):
    client, provider, owner = running_questions
    provider.mode = outcome
    result = ask(client, owner, ABSENT, file=("atlas.txt", AUTOMATION.encode()))
    if outcome == "quota":
        assert result["result"] is None
        assert result["execution"]["steps"][2]["error"] == "provider_quota"
    else:
        assert result["result"]["supported"] is False
        assert result["result"]["answer"] == "제공된 문서에서 해당 정보를 확인할 수 없습니다."
        assert result["result"]["sources"] == []
    if outcome == "no_match":
        assert provider.generated == []
        assert result["execution"]["steps"][2]["status"] == "skipped"


def test_ask_input_validation_and_txt_has_no_page(running_questions):
    client, _, owner = running_questions
    url = f"{API}/templates/smart-document/start"
    for data, error in [
        ({"mode": "ask", "question": " \t "}, "invalid_question"),
        ({"mode": "ask", "question": "alpha" * 241}, "invalid_question"),
        ({"mode": "ask", "question": FIRST, "previous_questions": ["one"] * 4}, "invalid_question"),
        ({"mode": "ask", "question": FIRST}, "choose_one_document"),
        ({"mode": "summary", "question": FIRST}, "invalid_workflow_mode"),
    ]:
        response = client.post(url, headers=owner, data=data)
        assert response.status_code == 422 and response.json()["detail"] == error
    template = client.get(f"{API}/templates/smart-document-ask").json()
    assert client.post(f"{API}/validate", json=template).json()["valid"]
    bad = ask(client, owner, FIRST, file=("atlas.csv", AUTOMATION.encode()))
    assert bad["execution"]["error"] == "unsupported_format"
    result = ask(client, owner, FIRST, file=("atlas.txt", AUTOMATION.encode()), locale="en")
    assert result["result"]["sources"][0]["page"] is None


@pytest.mark.parametrize("locale", ["ko", "en"])
def test_document_chat_ui_switching_clear_suggestions_and_context(running_questions, monkeypatch, locale):
    client, provider, owner = running_questions
    key = owner["Authorization"].removeprefix("Bearer ")
    for name, content in [("a.txt", AUTOMATION), ("b.txt", AUTOMATION + " A separate example.")]:
        assert client.post("/api/rag/documents", headers=owner, files={"file": (name, content.encode())}).status_code == 202
    sent = []

    def request(method, path, token="", **kwargs):
        response = client.request(method, path, headers={"Authorization": f"Bearer {token}"} if token else {}, **kwargs)
        response.raise_for_status()
        result = response.json()
        if method == "POST" and path.endswith("/start"):
            sent.append(kwargs["data"].copy())
            finished(client, owner, result["id"])
        return result

    monkeypatch.setattr(view, "request_json", request)
    text = view.WORKFLOW_COPY[locale]
    app = AppTest.from_string(
        f"from frontend.views.workflows import render_workflows\nrender_workflows('{locale}', 'Workflow Studio')"
    )
    app.session_state["rag_token"] = key
    app.session_state["studio_template"] = "smart-document"
    app.run()
    app.radio(key="studio_document_source").set_value("existing").run()
    app.radio(key="studio_document_mode").set_value("ask").run()
    assert not app.exception
    assert app.text_input(key="studio_question").proto.placeholder == text["question_placeholder"]

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception

    click(text["suggested_questions"][0])
    assert app.text_input(key="studio_question").value == text["suggested_questions"][0]
    click(text["ask_question"])
    assert len(app.chat_message) == 2
    assert any(QUOTE == elem.value for elem in app.text)
    app.text_input(key="studio_question").set_value(text["suggested_questions"][0])
    click(text["ask_question"])
    assert len(sent) == 1
    app.text_input(key="studio_question").set_value(FOLLOWUP)
    click(text["ask_question"])
    assert len(app.chat_message) == 4
    assert sent[-1]["previous_questions"] == [text["suggested_questions"][0]]
    assert len(provider.rewrites) == 1

    selected = app.selectbox(key="studio_document_id")
    documents = client.get("/api/rag/documents", headers=owner).json()
    selected.select(next(doc["id"] for doc in documents if doc["id"] != selected.value)).run()
    assert not app.exception and not app.chat_message
    app.text_input(key="studio_question").set_value(FIRST)
    click(text["ask_question"])
    assert sent[-1]["previous_questions"] == []
    click(text["clear_conversation"])
    assert not app.chat_message


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="requires real Gemini access with a synthetic PDF")
def test_live_document_summary_and_korean_question_chain(tmp_path):
    config = replace(Config.from_environment(), database_path=tmp_path / "comments.sqlite3", rag_dir=tmp_path / "rag")
    with TestClient(create_app(config)) as client:
        assert gemini_api_key(), "Gemini API key is missing"
        owner = authorization(client)
        summary = finished(client, owner, launch(client, owner, "smart-document",
                           files={"file": ("atlas-automation.pdf", pdf_bytes(AUTOMATION))}, data={"locale": "ko"}))
        assert summary["execution"]["status"] == "completed", summary["execution"]
        assert summary["result"]["supported"], summary["result"]
        documents = client.get("/api/rag/documents", headers=owner).json()
        identifier = documents[0]["id"]
        first = ask(client, owner, FIRST, identifier)
        followup = ask(client, owner, FOLLOWUP, identifier, previous=[FIRST])
        absence = ask(client, owner, ABSENT, identifier, previous=[FIRST, FOLLOWUP])
        for item in (first, followup):
            answer = item["result"]
            assert answer["supported"], item
            assert all(source["page"] == 2 and source["snippet"] in AUTOMATION for source in answer["sources"])
        assert "SMTP" in followup["result"]["answer"]
        assert absence["result"]["answer"] == "제공된 문서에서 해당 정보를 확인할 수 없습니다."
        assert not absence["result"]["sources"]
        assert len(client.get("/api/rag/documents", headers=owner).json()) == 1
        print("PDF summary sections:", [key for key, value in summary["result"].items() if value and key != "supported"])
        for item in (first, followup, absence):
            print(item["result"]["answer"], "pages:", [source["page"] for source in item["result"]["sources"]])
