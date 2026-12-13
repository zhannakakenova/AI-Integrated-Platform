from dataclasses import replace
from io import BytesIO
import os

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from backend.core.config import Config
from backend.main import create_app
from backend.rag import documents
from backend.rag import gemini
from backend.rag.gemini import Citation, GeneratedAnswer, RagProviderError

EN = "The Pine Laboratory rehearsal begins at 14:20 on Friday."
KO = "달빛 도서관의 토요일 개관 시간은 오전 10시입니다. 주말에는 동쪽 출입구를 이용합니다."
RU = "Музей открывается в 12:30."


def test_rag_gemini_backs_off_only_for_transient_unavailability(monkeypatch):
    from backend.services.reply_agent import ReplyError

    delays = []
    failures = iter(("provider_unavailable", "provider_unavailable"))
    monkeypatch.setattr(gemini, "sleep", delays.append)
    monkeypatch.setattr(gemini, "provider_failure", lambda _: ReplyError(next(failures), http_status=503))

    def request():
        if len(delays) < 2:
            raise RuntimeError
        return "ready"

    assert gemini.provider_call("answer", request) == "ready"
    assert delays == [1.0, 4.0]
    monkeypatch.setattr(gemini, "provider_failure", lambda _: ReplyError("provider_quota", http_status=429))
    delays.clear()
    with pytest.raises(RagProviderError, match="provider_quota"):
        gemini.provider_call("answer", request)
    assert delays == []


def pdf_bytes(text=None):
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    if text:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 200 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class FakeGemini:
    calls = 0
    forged = False

    @staticmethod
    def vector(text):
        if "Pine" in text or "rehearsal" in text:
            return [1.0, 0.0, 0.0]
        if any(item in text for item in ("도서관", "Library", "entrance", "director")):
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        return [self.vector(text) for text in texts]

    def embed_query(self, query):
        return self.vector(query)

    def rewrite(self, question, previous):
        return f"{previous[-1]} {question}"

    def answer(self, question, query, sources):
        self.calls += 1
        if "telephone" in question or not sources:
            return GeneratedAnswer(supported=False, answer="", citations=[])
        source = sources[0]
        if self.forged:
            return GeneratedAnswer(supported=True, answer="made up", citations=[
                Citation(source_id=source.id, quote="a quote absent from the retrieved text"),
            ])
        return GeneratedAnswer(supported=True, answer=source.snippet, citations=[
            Citation(source_id=source.id, quote=source.snippet),
        ])


@pytest.fixture
def running(tmp_path):
    config = Config(tmp_path / "comments.sqlite3")
    app = create_app(config)
    with TestClient(app) as client:
        app.state.rag.provider = FakeGemini()
        yield client, app.state.rag, config


def workspace(api):
    response = api.post("/api/rag/workspaces")
    assert response.status_code == 201
    return {"Authorization": f"Bearer {response.json()['token']}"}


def upload(api, auth, name, data):
    return api.post("/api/rag/documents", headers=auth, files={"file": (name, data)})


def ask(api, auth, question, ids=None, previous=None):
    return api.post("/api/rag/ask", headers=auth, json={
        "question": question, "document_ids": ids, "previous_questions": previous or [],
    })


def test_document_extraction_preserves_physical_page_and_overlaps():
    assert documents.extract("schedule.pdf", pdf_bytes(EN))[0].metadata["page"] == 2
    assert documents.extract("russian.txt", RU.encode("utf-16"))[0].page_content == RU
    assert documents.extract("korean.txt", KO.encode())[0].page_content == KO
    data = "".join(f"{n:04d}abcdefghij" for n in range(150)).encode()
    chunks = documents.chunks_from_upload("long.txt", data)
    assert len(chunks) > 2
    assert all(len(chunk.page_content) <= 900 for chunk in chunks)
    assert chunks[0].page_content[-150:] == chunks[1].page_content[:150]


def test_ingestion_retrieval_filtering_references_and_session_isolation(running):
    api, rag, _ = running
    first, second = workspace(api), workspace(api)
    assert api.get("/api/rag/documents").status_code == 401
    pdf = upload(api, first, "schedule.pdf", pdf_bytes(EN))
    txt = upload(api, first, "도서관.txt", KO.encode())
    assert pdf.status_code == txt.status_code == 202
    assert pdf.json()["status"] == "pending"
    pdf_id, txt_id = pdf.json()["id"], txt.json()["id"]
    assert upload(api, first, "other.txt", KO.encode()).status_code == 409
    assert upload(api, second, "other.txt", KO.encode()).status_code == 202
    assert {doc["status"] for doc in api.get("/api/rag/documents", headers=first).json()} == {"ready"}
    assert api.get(f"/api/rag/documents/{txt_id}", headers=second).status_code == 404
    assert ask(api, second, "Where is the Library?", [txt_id]).status_code == 409

    response = ask(api, first, "When does the Pine rehearsal start?").json()
    assert response["supported"] and response["answer"] == EN
    source = response["sources"][0]
    assert source["page"] == 2 and source["document_name"] == "schedule.pdf"
    assert api.get(f"/api/rag/sources/{source['id']}", headers=first).json()["snippet"] == EN
    assert api.get(f"/api/rag/sources/{source['id']}", headers=second).status_code == 404
    assert ask(api, first, "When does the Pine rehearsal start?", [txt_id]).json()["supported"] is False
    assert ask(api, first, "달빛 도서관은 몇 시에 열리나요?", [txt_id]).json()["answer"] == KO
    assert ask(api, first, "Which entrance then?", [txt_id], ["When is the Library open?"]).json()["supported"]
    assert ask(api, first, "What is the director's telephone number?").json()["supported"] is False
    assert ask(api, first, "В котором часу открывается музей?", []).json()["answer"].startswith("По загруженным")

    rag.provider.forged = True
    assert ask(api, first, "When does the Pine rehearsal start?").json()["sources"] == []
    assert api.delete(f"/api/rag/documents/{pdf_id}", headers=second).status_code == 404
    assert api.delete(f"/api/rag/documents/{pdf_id}", headers=first).status_code == 204
    assert api.get(f"/api/rag/documents/{pdf_id}", headers=first).status_code == 404
    assert api.get(f"/api/rag/sources/{source['id']}", headers=first).status_code == 404
    assert rag.vectors.collection.get(ids=[source["id"]])["ids"] == []


@pytest.mark.parametrize(("name", "data", "status", "error"), [
    ("../escape.txt", b"hello", 422, "invalid_filename"),
    ("test.png", b"hello", 415, "unsupported_format"),
    ("invalid.pdf", b"not pdf", 422, "invalid_pdf"),
    ("broken.pdf", b"%PDF-1.7\ncorrupt", 202, "invalid_pdf"),
    ("scanned.pdf", pdf_bytes(), 202, "no_extractable_text"),
    ("binary.txt", b"\xff\x00\xa1", 202, "invalid_text"),
    ("empty.txt", b" ", 202, "empty_document"),
])
def test_validation_and_processing_errors(running, name, data, status, error):
    api, _, _ = running
    auth = workspace(api)
    response = upload(api, auth, name, data)
    assert response.status_code == status
    if status == 202:
        record = api.get(f"/api/rag/documents/{response.json()['id']}", headers=auth).json()
        assert record["status"] == "failed"
        assert record["error"] == error
    else:
        assert response.json()["detail"] == error


def test_question_and_upload_limits_and_provider_failures(running, monkeypatch):
    api, rag, _ = running
    auth = workspace(api)
    assert api.post("/api/rag/ask", content=b"x" * 25_000, headers=auth).status_code == 413
    assert upload(api, auth, "oversize.txt", bytes(documents.MAX_BYTES + 1)).status_code == 413
    assert ask(api, auth, " " * 10).status_code == 422
    assert upload(api, auth, "schedule.txt", EN.encode()).status_code == 202

    def unavailable(_query):
        raise RagProviderError("provider_quota")

    monkeypatch.setattr(rag.provider, "embed_query", unavailable)
    response = ask(api, auth, "When is the Pine rehearsal?")
    assert response.status_code == 503 and response.json()["detail"] == "provider_quota"


def test_chroma_and_workspace_persist_across_app_restart(tmp_path):
    config = Config(tmp_path / "comments.sqlite3")
    first = create_app(config)
    with TestClient(first) as api:
        first.state.rag.provider = FakeGemini()
        auth = workspace(api)
        assert upload(api, auth, "schedule.txt", EN.encode()).status_code == 202
    second = create_app(config)
    with TestClient(second) as api:
        second.state.rag.provider = FakeGemini()
        assert ask(api, auth, "When is the Pine rehearsal?").json()["answer"] == EN


def test_streamlit_workspace_creation_upload_and_status(running, monkeypatch):
    from frontend.views import rag as page

    api, _, _ = running

    def request(method, path, *, token, timeout, files=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        response = api.request(method, path, headers=headers, files=files)
        response.raise_for_status()
        return response.json()

    monkeypatch.setattr(page, "request_json", request)
    app = AppTest.from_string('from frontend.views.rag import render_rag\nrender_rag("en", "Document Chat")').run()
    next(button for button in app.button if button.label == "Create a document workspace").click().run()
    app.file_uploader[0].upload("schedule.txt", EN.encode(), "text/plain")
    app.button(key="FormSubmitter:rag_upload-Upload document").click().run()
    assert not app.exception
    assert any(value.value == "schedule.txt" for value in app.text)
    assert any(value.value == "Ready" for value in app.caption)


def test_streamlit_rag_example_reuses_an_isolated_workspace(monkeypatch):
    from frontend.views import rag as page

    requests = []

    def call(method, path, token="", **kwargs):
        requests.append((method, path, token))
        if path == "/workspaces":
            return {"token": "demo-workspace"}
        assert token == "demo-workspace"
        if path == "/documents":
            assert b"14:20" in kwargs["files"]["file"][1]
            return {"id": "demo-document"}
        if path == "/documents/demo-document":
            return {"status": "ready"}
        assert path == "/ask"
        assert kwargs["payload"]["document_ids"] == ["demo-document"]
        if "phone" in kwargs["payload"]["question"]:
            return {"answer": "The document does not give a phone number.", "sources": []}
        return {"answer": "14:20", "sources": [
            {"document_name": "atlas-workshop.txt", "snippet": "The Atlas workshop begins at 14:20", "page": None},
        ]}

    monkeypatch.setattr(page, "call", call)
    app = AppTest.from_string('from frontend.views.rag import render_rag\nrender_rag("en", "Document Chat")').run()
    app.button(key="rag_try_example").click().run()
    assert not app.exception
    assert app.expander[0].label == "Source 1"
    app.button(key="rag_try_unanswered").click().run()
    assert not app.exception
    assert "phone number" in app.text[-1].value
    assert not app.expander
    assert requests.count(("POST", "/workspaces", "")) == 1
    assert requests.count(("POST", "/documents", "demo-workspace")) == 1
    assert "rag_token" not in app.session_state


def test_streamlit_chat_sends_bounded_history_and_renders_source(running, monkeypatch):
    from frontend.views import rag as page

    api, _, _ = running
    auth = workspace(api)
    token = auth["Authorization"].removeprefix("Bearer ")
    assert upload(api, auth, "schedule.pdf", pdf_bytes(EN)).status_code == 202
    questions = []

    def request(method, path, *, token, timeout, payload=None):
        if payload:
            questions.append(payload)
        response = api.request(method, path, headers={"Authorization": f"Bearer {token}"}, json=payload)
        response.raise_for_status()
        return response.json()

    monkeypatch.setattr(page, "request_json", request)
    app = AppTest.from_string(
        'import streamlit as st\nfrom frontend.views.rag import ask_documents, rag_copy\n'
        'st.session_state.setdefault("rag_history", {})\n'
        f'ask_documents(rag_copy("en"), {token!r})'
    ).run()
    app.chat_input[0].set_value("When does the Pine rehearsal start?").run()
    assert not app.exception
    assert any(expander.label == "Source 1 · Page 2" for expander in app.expander)
    app.chat_input[0].set_value("And on what day?").run()
    assert not app.exception
    assert questions[-1]["previous_questions"] == ["When does the Pine rehearsal start?"]
    assert len(app.chat_message) == 4


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="requires real Gemini access with synthetic documents")
def test_real_gemini_pdf_korean_and_followup(tmp_path):
    config = replace(Config.from_environment(), database_path=tmp_path / "comments.sqlite3", rag_dir=tmp_path / "rag")
    with TestClient(create_app(config)) as api:
        auth = workspace(api)
        pdf = upload(api, auth, "rehearsal.pdf", pdf_bytes(EN))
        txt = upload(api, auth, "library-ko.txt", KO.encode())
        assert pdf.status_code == txt.status_code == 202
        assert all(doc["status"] == "ready" for doc in api.get("/api/rag/documents", headers=auth).json())
        for question, response, term in [
            ("When does the Pine rehearsal begin?", ask(api, auth, "When does the Pine rehearsal begin?", [pdf.json()["id"]]), "14:20"),
            ("달빛 도서관은 토요일 몇 시에 문을 여나요?", ask(api, auth, "달빛 도서관은 토요일 몇 시에 문을 여나요?", [txt.json()["id"]]), "10"),
            ("Which entrance then?", ask(api, auth, "Which entrance then?", [txt.json()["id"]],
                                          ["When does the Moonlight Library open on Saturday?"]), "east"),
        ]:
            assert response.status_code == 200, response.json()
            result = response.json()
            assert result["supported"] and term in result["answer"].casefold()
            assert result["sources"]
            if term == "14:20":
                assert result["sources"][0]["page"] == 2
            print(question, result)
        absent = ask(api, auth, "What is the director's telephone number?", [txt.json()["id"]]).json()
        assert absent["supported"] is False and absent["sources"] == []
        print("unsupported", absent)
