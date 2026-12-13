from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from backend.core.config import Config, gemini_api_key
from backend.main import create_app
from backend.rag.gemini import Citation, GeneratedSection, GeneratedSummary
from backend.schemas.vision import Detection, ImageClassification, ImageNetGroupScores, ObjectDetection
from backend.workflows import nodes
from backend.workflows.engine import NodeType, Registry, WorkflowError
from backend.workflows.schema import Node, Workflow
from frontend.views import workflows as view

API = "/api/workflows"
TEXT = "The Atlas workshop begins at 14:20 on Wednesday in Room 7. Bring a notebook."


def authorization(client):
    key = client.post("/api/rag/workspaces").json()["token"]
    return {"Authorization": f"Bearer {key}"}


def small_png():
    output = BytesIO()
    Image.new("RGB", (40, 30)).save(output, format="PNG")
    return output.getvalue()


def launch(client, owner, kind, **kwargs):
    response = client.post(f"{API}/templates/{kind}/start", headers=owner, **kwargs)
    assert response.status_code == 202, response.json()
    assert response.json()["status"] == "pending"
    return response.json()["id"]


def finished(client, owner, identifier):
    deadline = monotonic() + 45
    while monotonic() < deadline:
        response = client.get(f"{API}/executions/{identifier}/result", headers=owner)
        assert response.status_code == 200
        data = response.json()
        if data["execution"]["status"] not in {"pending", "running"}:
            return data
        sleep(0.02)
    pytest.fail("Workflow did not terminate")


def vision_result(items):
    return ObjectDetection(threshold=0.25, width=40, height=30, count=len(items), class_counts={},
                           detections=items, annotated_jpeg_base64="", inference_ms=1)


def test_engine_validates_types_registry_and_order():
    registry = Registry()
    registry.register("a", NodeType(int, str, lambda value, *_: str(value)))
    registry.register("b", NodeType(str, list, lambda value, *_: list(value)))
    with pytest.raises(WorkflowError, match="duplicate_node_type"):
        registry.register("a", registry.types["a"])
    a = Node(id="first", type="a", name="One")
    b = Node(id="second", type="b", name="Two", depends_on=a.id)
    workflow = Workflow(id="sample", name="Sample", nodes=[b, a])
    order = registry.validate(workflow, {"a"}, {"b"})
    logs = []
    assert registry.execute(order, 42, None, lambda: None, logs.append) == ["4", "2"]
    assert [(step.id, step.status) for step in logs] == [
        ("first", "running"), ("first", "completed"), ("second", "running"), ("second", "completed"),
    ]
    with pytest.raises(WorkflowError, match="incompatible_node_types"):
        registry.validate(Workflow(id="bad", name="Bad", nodes=[a, b.model_copy(update={"type": "a"})]), {"a"}, {"a"})


@pytest.mark.parametrize(("change", "reason"), [
    ({"depends_on": "ghost"}, "unknown_dependency"),
    ({"depends_on": "first"}, "cycle"),
    ({"id": "first"}, "duplicate_node_id"),
    ({"type": "unknown"}, "unknown_node_type"),
    ({"config": {"bad": .3}}, "invalid_node_configuration"),
])
def test_invalid_definitions(change, reason):
    registry = Registry()
    registry.register("a", NodeType(int, int, lambda value, *_: value))
    registry.register("b", registry.types["a"])
    first = Node(id="first", type="a", name="One")
    second = Node(id="second", type="b", name="Two", depends_on="first")
    if reason == "cycle":
        first = first.model_copy(update={"depends_on": "second"})
    second = second.model_copy(update=change)
    with pytest.raises(WorkflowError, match=reason):
        registry.validate(Workflow(id="sample", name="Sample", nodes=[first, second]), {"a"}, {"b"})


@pytest.mark.parametrize("animals", [True, False])
def test_vision_crops_only_valid_animals_and_preserves_coordinates(tmp_path, monkeypatch, animals):
    detections = [Detection(label="bus", confidence=.94, bbox_xyxy=(0, 0, 40, 30))]
    if animals:
        detections.extend([
            Detection(label="dog", confidence=.81, bbox_xyxy=(20.1, 12.2, 42, 32)),
            Detection(label="cat", confidence=.91, bbox_xyxy=(-2, 3.2, 18.2, 24.6)),
            Detection(label="cat", confidence=.99, bbox_xyxy=(3.2, 2.1, 3.2, 2.1)),
        ])
    crop_sizes = []

    def classify(image, _root):
        crop_sizes.append(image.size)
        return ImageClassification(animal="cat", group_scores=ImageNetGroupScores(cat=.8, dog=.1, other=.1),
                                   confidence=.8, imagenet_class="tabby", imagenet_confidence=.6, inference_ms=1)

    monkeypatch.setattr(nodes.inference, "detect", lambda *_: vision_result(detections))
    monkeypatch.setattr(nodes.inference, "classify", classify)
    config = Config(tmp_path / "comments.sqlite3")
    with TestClient(create_app(config)) as client:
        owner = authorization(client)
        outsider = authorization(client)
        identifier = launch(client, owner, "smart-vision", files={"file": ("pet.png", small_png())})
        data = finished(client, owner, identifier)
        assert data["execution"]["status"] == "completed"
        assert client.get(f"{API}/executions/{identifier}", headers=outsider).status_code == 404
        assert client.get(f"{API}/executions/{identifier}/result", headers=outsider).status_code == 404
        assert client.post(f"{API}/executions/{identifier}/cancel", headers=outsider).status_code == 404
        assert client.get(f"{API}/executions", headers=outsider).json() == []
        if animals:
            assert crop_sizes == [(19, 22), (20, 18)]
            assert [item["detection_index"] for item in data["result"]["animals"]] == [2, 1]
            assert data["result"]["detection"]["detections"][2]["bbox_xyxy"] == [-2, 3.2, 18.2, 24.6]
        else:
            assert not crop_sizes
            assert data["execution"]["steps"][2]["status"] == "skipped"
    with TestClient(create_app(config)) as client:
        assert client.get(f"{API}/executions", headers=owner).json()[0]["id"] == identifier
        assert client.get(f"{API}/executions/{identifier}/result", headers=owner).json()["result"] is None


class FakeSummaryProvider:
    def __init__(self, forged=False):
        self.forged = forged
        self.embedding_calls = 0

    def embed_documents(self, texts):
        self.embedding_calls += 1
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, _query):
        return [1.0, 0.0]

    def summarize(self, sources, _locale):
        return GeneratedSummary(overview=GeneratedSection(text="The workshop starts at 14:20.", citations=[
            Citation(source_id=sources[0].id, quote="invented time" if self.forged else "14:20 on Wednesday"),
        ]), key_points=None, important_facts=None, conclusions=None)


def test_document_workflow_reuses_index_and_validates_citations(tmp_path):
    app = create_app(Config(tmp_path / "comments.sqlite3"))
    with TestClient(app) as client:
        provider = FakeSummaryProvider()
        app.state.rag.provider = provider
        owner = authorization(client)
        result = finished(client, owner, launch(client, owner, "smart-document",
                                                 files={"file": ("atlas.txt", TEXT.encode())}, data={"locale": "en"}))
        assert result["result"]["overview"]["sources"][0]["snippet"] == "14:20 on Wednesday"
        documents = client.get("/api/rag/documents", headers=owner).json()
        document_id = documents[0]["id"]
        assert client.post(f"{API}/templates/smart-document/start", headers=authorization(client),
                           data={"document_id": document_id}).status_code == 404
        copied = finished(client, owner, launch(client, owner, "smart-document",
                                                files={"file": ("copy.txt", TEXT.encode())}))
        assert copied["result"]["overview"]["sources"][0]["document_name"] == "atlas.txt"
        provider.forged = True
        forged = finished(client, owner, launch(client, owner, "smart-document", data={"document_id": document_id}))
        assert provider.embedding_calls == 1
        assert not forged["result"]["supported"]
        assert forged["execution"]["steps"][2]["status"] == "skipped"
        client.delete(f"/api/rag/documents/{document_id}", headers=owner)
        old_id = result["execution"]["id"]
        assert client.get(f"{API}/executions/{old_id}/result", headers=owner).json()["result"] is None


def test_failing_upload_skips_dependent_nodes_and_api_validates(tmp_path):
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3"))) as client:
        assert len(client.get(f"{API}/templates").json()) == 2
        template = client.get(f"{API}/templates/smart-vision").json()
        assert client.get(f"{API}/templates/missing").status_code == 404
        types = client.get(f"{API}/node-types").json()
        assert {item["type"] for item in types} >= {"yolo_detection", "rag_retrieval"}
        assert client.post(f"{API}/validate", json=template).json()["valid"]
        assert client.post(f"{API}/validate", json={}).status_code == 422
        assert client.get(f"{API}/executions").status_code == 401
        owner = authorization(client)
        assert client.post(f"{API}/templates/smart-vision/start", headers=owner).status_code == 422
        data = finished(client, owner, launch(client, owner, "smart-vision", files={"file": ("bad.png", b"bad")}))
        assert data["execution"]["error"] == "invalid_image"
        assert [item["status"] for item in data["execution"]["steps"]] == ["failed", "skipped", "skipped", "skipped"]


def test_cancellation_and_owner_concurrency(tmp_path, monkeypatch):
    entered, released = Event(), Event()

    def detect(*_):
        entered.set()
        released.wait(5)
        return vision_result([])

    monkeypatch.setattr(nodes.inference, "detect", detect)
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3"))) as client:
        owner = authorization(client)
        files = {"file": ("image.png", small_png())}
        identifier = launch(client, owner, "smart-vision", files=files)
        try:
            assert entered.wait(3)
            assert client.post(f"{API}/templates/smart-vision/start", headers=owner, files=files).status_code == 429
            assert client.get("/health").json()["status"] == "ok"
            assert client.post(f"{API}/executions/{identifier}/cancel", headers=owner).status_code == 202
        finally:
            released.set()
        result = finished(client, owner, identifier)
        assert result["execution"]["status"] == "skipped"
        assert result["execution"]["error"] == "cancelled"


@pytest.mark.parametrize("locale", ["ko", "en"])
def test_studio_renders_both_languages(monkeypatch, locale):
    monkeypatch.setattr(view, "api", lambda *_args, **_kwargs: [item.model_dump() for item in nodes.TEMPLATES.values()])
    app = AppTest.from_string(
        f"from frontend.views.workflows import render_workflows\nrender_workflows('{locale}', 'AI Workflow Studio')"
    ).run()
    assert not app.exception
    assert any(header.value == view.WORKFLOW_COPY[locale]["templates"] for header in app.subheader)
    assert len(app.button) == 4


@pytest.mark.skipif(os.getenv("RUN_VISION_SMOKE") != "1", reason="requires cached CPU model weights")
def test_real_smart_vision(tmp_path):
    image = Path("frontend/assets/examples/cat.jpg").read_bytes()
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3"))) as client:
        owner = authorization(client)
        data = finished(client, owner, launch(client, owner, "smart-vision", files={"file": ("cat.jpg", image)}))
    result = data["result"]
    assert data["execution"]["status"] == "completed", data["execution"]
    assert any(item["label"] == "cat" for item in result["detection"]["detections"])
    assert any(item["classification"]["animal"] == "cat" for item in result["animals"])
    print("Smart Vision:", [(item["label"], round(item["confidence"], 4)) for item in result["detection"]["detections"]],
          [(crop["classification"]["animal"], round(crop["classification"]["group_scores"]["cat"], 4))
           for crop in result["animals"]], data["execution"]["duration_ms"])


@pytest.mark.skipif(os.getenv("RUN_RAG_LIVE") != "1", reason="requires a Gemini API key")
def test_real_smart_document(tmp_path):
    config = replace(Config.from_environment(), database_path=tmp_path / "comments.sqlite3", rag_dir=tmp_path / "rag")
    with TestClient(create_app(config)) as client:
        assert gemini_api_key(), "Gemini API key is missing"
        owner = authorization(client)
        data = finished(client, owner, launch(client, owner, "smart-document",
                                                files={"file": ("atlas.txt", TEXT.encode())}, data={"locale": "en"}))
    assert data["execution"]["status"] == "completed", data["execution"]
    result = data["result"]
    assert result["supported"], result
    sections = [result[key] for key in ("overview", "key_points", "important_facts", "conclusions") if result[key]]
    assert any("14:20" in section["text"] for section in sections)
    assert all(source["snippet"] in TEXT and source["document_name"] == "atlas.txt"
               for section in sections for source in section["sources"])
    print("Smart Document:", [(section["text"], [s["snippet"] for s in section["sources"]]) for section in sections],
          data["execution"]["duration_ms"])
