from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from backend.core.config import Config
from backend.main import create_app
from backend.repositories.comments import CommentRepository
from backend.schemas.comments import IncomingComment, SettingsPatch
from backend.services.reply_agent import ReplyError

COMMENT = {
    "comment_id": "event-1",
    "post_id": "post-1",
    "author": "student",
    "content": "대시보드를 영어로 볼 수 있나요?",
    "created_at": "2026-11-22T19:15:00+09:00",
    "platform": "test",
}


def await_state(client: TestClient, status: str) -> dict:
    deadline = monotonic() + 4
    while monotonic() < deadline:
        comment = client.get("/api/comments/event-1").json()
        if comment["status"] == status:
            return comment
        sleep(0.03)
    pytest.fail(f"Comment did not reach {status}")


def test_webhook_queues_once_and_draft_runs_in_background(tmp_path):
    started = Event()
    finish = Event()
    calls = []

    def generate(content, guidance, model):
        calls.append((content, guidance, model))
        started.set()
        assert finish.wait(4)
        return "Test draft"

    config = Config(tmp_path / "comments.sqlite3")
    with TestClient(create_app(config, generate)) as client:
        assert client.get("/api/settings").json()["enabled"] is False
        first = client.post("/webhook/comment", json=COMMENT)
        assert first.status_code == 202
        assert first.json() == {
            "accepted": True, "comment_id": "event-1", "status": "pending", "duplicate": False,
        }
        duplicate = client.post("/webhook/comment", json={**COMMENT, "content": "Replacement"})
        assert duplicate.status_code == 200
        assert duplicate.json()["duplicate"] is True
        assert client.get("/api/comments/event-1").json()["content"] == COMMENT["content"]
        assert client.post("/api/comments/event-1/retry").status_code == 409

        changed = client.patch("/api/settings", json={"enabled": True, "guidance": "Answer briefly."})
        assert changed.json() == {"enabled": True, "guidance": "Answer briefly."}
        assert started.wait(4)
        try:
            processing = client.get("/api/comments/event-1").json()
            assert processing["status"] == "processing"
            assert processing["started_at"]
            assert processing["reply"] is None
            during_processing = client.post("/webhook/comment", json=COMMENT)
            assert during_processing.status_code == 200
            assert during_processing.json()["status"] == "processing"
        finally:
            finish.set()
        completed = await_state(client, "completed")
        assert completed["reply"] == "Test draft"
        assert completed["finished_at"]
        assert completed["error_code"] is None
        history = client.get("/api/comments").json()
        assert history["total"] == 1
        assert history["counts"] == {"pending": 0, "processing": 0, "completed": 1, "failed": 0}
        assert history["items"] == [completed]
        assert client.get("/api/comments", params={"offset": 1}).json()["items"] == []

    with TestClient(create_app(config, generate)) as client:
        assert client.get("/api/comments/event-1").json() == completed
        assert client.get("/api/settings").json()["enabled"] is True
    assert calls == [(COMMENT["content"], "Answer briefly.", config.gemini_model)]


def test_failure_is_persisted_and_can_be_retried(tmp_path, caplog):
    outcomes = iter((ReplyError("provider_quota", http_status=429, reason="RATE_LIMIT_EXCEEDED"), "Recovered test draft"))

    def generate(*_args):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with TestClient(create_app(Config(tmp_path / "comments.sqlite3"), generate)) as client:
        assert client.patch("/api/settings", json={"enabled": True}).status_code == 200
        assert client.post("/webhook/comment", json=COMMENT).status_code == 202
        failed = await_state(client, "failed")
        assert failed["error_code"] == "provider_quota"
        assert failed["reply"] is None
        assert "code=provider_quota attempt=1 http_status=429 reason=RATE_LIMIT_EXCEEDED" in caplog.text
        assert COMMENT["content"] not in caplog.text
        assert client.patch("/api/settings", json={"enabled": False}).status_code == 200
        assert client.post("/api/comments/event-1/retry").status_code == 202
        pending = client.get("/api/comments/event-1").json()
        assert pending["status"] == "pending"
        assert pending["error_code"] is None
        assert pending["finished_at"] is None
        assert client.patch("/api/settings", json={"enabled": True}).status_code == 200
        assert await_state(client, "completed")["reply"] == "Recovered test draft"


@pytest.mark.parametrize("replacement", [
    {"content": "   "},
    {"post_id": 42},
    {"author": None},
    {"created_at": "2026-11-22T19:15:00"},
    {"comment_id": "path/fragment"},
])
def test_webhook_rejects_invalid_data(tmp_path, replacement):
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3"))) as client:
        assert client.post("/webhook/comment", json={**COMMENT, **replacement}).status_code == 422
        assert client.get("/api/comments").json()["total"] == 0


def test_authentication_and_missing_resource(tmp_path):
    with TestClient(create_app(Config(tmp_path / "comments.sqlite3", api_token="test-token"))) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/comments").status_code == 401
        assert client.post("/webhook/comment", json=COMMENT).status_code == 401
        assert client.get("/api/settings", headers={"Authorization": "Bearer wrong"}).status_code == 401
        client.headers["Authorization"] = "Bearer test-token"
        assert client.get("/api/settings").status_code == 200
        assert client.post("/webhook/comment", json={"author": "student"}).status_code == 422
        assert client.patch("/api/settings", json={"enabled": "yes"}).status_code == 422
        assert client.get("/api/comments/missing").status_code == 404
        assert client.post("/api/comments/missing/retry").status_code == 404


def test_concurrent_delivery_and_claim_are_atomic(tmp_path):
    repository = CommentRepository(tmp_path / "comments.sqlite3")
    repository.initialize()
    repository.update_settings(SettingsPatch(enabled=True))
    event = IncomingComment.model_validate(COMMENT)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(repository.add, [event] * 10))
        assert results.count(("pending", False)) == 1
        claims = list(pool.map(lambda _: repository.claim_next(), range(6)))
        assert sum(claim is not None for claim in claims) == 1


def test_interrupted_attempt_cannot_overwrite_retry(tmp_path):
    repository = CommentRepository(tmp_path / "comments.sqlite3")
    repository.initialize()
    repository.update_settings(SettingsPatch(enabled=True))
    repository.add(IncomingComment.model_validate(COMMENT))
    _, _, first = repository.claim_next()
    with closing(repository.connect()) as db, db:
        db.execute("UPDATE comments SET started_at = ?", ((datetime.now(UTC) - timedelta(minutes=6)).isoformat(),))
    assert repository.claim_next() is None
    assert repository.get("event-1").error_code == "interrupted"
    assert repository.retry("event-1") == "queued"
    _, _, second = repository.claim_next()
    repository.finish("event-1", first, reply="Stale")
    assert repository.get("event-1").status == "processing"
    repository.finish("event-1", second, reply="New")
    assert repository.get("event-1").reply == "New"
