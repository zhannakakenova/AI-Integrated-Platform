import httpx
import pytest

from backend.main import app


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.mark.anyio
async def test_health_returns_liveness_status(client):
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_health_is_documented(client):
    response = await client.get("/openapi.json")

    assert response.status_code == 200
    assert "200" in response.json()["paths"]["/health"]["get"]["responses"]
