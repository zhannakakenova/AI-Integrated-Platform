from fastapi import APIRouter

from backend.schemas.health import HealthResponse

router = APIRouter(tags=["System"])


@router.get("/health", summary="Check API liveness")
def health() -> HealthResponse:
    return HealthResponse()
