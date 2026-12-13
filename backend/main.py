import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.api.analytics import router as analytics_router
from backend.api.comments import router as comments_router
from backend.api.health import router as health_router
from backend.api.rag import router as rag_router
from backend.api.vision import router as vision_router
from backend.api.workflows import router as workflows_router
from backend.core.config import Config
from backend.rag.service import RagService
from backend.repositories.comments import CommentRepository
from backend.services.comment_worker import ReplyGenerator, run_comment_worker
from backend.services.reply_agent import generate_reply

from backend.workflows.service import WorkflowService

log = logging.getLogger(__name__)


def create_app(config: Config | None = None, generate: ReplyGenerator = generate_reply) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = config or Config.from_environment()
        repository = CommentRepository(settings.database_path)
        await asyncio.to_thread(repository.initialize)
        app.state.comment_repository = repository
        app.state.comment_token = settings.api_token
        app.state.analytics_dir = settings.analytics_dir
        app.state.vision_dir = settings.vision_dir
        app.state.rag = RagService(settings.rag_dir or settings.database_path.parent / "rag", settings.gemini_model)
        await asyncio.to_thread(app.state.rag.repository.initialize)
        studio = WorkflowService(settings.database_path.parent / "workflows.sqlite3",
                                 app.state.rag, settings.vision_dir)
        await asyncio.to_thread(studio.repository.initialize)
        app.state.workflows = studio
        stopped = asyncio.Event()
        worker = asyncio.create_task(run_comment_worker(repository, generate, settings.gemini_model, stopped))
        try:
            yield
        finally:
            stopped.set()
            await worker
            await asyncio.to_thread(studio.close)

    api = FastAPI(
        title="AI Integrated Platform API",
        version="0.5.0",
        description="Comments, analytics, computer vision, and document question answering.",
        lifespan=lifespan,
    )
    api.include_router(health_router)
    api.include_router(comments_router)
    api.include_router(analytics_router)
    api.include_router(vision_router)
    api.include_router(rag_router)
    api.include_router(workflows_router)

    @api.exception_handler(sqlite3.Error)
    async def storage_error(_request: Request, _error: sqlite3.Error) -> JSONResponse:
        log.error("SQLite operation in the comment API failed")
        return JSONResponse(status_code=503, content={"detail": "Comment storage is unavailable"})

    return api


app = create_app()
