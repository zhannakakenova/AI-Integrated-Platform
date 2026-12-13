import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.repositories.comments import CommentRepository
from backend.schemas.comments import (
    CommentPage,
    CommentRecord,
    IncomingComment,
    Receipt,
    ReplySettings,
    SettingsPatch,
)

bearer = HTTPBearer(auto_error=False)


def require_token(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> None:
    token = request.app.state.comment_token
    if token and (not credentials or not hmac.compare_digest(credentials.credentials.encode(), token.encode())):
        raise HTTPException(401, "Invalid comment API token", headers={"WWW-Authenticate": "Bearer"})


def get_repository(request: Request) -> CommentRepository:
    return request.app.state.comment_repository


router = APIRouter(tags=["Comments"], dependencies=[Depends(require_token)])
Repository = Annotated[CommentRepository, Depends(get_repository)]


@router.post("/webhook/comment", status_code=202, responses={200: {"model": Receipt, "description": "Duplicate event"}})
def receive_comment(comment: IncomingComment, repository: Repository, response: Response) -> Receipt:
    status, duplicate = repository.add(comment)
    if duplicate:
        response.status_code = 200
    return Receipt(comment_id=comment.comment_id, status=status, duplicate=duplicate)


@router.get("/api/comments")
def list_comments(
    repository: Repository,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    offset: Annotated[int, Query(ge=0, le=2_147_483_647)] = 0,
) -> CommentPage:
    return repository.list(limit, offset)


@router.get("/api/comments/{comment_id}")
def comment_detail(comment_id: str, repository: Repository) -> CommentRecord:
    record = repository.get(comment_id)
    if record is None:
        raise HTTPException(404, "Comment not found")
    return record


@router.post("/api/comments/{comment_id}/retry", status_code=202)
def retry_comment(comment_id: str, repository: Repository) -> Receipt:
    result = repository.retry(comment_id)
    if result == "missing":
        raise HTTPException(404, "Comment not found")
    if result == "conflict":
        raise HTTPException(409, "Only failed comments can be retried")
    return Receipt(comment_id=comment_id, status="pending")


@router.get("/api/settings")
def get_settings(repository: Repository) -> ReplySettings:
    return repository.get_settings()


@router.patch("/api/settings")
def update_settings(patch: SettingsPatch, repository: Repository) -> ReplySettings:
    return repository.update_settings(patch)
