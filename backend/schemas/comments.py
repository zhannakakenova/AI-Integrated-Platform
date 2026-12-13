from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, Field, StringConstraints, field_validator

CommentStatus = Literal["pending", "processing", "completed", "failed"]
ReplyErrorCode = Literal[
    "missing_key", "provider_auth", "provider_model", "provider_quota", "provider_network",
    "provider_timeout", "provider_unavailable", "provider_request", "provider_error",
    "faq_error", "empty_reply", "interrupted", "generation_error",
]
ShortText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=128)]
Guidance = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500)]


class IncomingComment(BaseModel):
    comment_id: ShortText
    post_id: ShortText
    author: ShortText
    content: Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000)]
    platform: ShortText | None = None
    created_at: AwareDatetime | None = None

    @field_validator("comment_id")
    @classmethod
    def validate_comment_id(cls, value: str) -> str:
        if value in {".", ".."} or any(char in "/\\" or ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError("comment_id must be a single URL path segment")
        return value


class CommentRecord(IncomingComment):
    status: CommentStatus
    reply: str | None
    error_code: ReplyErrorCode | None
    received_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class CommentPage(BaseModel):
    items: list[CommentRecord]
    total: int
    counts: dict[CommentStatus, int]


class Receipt(BaseModel):
    accepted: bool = True
    comment_id: str
    status: CommentStatus
    duplicate: bool = False


class ReplySettings(BaseModel):
    enabled: bool = False
    guidance: Guidance = "Use a friendly, professional and concise tone."


class SettingsPatch(BaseModel):
    enabled: Annotated[bool, Field(strict=True)] | None = None
    guidance: Guidance | None = None
