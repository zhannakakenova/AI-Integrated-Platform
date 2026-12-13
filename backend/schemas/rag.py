from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]


class Workspace(BaseModel):
    token: str


class DocumentRecord(BaseModel):
    id: str
    name: str
    status: Literal["pending", "processing", "ready", "failed", "deleting"]
    created_at: str
    chunks: int
    error: str | None


class AskRequest(BaseModel):
    question: Question
    document_ids: Annotated[list[UUID] | None, Field(max_length=20)] = None
    previous_questions: Annotated[list[Question], Field(max_length=3)] = Field(default_factory=list)


class Source(BaseModel):
    id: str
    document_id: str
    document_name: str
    page: int | None
    snippet: str


class Answer(BaseModel):
    supported: bool
    answer: str
    sources: list[Source]
