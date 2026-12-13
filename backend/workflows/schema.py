from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from backend.schemas.rag import Answer, Source
from backend.schemas.vision import ImageClassification, ObjectDetection

NodeId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,39}$")]
Status = Literal["pending", "running", "completed", "failed", "skipped"]
Locale = Literal["en", "ko"]
DocumentMode = Literal["summary", "ask"]
Threshold = Annotated[float, Field(ge=0.01, le=1.0)]


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    type: NodeId
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    depends_on: NodeId | None = None
    config: dict[str, Threshold] = Field(default_factory=dict, max_length=1)


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: NodeId
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    nodes: Annotated[list[Node], Field(min_length=2, max_length=6)]


class Step(BaseModel):
    id: str
    type: str
    name: str
    status: Status = "pending"
    duration_ms: int | None = None
    error: str | None = None
    note: str | None = None


class Execution(BaseModel):
    id: UUID
    workflow_id: str
    workflow_name: str
    status: Status = "pending"
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: int | None = None
    error: str | None = None
    steps: list[Step]


class AnimalCrop(BaseModel):
    detection_index: int
    bbox_xyxy: tuple[int, int, int, int]
    classification: ImageClassification


class VisionReport(BaseModel):
    detection: ObjectDetection
    animals: list[AnimalCrop]
    crops_limited: bool


class SummarySection(BaseModel):
    text: Annotated[str, Field(max_length=800)]
    sources: list[Source]


class SummaryReport(BaseModel):
    supported: bool
    overview: SummarySection | None = None
    key_points: SummarySection | None = None
    important_facts: SummarySection | None = None
    conclusions: SummarySection | None = None


class DocumentAnswerReport(Answer):
    document_id: UUID


class ExecutionResult(BaseModel):
    execution: Execution
    result: VisionReport | SummaryReport | DocumentAnswerReport | None = None
