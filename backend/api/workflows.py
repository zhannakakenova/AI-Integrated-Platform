from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.routing import APIRoute
from pydantic import ValidationError

from backend.api.rag import WorkspaceId
from backend.core.request_limits import bounded_request
from backend.rag.documents import MAX_BYTES
from backend.schemas.rag import AskRequest
from backend.vision.images import MAX_IMAGE_BYTES
from backend.workflows.engine import WorkflowError
from backend.workflows.nodes import ASK_TEMPLATE, DocumentInput, FINISHES, ImageInput, STARTS, TEMPLATES, registry
from backend.workflows.schema import DocumentMode, Execution, ExecutionResult, Locale, Workflow
from backend.workflows.service import WorkflowService


class BoundedWorkflowRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        limit = MAX_IMAGE_BYTES + 64 * 1024 if self.path.endswith("/start") else 24 * 1024

        async def limited(request: Request):
            if request.method == "POST":
                request = await bounded_request(request, limit, "request_too_large")
            return await handle(request)

        return limited


router = APIRouter(prefix="/api/workflows", tags=["AI Workflow Studio"], route_class=BoundedWorkflowRoute)


def service(request: Request) -> WorkflowService:
    return request.app.state.workflows


Service = Annotated[WorkflowService, Depends(service)]


def template(workflow_id):
    if workflow_id not in TEMPLATES:
        raise HTTPException(404, "workflow_not_found")
    return TEMPLATES[workflow_id]


@router.get("/templates")
def templates() -> list[Workflow]:
    return list(TEMPLATES.values())


@router.get("/templates/{workflow_id}")
def get_template(workflow_id: str) -> Workflow:
    if workflow_id == ASK_TEMPLATE.id:
        return ASK_TEMPLATE
    return template(workflow_id)


@router.get("/node-types")
def node_types():
    return [
        {"type": name, "input_schema": item.input_type.__name__, "output_schema": item.output_type.__name__,
         "config_keys": sorted(item.config_keys)}
        for name, item in registry.types.items()
    ]


@router.post("/validate")
def validate(workflow: Workflow):
    try:
        ordered = registry.validate(workflow, STARTS, FINISHES)
    except WorkflowError as error:
        raise HTTPException(422, str(error)) from None
    return {"valid": True, "ordered_node_ids": [node.id for node in ordered]}


@router.post("/templates/{workflow_id}/start", status_code=202)
def start(
    workflow_id: str, studio: Service, owner: WorkspaceId,
    file: Annotated[UploadFile | None, File()] = None,
    document_id: Annotated[UUID | None, Form()] = None,
    locale: Annotated[Locale, Form()] = "ko",
    threshold: Annotated[float, Form(ge=0.01, le=1.0)] = 0.25,
    mode: Annotated[DocumentMode, Form()] = "summary",
    question: Annotated[str | None, Form()] = None,
    previous_questions: Annotated[list[str] | None, Form()] = None,
) -> Execution:
    workflow = template(workflow_id)
    ask = None
    if mode == "ask":
        if workflow_id != "smart-document":
            raise HTTPException(422, "invalid_workflow_mode")
        try:
            ask = AskRequest(question=question, previous_questions=previous_questions or [])
        except ValidationError:
            raise HTTPException(422, "invalid_question") from None
        workflow = ASK_TEMPLATE
    elif question is not None or previous_questions:
        raise HTTPException(422, "invalid_workflow_mode")
    if workflow_id == "smart-vision":
        if file is None or document_id is not None:
            raise HTTPException(422, "image_required")
        workflow = workflow.model_copy(deep=True)
        next(node for node in workflow.nodes if node.type == "yolo_detection").config["threshold"] = threshold
        value = ImageInput(read_upload(file, MAX_IMAGE_BYTES), threshold)
    elif file is not None and document_id is None:
        value = DocumentInput(locale, None, file.filename or "", read_upload(file, MAX_BYTES), ask)
    elif file is None and document_id is not None:
        if studio.rag.repository.get(owner, document_id.hex) is None:
            raise HTTPException(404, "document_not_found")
        value = DocumentInput(locale, document_id, question=ask)
    else:
        raise HTTPException(422, "choose_one_document")
    try:
        return studio.start(owner, workflow, value)
    except WorkflowError as error:
        raise HTTPException(429, str(error)) from None


def read_upload(file, limit):
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, "request_too_large")
    return data


@router.get("/executions")
def history(studio: Service, owner: WorkspaceId, limit: Annotated[int, Query(ge=1, le=50)] = 20) -> list[Execution]:
    return studio.repository.list(owner, limit)


@router.get("/executions/{identifier}")
def status(identifier: UUID, studio: Service, owner: WorkspaceId) -> Execution:
    execution = studio.repository.get(owner, identifier)
    if execution is None:
        raise HTTPException(404, "execution_not_found")
    return execution


@router.get("/executions/{identifier}/result")
def results(identifier: UUID, studio: Service, owner: WorkspaceId) -> ExecutionResult:
    item = studio.result(owner, identifier)
    if item is None:
        raise HTTPException(404, "execution_not_found")
    return ExecutionResult(execution=item[0], result=item[1])


@router.post("/executions/{identifier}/cancel", status_code=202)
def cancel(identifier: UUID, studio: Service, owner: WorkspaceId) -> Execution:
    execution = studio.cancel(owner, identifier)
    if execution is None:
        raise HTTPException(404, "execution_not_found")
    return execution
