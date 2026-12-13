import re
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Path, Request, Response, UploadFile
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from backend.core.request_limits import bounded_request
from backend.rag.documents import MAX_BYTES, DocumentError
from backend.rag.gemini import RagProviderError
from backend.rag.service import DocumentNotReady, RagService
from backend.schemas.rag import Answer, AskRequest, DocumentRecord, Source, Workspace


class BoundedRagRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        limit = MAX_BYTES + 64 * 1024 if self.path.endswith("/documents") else 24 * 1024

        async def limited(request: Request):
            if request.method == "POST":
                request = await bounded_request(request, limit, "request_too_large")
            return await handle(request)

        return limited


router = APIRouter(prefix="/api/rag", tags=["Document Q&A"], route_class=BoundedRagRoute)
bearer = HTTPBearer(auto_error=False)


def service(request: Request) -> RagService:
    return request.app.state.rag


Service = Annotated[RagService, Depends(service)]


def workspace(
    rag: Service, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]
) -> str:
    if credentials and re.fullmatch(r"[A-Za-z0-9_-]{43}", credentials.credentials):
        identifier = rag.repository.find_workspace(credentials.credentials)
        if identifier:
            return identifier
    raise HTTPException(401, "invalid_workspace", headers={"WWW-Authenticate": "Bearer"})


WorkspaceId = Annotated[str, Depends(workspace)]


@router.post("/workspaces", status_code=201)
def create_workspace(rag: Service) -> Workspace:
    return Workspace(token=rag.repository.create_workspace())


@router.post("/documents", status_code=202)
def upload_document(
    rag: Service, owner: WorkspaceId, background: BackgroundTasks, file: Annotated[UploadFile, File()],
) -> DocumentRecord:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "document_too_large")
    try:
        document = rag.upload(owner, file.filename or "", data)
    except DocumentError as error:
        raise HTTPException(415 if str(error) == "unsupported_format" else 422, str(error)) from None
    except FileExistsError:
        raise HTTPException(409, "duplicate_document") from None
    except OverflowError:
        raise HTTPException(409, "document_limit") from None
    background.add_task(rag.process, owner, document.id)
    return document


@router.get("/documents")
def list_documents(rag: Service, owner: WorkspaceId) -> list[DocumentRecord]:
    return rag.repository.list(owner)


@router.get("/documents/{document_id}")
def document_status(document_id: UUID, rag: Service, owner: WorkspaceId) -> DocumentRecord:
    result = rag.repository.get(owner, document_id.hex)
    if not result:
        raise HTTPException(404, "document_not_found")
    return result


@router.post("/ask")
def ask(question: AskRequest, rag: Service, owner: WorkspaceId) -> Answer:
    try:
        return rag.ask(owner, question)
    except DocumentNotReady:
        raise HTTPException(409, "document_not_ready") from None
    except RagProviderError as error:
        raise HTTPException(503, str(error)) from None
    except Exception:
        raise HTTPException(503, "index_error") from None


@router.get("/sources/{source_id}")
def get_source(
    source_id: Annotated[str, Path(pattern=r"^[a-f0-9]{32}-[0-9]{1,3}$")], rag: Service, owner: WorkspaceId,
) -> Source:
    try:
        source = rag.source(owner, source_id)
    except Exception:
        raise HTTPException(503, "index_error") from None
    if source is None:
        raise HTTPException(404, "source_not_found")
    return source


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: UUID, rag: Service, owner: WorkspaceId) -> Response:
    try:
        removed = rag.delete(owner, document_id.hex)
    except Exception:
        raise HTTPException(503, "delete_incomplete") from None
    if not removed:
        raise HTTPException(404, "document_not_found")
    return Response(status_code=204)
