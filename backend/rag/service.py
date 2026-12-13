import logging
from functools import cached_property
from threading import RLock

from backend.rag.documents import DocumentError, chunks_from_upload, validate_upload
from backend.rag.gemini import GeminiRag, RagProviderError, question_language
from backend.rag.repository import DocumentRepository
from backend.rag.vectors import VectorIndex
from backend.schemas.rag import Answer, AskRequest, Source

log = logging.getLogger(__name__)
TOP_K = 6
MIN_SIMILARITY = 0.25


class DocumentNotReady(Exception):
    pass


def abstain(question: str) -> Answer:
    message = {
        "Korean": "업로드한 문서에서 답변을 뒷받침할 근거를 찾을 수 없습니다.",
        "Russian": "По загруженным документам ответ определить нельзя.",
        "English": "The uploaded documents do not provide enough evidence to answer this question.",
    }[question_language(question)]
    return Answer(supported=False, answer=message, sources=[])


class RagService:
    def __init__(self, root, model):
        self.root = root
        self.repository = DocumentRepository(root)
        self.provider = GeminiRag(model)
        self.lock = RLock()

    @cached_property
    def vectors(self):
        return VectorIndex(self.root)

    def upload(self, workspace, name, data):
        validate_upload(name, data)
        return self.repository.create_document(workspace, name, data)

    def process(self, workspace, identifier):
        with self.lock:
            row = self.repository.claim(workspace, identifier)
        if row is None:
            return
        try:
            chunks = chunks_from_upload(row["name"], row["data"])
            vectors = self.provider.embed_documents([chunk.page_content for chunk in chunks])
            with self.lock:
                doc = self.repository.get(workspace, identifier)
                if doc and doc.status == "processing":
                    self.vectors.add(workspace, identifier, row["name"], chunks, vectors)
                    self.repository.update(workspace, identifier, "ready", chunks=len(chunks))
        except (DocumentError, RagProviderError) as error:
            self.fail(workspace, identifier, str(error))
        except Exception:
            log.warning("RAG ingestion failed in storage or indexing")
            self.fail(workspace, identifier, "index_error")

    def fail(self, workspace, identifier, code):
        with self.lock:
            doc = self.repository.get(workspace, identifier)
            if doc and doc.status == "processing":
                self.repository.update(workspace, identifier, "failed", error=code)

    def ready(self, workspace, identifier):
        doc = self.repository.get(workspace, identifier)
        return doc is not None and doc.status == "ready"

    def source(self, workspace: str, identifier: str) -> Source | None:
        with self.lock:
            source = self.vectors.get(workspace, identifier)
            return source if source and self.ready(workspace, source.document_id) else None

    def delete(self, workspace, identifier):
        with self.lock:
            if not self.repository.get(workspace, identifier):
                return False
            self.repository.update(workspace, identifier, "deleting")
            self.vectors.delete(workspace, identifier)
            self.repository.remove(workspace, identifier)
            return True

    def ask(self, workspace: str, request: AskRequest) -> Answer:
        fallback = abstain(request.question)
        ids = self.ready_document_ids(workspace, request.document_ids)
        if not ids:
            return fallback
        query = self.question_query(request)
        sources = self.search(workspace, query, ids)
        return self.answer_from_sources(workspace, request.question, query, sources, fallback)

    def question_query(self, request: AskRequest) -> str:
        if request.previous_questions:
            return self.provider.rewrite(request.question, request.previous_questions)
        return request.question

    def answer_from_sources(self, workspace, question, query, sources, fallback):
        if not sources:
            return fallback
        generated = self.provider.answer(question, query, list(sources.values()))
        if not generated.supported or not generated.answer.strip():
            return fallback
        cited = self.verify_citations(workspace, sources, generated.citations)
        if not cited:
            return fallback
        return Answer(supported=True, answer=generated.answer.strip(), sources=cited)

    def ready_document_ids(self, workspace, document_ids):
        ready = {doc.id for doc in self.repository.list(workspace) if doc.status == "ready"}
        ids = ready if document_ids is None else {identifier.hex for identifier in document_ids}
        if not ids <= ready:
            raise DocumentNotReady
        return ids

    def search(self, workspace, query, ids):
        if not ids:
            return {}
        embedding = self.provider.embed_query(query)
        with self.lock:
            active = sorted(identifier for identifier in ids if self.ready(workspace, identifier))
            if not active:
                return {}
            matches = self.vectors.search(workspace, active, embedding, TOP_K)
        return {item.source.id: item.source for item in matches if item.similarity >= MIN_SIMILARITY}

    def verify_citations(self, workspace, sources, citations):
        cited = {}
        with self.lock:
            for citation in citations:
                source = sources.get(citation.source_id)
                quote = " ".join(citation.quote.split())
                if not source or len(quote) < 4 or quote not in " ".join(source.snippet.split()):
                    return []
                if not self.ready(workspace, source.document_id):
                    return []
                # Preserve multiple verified passages even when they cite the same chunk.
                cited[(source.id, quote)] = source.model_copy(update={"snippet": quote})
        return list(cited.values())
