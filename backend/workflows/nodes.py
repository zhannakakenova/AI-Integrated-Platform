from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
from typing import Callable
from uuid import UUID

from PIL import Image

from backend.rag.documents import DocumentError
from backend.rag.gemini import RagProviderError
from backend.rag.service import DocumentNotReady, RagService
from backend.schemas.rag import Answer, AskRequest, Source
from backend.schemas.vision import ObjectDetection
from backend.vision import images, inference
from backend.vision.models import ModelUnavailable
from backend.workflows.engine import NodeType, Registry, Skipped, WorkflowError
from backend.workflows.schema import (
    AnimalCrop, DocumentAnswerReport, Locale, Node, SummaryReport, SummarySection, VisionReport, Workflow,
)

MAX_CROPS = 12


@dataclass(frozen=True)
class ImageInput:
    data: bytes
    threshold: float


@dataclass(frozen=True)
class DocumentInput:
    locale: Locale
    identifier: UUID | None
    name: str = ""
    data: bytes = b""
    question: AskRequest | None = None


@dataclass(frozen=True)
class DocumentSelection:
    locale: Locale
    identifier: UUID
    question: AskRequest | None = None


@dataclass(frozen=True)
class Evidence:
    locale: Locale
    sources: dict[str, Source]


@dataclass(frozen=True)
class QuestionEvidence:
    selection: DocumentSelection
    question: str
    query: str
    sources: dict[str, Source]


@dataclass(frozen=True)
class ImageForDetection:
    image: Image.Image
    threshold: float


@dataclass(frozen=True)
class DetectedImage:
    image: Image.Image
    detection: ObjectDetection


@dataclass(frozen=True)
class Context:
    owner: str
    rag: RagService
    vision_dir: Path
    checkpoint: Callable[[], None]


def decode(value, _context, _node):
    try:
        return ImageForDetection(images.decode_image(value.data), value.threshold)
    except images.ImageUploadError as error:
        raise WorkflowError(str(error)) from None


def detect(value, context, node):
    try:
        detection = inference.detect(value.image, context.vision_dir, node.config.get("threshold", value.threshold))
    except ModelUnavailable:
        raise WorkflowError("model_unavailable") from None
    return DetectedImage(value.image, detection)


def classify_crops(value, context, _node):
    candidates = []
    width, height = value.image.size
    for index, detection in enumerate(value.detection.detections):
        if detection.label not in {"cat", "dog"}:
            continue
        left, top, right, bottom = detection.bbox_xyxy
        box = (max(0, floor(left)), max(0, floor(top)), min(width, ceil(right)), min(height, ceil(bottom)))
        if box[2] - box[0] >= 2 and box[3] - box[1] >= 2:
            candidates.append((index, box, detection.confidence))
    candidates.sort(key=lambda candidate: candidate[2], reverse=True)
    animals = []
    for index, box, _ in candidates[:MAX_CROPS]:
        context.checkpoint()
        try:
            classification = inference.classify(value.image.crop(box), context.vision_dir)
        except ModelUnavailable:
            raise WorkflowError("model_unavailable") from None
        animals.append(AnimalCrop(detection_index=index, bbox_xyxy=box, classification=classification))
    result = VisionReport(detection=value.detection, animals=animals, crops_limited=len(candidates) > MAX_CROPS)
    return result if animals else Skipped(result, "no_valid_animal_crops")


def vision_results(value, _context, _node):
    return value


def prepare_document(value, context, _node):
    rag = context.rag
    if value.identifier:
        record = rag.repository.get(context.owner, value.identifier.hex)
    else:
        try:
            record = rag.upload(context.owner, value.name, value.data)
        except FileExistsError:
            record = rag.repository.find_by_content(context.owner, value.data)
        except (DocumentError, OverflowError) as error:
            raise WorkflowError(str(error)) from None
        if record and record.status == "pending":
            rag.process(context.owner, record.id)
            record = rag.repository.get(context.owner, record.id)
    if not record:
        raise WorkflowError("document_not_found")
    if record.status != "ready":
        raise WorkflowError(record.error or "document_not_ready")
    return DocumentSelection(value.locale, UUID(record.id), value.question)


def retrieve(value, context, _node):
    rag = context.rag
    query = "Purpose and overview of the document, key points, important facts, and conclusions."
    if value.locale == "ko":
        query = "문서의 목적과 개요, 핵심 내용, 주요 사실 및 결론을 설명하는 부분."
    try:
        ids = rag.ready_document_ids(context.owner, [value.identifier])
        evidence = Evidence(value.locale, rag.search(context.owner, query, ids))
    except DocumentNotReady:
        raise WorkflowError("document_not_ready") from None
    except RagProviderError as error:
        raise WorkflowError(str(error)) from None
    return evidence if evidence.sources else Skipped(evidence, "insufficient_evidence")


def gemini_summary(value, context, _node):
    if not value.sources:
        return Skipped(SummaryReport(supported=False), "insufficient_evidence")
    rag = context.rag
    try:
        generated = rag.provider.summarize(list(value.sources.values()), value.locale)
    except RagProviderError as error:
        raise WorkflowError(str(error)) from None
    sections = {}
    for key in ("overview", "key_points", "important_facts", "conclusions"):
        section = getattr(generated, key)
        if section and section.text.strip():
            sources = rag.verify_citations(context.owner, value.sources, section.citations)
            if sources:
                sections[key] = SummarySection(text=section.text.strip(), sources=sources)
    summary = SummaryReport(supported=bool(sections), **sections)
    return summary if sections else Skipped(summary, "insufficient_evidence")


def document_results(value, _context, _node):
    return value


def retrieve_for_question(selection, context, _node):
    request = selection.question
    if request is None:
        raise WorkflowError("invalid_question")
    rag = context.rag
    try:
        ids = rag.ready_document_ids(context.owner, [selection.identifier])
        query = rag.question_query(request)
        evidence = QuestionEvidence(selection, request.question, query, rag.search(context.owner, query, ids))
    except DocumentNotReady:
        raise WorkflowError("document_not_ready") from None
    except RagProviderError as error:
        raise WorkflowError(str(error)) from None
    return evidence


def gemini_answer(evidence, context, _node):
    message = ("제공된 문서에서 해당 정보를 확인할 수 없습니다." if evidence.selection.locale == "ko"
               else "The provided document does not contain enough information to answer this question.")
    fallback = Answer(supported=False, answer=message, sources=[])
    try:
        result = context.rag.answer_from_sources(
            context.owner, evidence.question, evidence.query, evidence.sources, fallback,
        )
    except RagProviderError as error:
        raise WorkflowError(str(error)) from None
    report = DocumentAnswerReport(document_id=evidence.selection.identifier, **result.model_dump())
    return report if evidence.sources else Skipped(report, "insufficient_evidence")


def answer_sources(value, _context, _node):
    return value


def template(identifier, name, steps):
    nodes = []
    for kind, label in steps:
        nodes.append(Node(id=kind, type=kind, name=label, depends_on=nodes[-1].id if nodes else None))
    return Workflow(id=identifier, name=name, nodes=nodes)


TEMPLATES = {
    item.id: item for item in (
        template("smart-vision", "Smart Vision Analysis", [
            ("image_upload", "Image Upload"), ("yolo_detection", "YOLO Detection"),
            ("cnn_crops", "CNN Classification"), ("vision_results", "Results"),
        ]),
        template("smart-document", "Smart Document Assistant", [
            ("document_input", "Document Upload or Selection"), ("rag_retrieval", "RAG Retrieval"),
            ("gemini_summary", "Gemini"), ("document_results", "Structured Summary"),
        ]),
    )
}
STARTS = {"image_upload", "document_input"}
ASK_TEMPLATE = template("smart-document-ask", "Ask Document", [
    ("document_input", "Document Selection"), ("question_retrieval", "RAG Retrieval"),
    ("gemini_answer", "Gemini Answer"), ("answer_sources", "Sources"),
])
FINISHES = {"vision_results", "document_results", "answer_sources"}

registry = Registry()
for kind, record in {
    "image_upload": NodeType(ImageInput, ImageForDetection, decode),
    "yolo_detection": NodeType(ImageForDetection, DetectedImage, detect, frozenset({"threshold"})),
    "cnn_crops": NodeType(DetectedImage, VisionReport, classify_crops),
    "vision_results": NodeType(VisionReport, VisionReport, vision_results),
    "document_input": NodeType(DocumentInput, DocumentSelection, prepare_document),
    "rag_retrieval": NodeType(DocumentSelection, Evidence, retrieve),
    "gemini_summary": NodeType(Evidence, SummaryReport, gemini_summary),
    "document_results": NodeType(SummaryReport, SummaryReport, document_results),
    "question_retrieval": NodeType(DocumentSelection, QuestionEvidence, retrieve_for_question),
    "gemini_answer": NodeType(QuestionEvidence, DocumentAnswerReport, gemini_answer),
    "answer_sources": NodeType(DocumentAnswerReport, DocumentAnswerReport, answer_sources),
}.items():
    registry.register(kind, record)
