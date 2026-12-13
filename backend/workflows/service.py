import logging
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import monotonic

from backend.workflows.engine import WorkflowError
from backend.workflows.nodes import Context, DocumentInput, FINISHES, STARTS, registry
from backend.workflows.repository import WorkflowRepository, now
from backend.workflows.schema import DocumentAnswerReport, SummaryReport
from backend.vision.images import MAX_IMAGE_BYTES

log = logging.getLogger(__name__)
MAX_JOBS = 4
MAX_SECONDS = 180
RESULT_TTL = 15 * 60
MAX_RESULT_BYTES = 3 * MAX_IMAGE_BYTES


class WorkflowService:
    def __init__(self, path, rag, vision_dir):
        self.repository = WorkflowRepository(path)
        self.rag = rag
        self.vision_dir = vision_dir
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ai-workflow")
        self.lock = Lock()
        self.active = {}
        self.results = OrderedDict()
        self.result_bytes = 0

    def close(self):
        with self.lock:
            for _, event in self.active.values():
                event.set()
        self.pool.shutdown(wait=True)

    def start(self, owner, workflow, value):
        order = registry.validate(workflow, STARTS, FINISHES)
        with self.lock:
            if len(self.active) >= MAX_JOBS or any(job[0] == owner for job in self.active.values()):
                raise WorkflowError("workflow_busy")
            execution = self.repository.create(owner, workflow, order)
            event = Event()
            self.active[execution.id] = owner, event
            initial = execution.model_copy(deep=True)
            self.pool.submit(self.run, execution, order, value, owner, event)
        return initial

    def run(self, execution, order, value, owner, event):
        began = monotonic()

        def checkpoint():
            if event.is_set():
                raise WorkflowError("cancelled")
            if monotonic() - began >= MAX_SECONDS:
                raise WorkflowError("workflow_timeout")

        step_indices = {step.id: index for index, step in enumerate(execution.steps)}

        def save_step(step):
            execution.steps[step_indices[step.id]] = step
            self.repository.save(execution)

        try:
            checkpoint()
            execution.status = "running"
            execution.started_at = now()
            self.repository.save(execution)
            context = Context(owner, self.rag, self.vision_dir, checkpoint)
            result = registry.execute(order, value, context, checkpoint, save_step)
            result_size = len(result.model_dump_json().encode())
            with self.lock:
                checkpoint()
                self.prune_results(result_size)
                if result_size <= MAX_RESULT_BYTES:
                    document_id = value.identifier if isinstance(value, DocumentInput) else None
                    self.results[execution.id] = (monotonic(), result_size, result, document_id)
                    self.result_bytes += result_size
                self.finish(execution, began, "completed")
        except Exception as error:
            if not isinstance(error, WorkflowError):
                log.warning("Workflow execution failed (%s)", type(error).__name__)
            code = str(error) if isinstance(error, WorkflowError) else "workflow_failed"
            execution.error = code
            for step in execution.steps:
                if step.status == "pending":
                    step.status = "skipped"
                    step.note = code
            with self.lock:
                self.finish(execution, began, "skipped" if code == "cancelled" else "failed")

    def finish(self, execution, began, status):
        execution.status = status
        execution.finished_at = now()
        execution.duration_ms = round((monotonic() - began) * 1000)
        try:
            self.repository.save(execution)
        finally:
            self.active.pop(execution.id, None)

    def prune_results(self, incoming=0):
        while self.results:
            stamp, size, _, _ = next(iter(self.results.values()))
            if monotonic() - stamp < RESULT_TTL and self.result_bytes + incoming <= MAX_RESULT_BYTES and len(self.results) < 32:
                break
            self.results.popitem(last=False)
            self.result_bytes -= size

    def result(self, owner, identifier):
        execution = self.repository.get(owner, identifier)
        if execution is None:
            return None
        with self.lock:
            self.prune_results()
            entry = self.results.get(identifier)
        result = entry[2] if execution.status == "completed" and entry else None
        if isinstance(result, DocumentAnswerReport) and not self.rag.ready(owner, result.document_id.hex):
            result = None
        if isinstance(result, SummaryReport):
            source_ids = {source.document_id for section in (
                result.overview, result.key_points, result.important_facts, result.conclusions,
            ) if section for source in section.sources}
            if entry[3]:
                source_ids.add(entry[3].hex)
            if any(not self.rag.ready(owner, document_id) for document_id in source_ids):
                result = None
        return execution, result

    def cancel(self, owner, identifier):
        with self.lock:
            item = self.active.get(identifier)
            execution = self.repository.get(owner, identifier)
            if execution is None:
                return None
            if item and item[0] == owner and execution.status in {"pending", "running"}:
                item[1].set()
            return execution
