import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from backend.workflows.schema import Execution, Step, Workflow

HISTORY_DAYS = 14
HISTORY_LIMIT = 1000


def now():
    return datetime.now(UTC).isoformat()


def cutoff_date():
    return (datetime.now(UTC) - timedelta(days=HISTORY_DAYS)).isoformat()


class WorkflowRepository:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            yield db

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS executions (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, created TEXT NOT NULL,
                    status TEXT NOT NULL, definition TEXT NOT NULL, record TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS workflow_owner_history ON executions(owner, created DESC);
            """)
            for (record,) in db.execute("SELECT record FROM executions WHERE status IN ('pending','running')"):
                interrupted = Execution.model_validate_json(record)
                interrupted.status = "failed"
                interrupted.error = "interrupted"
                interrupted.finished_at = now()
                for step in interrupted.steps:
                    if step.status in {"pending", "running"}:
                        step.status = "skipped" if step.status == "pending" else "failed"
                        step.error = "interrupted"
                self._write(db, interrupted)
            self.prune(db)

    @staticmethod
    def prune(db):
        db.execute("DELETE FROM executions WHERE created < ? AND status IN ('completed','failed','skipped')",
                   (cutoff_date(),))
        db.execute("""
            DELETE FROM executions WHERE id IN (
                SELECT id FROM executions WHERE status IN ('completed','failed','skipped')
                ORDER BY created DESC LIMIT -1 OFFSET ?
            )
        """, (HISTORY_LIMIT,))

    def create(self, owner, workflow: Workflow, ordered):
        item = Execution(id=uuid4(), workflow_id=workflow.id, workflow_name=workflow.name, created_at=now(),
                         steps=[Step(id=node.id, type=node.type, name=node.name) for node in ordered])
        with self.connect() as db:
            self.prune(db)
            db.execute("INSERT INTO executions VALUES (?,?,?,?,?,?)",
                       (item.id.hex, owner, item.created_at, item.status, workflow.model_dump_json(), item.model_dump_json()))
        return item

    @staticmethod
    def _write(db, item):
        db.execute("UPDATE executions SET status=?, record=? WHERE id=?",
                   (item.status, item.model_dump_json(), item.id.hex))

    def save(self, item):
        with self.connect() as db:
            self._write(db, item)

    def get(self, owner, execution_id):
        with self.connect() as db:
            row = db.execute("SELECT record FROM executions WHERE owner=? AND id=? AND created>=?",
                             (owner, execution_id.hex, cutoff_date())).fetchone()
        return Execution.model_validate_json(row[0]) if row else None

    def list(self, owner, limit):
        with self.connect() as db:
            rows = db.execute("""
                SELECT record FROM executions WHERE owner=? AND created>=? ORDER BY created DESC LIMIT ?
            """, (owner, cutoff_date(), limit)).fetchall()
        return [Execution.model_validate_json(row[0]) for row in rows]
