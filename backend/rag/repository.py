import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from uuid import uuid4

from backend.schemas.rag import DocumentRecord

MAX_DOCUMENTS = 20


def digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


class DocumentRepository:
    def __init__(self, root: Path):
        self.path = root / "documents.sqlite3"

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS workspaces (id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, workspace TEXT NOT NULL, name TEXT NOT NULL,
                    checksum TEXT NOT NULL, data BLOB NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, chunks INTEGER NOT NULL DEFAULT 0, error TEXT,
                    UNIQUE(workspace, checksum)
                );
            """)
            db.execute("""
                UPDATE documents SET status = 'failed', error = 'interrupted'
                WHERE status IN ('pending', 'processing')
            """)

    def create_workspace(self) -> str:
        token = token_urlsafe(32)
        with self.connect() as db:
            db.execute("INSERT INTO workspaces VALUES (?)", (digest(token),))
        return token

    def find_workspace(self, token: str) -> str | None:
        workspace = digest(token)
        with self.connect() as db:
            return workspace if db.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace,)).fetchone() else None

    def create_document(self, workspace: str, name: str, data: bytes) -> DocumentRecord:
        identifier = uuid4().hex
        checksum = sha256(data).hexdigest()
        created = datetime.now(UTC).isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM documents WHERE workspace = ? AND checksum = ?", (workspace, checksum)).fetchone():
                raise FileExistsError("duplicate_document")
            if db.execute("SELECT COUNT(*) FROM documents WHERE workspace = ?", (workspace,)).fetchone()[0] >= MAX_DOCUMENTS:
                raise OverflowError("document_limit")
            db.execute("""
                INSERT INTO documents (id, workspace, name, checksum, data, status, created_at)
                VALUES (?, ?, ?, ?, ?, 'pending', ?)
            """, (identifier, workspace, name, checksum, data, created))
        return DocumentRecord(id=identifier, name=name, status="pending", created_at=created, chunks=0, error=None)

    def list(self, workspace: str) -> list[DocumentRecord]:
        with self.connect() as db:
            rows = db.execute("""
                SELECT id, name, status, created_at, chunks, error FROM documents
                WHERE workspace = ? ORDER BY created_at DESC
            """, (workspace,)).fetchall()
        return [DocumentRecord(**dict(row)) for row in rows]

    def get(self, workspace: str, document: str) -> DocumentRecord | None:
        with self.connect() as db:
            row = db.execute("""
                SELECT id, name, status, created_at, chunks, error FROM documents WHERE workspace = ? AND id = ?
            """, (workspace, document)).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def find_by_content(self, workspace: str, data: bytes) -> DocumentRecord | None:
        with self.connect() as db:
            row = db.execute("""
                SELECT id, name, status, created_at, chunks, error FROM documents
                WHERE workspace = ? AND checksum = ?
            """, (workspace, sha256(data).hexdigest())).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def claim(self, workspace: str, document: str):
        with self.connect() as db:
            return db.execute("""
                UPDATE documents SET status = 'processing' WHERE workspace = ? AND id = ? AND status = 'pending'
                RETURNING name, data
            """, (workspace, document)).fetchone()

    def update(self, workspace: str, document: str, status: str, *, chunks: int = 0, error: str | None = None):
        with self.connect() as db:
            db.execute("""
                UPDATE documents SET status = ?, chunks = ?, error = ? WHERE workspace = ? AND id = ?
            """, (status, chunks, error, workspace, document))

    def remove(self, workspace: str, document: str):
        with self.connect() as db:
            db.execute("DELETE FROM documents WHERE workspace = ? AND id = ?", (workspace, document))
