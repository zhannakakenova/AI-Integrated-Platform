import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from backend.schemas.comments import (
    CommentPage,
    CommentRecord,
    CommentStatus,
    IncomingComment,
    ReplyErrorCode,
    ReplySettings,
    SettingsPatch,
)

STATUSES: tuple[CommentStatus, ...] = ("pending", "processing", "completed", "failed")
PROCESSING_TIMEOUT = timedelta(minutes=5)


class CommentRepository:
    def __init__(self, path: Path):
        self.path = path

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS comments (
                    comment_id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    content TEXT NOT NULL,
                    platform TEXT,
                    created_at TEXT,
                    received_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
                    reply TEXT,
                    error_code TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS comments_received ON comments (received_at, comment_id);
                CREATE INDEX IF NOT EXISTS comments_queue ON comments (status, received_at, comment_id);
                CREATE TABLE IF NOT EXISTS reply_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
                    guidance TEXT NOT NULL
                );
            """)
            defaults = ReplySettings()
            db.execute(
                "INSERT OR IGNORE INTO reply_settings VALUES (1, ?, ?)",
                (defaults.enabled, defaults.guidance),
            )

    def add(self, comment: IncomingComment) -> tuple[CommentStatus, bool]:
        values = comment.model_dump(mode="json")
        values["received_at"] = datetime.now(UTC).isoformat()
        with closing(self.connect()) as db, db:
            inserted = db.execute("""
                INSERT INTO comments (comment_id, post_id, author, content, platform, created_at, received_at, status)
                VALUES (:comment_id, :post_id, :author, :content, :platform, :created_at, :received_at, 'pending')
                ON CONFLICT(comment_id) DO NOTHING
            """, values).rowcount
            row = db.execute(
                "SELECT status FROM comments WHERE comment_id = ?", (comment.comment_id,)
            ).fetchone()
        return row["status"], not bool(inserted)

    def get(self, comment_id: str) -> CommentRecord | None:
        with closing(self.connect()) as db:
            row = db.execute("SELECT * FROM comments WHERE comment_id = ?", (comment_id,)).fetchone()
        return CommentRecord.model_validate(dict(row)) if row else None

    def list(self, limit: int, offset: int) -> CommentPage:
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            counts = dict.fromkeys(STATUSES, 0)
            for row in db.execute("SELECT status, COUNT(*) AS total FROM comments GROUP BY status"):
                counts[row["status"]] = row["total"]
            rows = db.execute("""
                SELECT * FROM comments ORDER BY received_at DESC, comment_id DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return CommentPage(
            items=[CommentRecord.model_validate(dict(row)) for row in rows],
            total=sum(counts.values()),
            counts=counts,
        )

    def get_settings(self) -> ReplySettings:
        with closing(self.connect()) as db:
            row = db.execute("SELECT enabled, guidance FROM reply_settings WHERE id = 1").fetchone()
        return ReplySettings.model_validate(dict(row))

    def update_settings(self, patch: SettingsPatch) -> ReplySettings:
        with closing(self.connect()) as db, db:
            row = db.execute("""
                UPDATE reply_settings
                SET enabled = COALESCE(?, enabled), guidance = COALESCE(?, guidance)
                WHERE id = 1 RETURNING enabled, guidance
            """, (patch.enabled, patch.guidance)).fetchone()
        return ReplySettings.model_validate(dict(row))

    def retry(self, comment_id: str) -> Literal["queued", "conflict", "missing"]:
        with closing(self.connect()) as db, db:
            updated = db.execute("""
                UPDATE comments SET status = 'pending', error_code = NULL, started_at = NULL, finished_at = NULL
                WHERE comment_id = ? AND status = 'failed'
            """, (comment_id,)).rowcount
            if updated:
                return "queued"
            row = db.execute("SELECT 1 FROM comments WHERE comment_id = ?", (comment_id,)).fetchone()
        return "conflict" if row else "missing"

    def claim_next(self) -> tuple[CommentRecord, ReplySettings, int] | None:
        now = datetime.now(UTC)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                UPDATE comments SET status = 'failed', error_code = 'interrupted', finished_at = ?
                WHERE status = 'processing' AND started_at < ?
            """, (now.isoformat(), (now - PROCESSING_TIMEOUT).isoformat()))
            settings = ReplySettings.model_validate(
                dict(db.execute("SELECT enabled, guidance FROM reply_settings WHERE id = 1").fetchone())
            )
            if not settings.enabled:
                return None
            row = db.execute("""
                UPDATE comments SET status = 'processing', started_at = ?, attempts = attempts + 1
                WHERE comment_id = (
                    SELECT comment_id FROM comments WHERE status = 'pending'
                    ORDER BY received_at, comment_id LIMIT 1
                ) RETURNING *
            """, (now.isoformat(),)).fetchone()
        if row is None:
            return None
        return CommentRecord.model_validate(dict(row)), settings, row["attempts"]

    def finish(
        self, comment_id: str, attempt: int, *, reply: str | None = None, error_code: ReplyErrorCode | None = None
    ) -> None:
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE comments SET status = ?, reply = ?, error_code = ?, finished_at = ?
                WHERE comment_id = ? AND attempts = ? AND status = 'processing'
            """, ("failed" if error_code else "completed", reply, error_code,
                  datetime.now(UTC).isoformat(), comment_id, attempt))
