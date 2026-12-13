import asyncio
import logging
import sqlite3
from collections.abc import Callable

from backend.repositories.comments import CommentRepository
from backend.services.reply_agent import ReplyError

log = logging.getLogger(__name__)
ReplyGenerator = Callable[[str, str, str], str]


async def run_comment_worker(
    repository: CommentRepository,
    generate: ReplyGenerator,
    model_name: str,
    stopped: asyncio.Event,
) -> None:
    while not stopped.is_set():
        try:
            claimed = await asyncio.to_thread(repository.claim_next)
            if claimed is not None:
                comment, settings, attempt = claimed
                try:
                    reply = (await asyncio.to_thread(generate, comment.content, settings.guidance, model_name)).strip()
                    if not reply:
                        raise ReplyError("empty_reply")
                except ReplyError as error:
                    log.warning(
                        "Comment draft failed code=%s attempt=%d http_status=%s reason=%s",
                        error.code, attempt, error.http_status or "-", error.reason or "-",
                    )
                    await asyncio.to_thread(repository.finish, comment.comment_id, attempt, error_code=error.code)
                except Exception:
                    log.warning("Comment draft generation failed")
                    await asyncio.to_thread(
                        repository.finish, comment.comment_id, attempt, error_code="generation_error"
                    )
                else:
                    await asyncio.to_thread(repository.finish, comment.comment_id, attempt, reply=reply)
                continue
        except sqlite3.Error:
            log.error("SQLite operation in the comment worker failed")

        try:
            await asyncio.wait_for(stopped.wait(), timeout=0.35)
        except TimeoutError:
            pass
