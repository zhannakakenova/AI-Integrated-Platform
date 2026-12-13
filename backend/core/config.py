import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAG_DIR = ROOT / ".data" / "rag"


@dataclass(frozen=True)
class Config:
    database_path: Path
    gemini_model: str = "gemini-3.5-flash-lite"
    api_token: str = ""
    analytics_dir: Path = ROOT / ".data" / "analytics"
    vision_dir: Path = ROOT / ".data" / "vision"
    rag_dir: Path | None = None

    @classmethod
    def from_environment(cls) -> "Config":
        load_dotenv(ROOT / ".env")
        return cls(
            database_path=Path(os.getenv("DATABASE_PATH") or ROOT / ".data" / "comments.sqlite3"),
            gemini_model=(os.getenv("GEMINI_MODEL") or "").strip() or cls.gemini_model,
            api_token=os.getenv("COMMENT_API_TOKEN", "").strip(),
            analytics_dir=Path(os.getenv("ANALYTICS_DIR") or cls.analytics_dir),
            vision_dir=Path(os.getenv("VISION_MODEL_DIR") or cls.vision_dir).resolve(),
            rag_dir=Path(os.getenv("RAG_DATA_DIR") or DEFAULT_RAG_DIR).resolve(),
        )


def gemini_api_key() -> str:
    return (os.getenv("GOOGLE_API_KEY") or "").strip() or (os.getenv("GEMINI_API_KEY") or "").strip()
