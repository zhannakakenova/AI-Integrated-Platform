from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from backend.schemas.rag import Source


@dataclass(frozen=True)
class Match:
    source: Source
    similarity: float


class VectorIndex:
    def __init__(self, root: Path):
        import chromadb

        client = chromadb.PersistentClient(path=str(root / "chroma"))
        self.collection = client.get_or_create_collection(
            "rag_gemini_001_768_v1", embedding_function=None, configuration={"hnsw": {"space": "cosine"}},
        )

    def add(self, workspace: str, identifier: str, name: str, chunks: list[Document], vectors: list[list[float]]):
        self.collection.upsert(
            ids=[f"{identifier}-{index}" for index in range(len(chunks))],
            embeddings=vectors,
            documents=[chunk.page_content for chunk in chunks],
            metadatas=[{"workspace": workspace, "document_id": identifier, "name": name,
                        "page": chunk.metadata.get("page", 0)} for chunk in chunks],
        )

    @staticmethod
    def filter(workspace: str, ids: list[str]) -> dict:
        return {"$and": [{"workspace": workspace}, {"document_id": {"$in": ids}}]}

    @staticmethod
    def source(identifier, metadata, text) -> Source:
        return Source(
            id=identifier, document_id=metadata["document_id"], document_name=metadata["name"],
            page=metadata["page"] or None, snippet=text,
        )

    def search(self, workspace: str, ids: list[str], query: list[float], limit: int) -> list[Match]:
        result = self.collection.query(
            query_embeddings=[query], where=self.filter(workspace, ids), n_results=limit,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Match(self.source(identifier, metadata, text), 1.0 - distance)
            for identifier, metadata, text, distance in zip(
                result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0],
            )
        ]

    def get(self, workspace: str, identifier: str) -> Source | None:
        rows = self.collection.get(ids=[identifier], where={"workspace": workspace}, include=["documents", "metadatas"])
        if not rows["ids"]:
            return None
        return self.source(identifier, rows["metadatas"][0], rows["documents"][0])

    def delete(self, workspace: str, identifier: str):
        self.collection.delete(where=self.filter(workspace, [identifier]))
