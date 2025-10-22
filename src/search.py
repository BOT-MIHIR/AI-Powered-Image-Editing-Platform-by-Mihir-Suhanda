"""Semantic search over image metadata using OpenAI embeddings."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from .embeddings import EmbeddingService, cosine_similarity
from .storage import ImageRecord, MetadataStore


def build_descriptor(record: ImageRecord) -> str:
    prompts = [version.prompt for version in record.versions if version.prompt]
    prompt_summary = " \n".join(prompts)
    text = "\n".join(
        filter(
            None,
            [
                record.caption,
                prompt_summary,
            ],
        )
    )
    stripped = text.strip()
    if stripped:
        return stripped
    return record.original_filename


@dataclass
class SearchResult:
    record: ImageRecord
    score: float


class SearchService:
    def __init__(self, store: MetadataStore, embedding_service: EmbeddingService | None = None) -> None:
        self._store = store
        self._embeddings = embedding_service or EmbeddingService()

    def ensure_embedding(self, record: ImageRecord) -> ImageRecord:
        if record.embedding:
            return record
        descriptor = build_descriptor(record)
        vector = self._embeddings.embed(descriptor)
        return self._store.update_embedding(record.image_id, vector)

    def search(self, query: str, top_k: int = 12) -> List[SearchResult]:
        sanitized = query.strip()
        if not sanitized:
            raise ValueError("Query must not be empty")
        query_vector = self._embeddings.embed(sanitized)
        results: List[SearchResult] = []
        for record in self._store.list_images():
            hydrated = self.ensure_embedding(record)
            if not hydrated.embedding:
                continue
            score = cosine_similarity(hydrated.embedding, query_vector)
            results.append(SearchResult(record=hydrated, score=score))
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]

    def reindex_all(self) -> Sequence[ImageRecord]:
        updated: List[ImageRecord] = []
        for record in self._store.list_images():
            refreshed = self.ensure_embedding(record)
            updated.append(refreshed)
        return updated
