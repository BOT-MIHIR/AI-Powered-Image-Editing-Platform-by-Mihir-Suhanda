"""Utilities for generating and normalizing text embeddings."""
from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np
from openai import OpenAI

from .config import get_openai_api_key


class EmbeddingService:
    def __init__(self, client: Optional[OpenAI] = None, model: str = "text-embedding-3-small") -> None:
        api_key = get_openai_api_key()
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY is not configured")
            self._client = OpenAI(api_key=api_key)
        self._model = model

    def embed(self, text: str) -> List[float]:
        sanitized = text.strip()
        if not sanitized:
            raise ValueError("Cannot generate embeddings for empty text")
        response = self._client.embeddings.create(
            model=self._model,
            input=sanitized,
        )
        vector = response.data[0].embedding
        return vector


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    a_array = np.array(list(a), dtype=np.float32)
    b_array = np.array(list(b), dtype=np.float32)
    if a_array.size == 0 or b_array.size == 0:
        return 0.0
    denom = np.linalg.norm(a_array) * np.linalg.norm(b_array)
    if denom == 0:
        return 0.0
    return float(np.dot(a_array, b_array) / denom)