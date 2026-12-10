"""Adaptateur Gemini Embeddings (gemini-embedding-001) avec normalisation Matryoshka."""

import os
from typing import Any

from docpulse.core.exceptions import EmbeddingError
from docpulse.embedders.base import (
    BaseBatchEmbedder,
    RetryableEmbeddingError,
    l2_normalize,
)

TRANSIENT_KEYWORDS = ("429", "500", "502", "503", "504", "timeout", "unavailable", "resource")


class GeminiEmbedder(BaseBatchEmbedder):
    """Appelle l'API Google Gemini Embeddings avec retries et normalisation L2."""

    def __init__(
        self,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        batch_size: int = 32,
        api_key: str | None = None,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        super().__init__(
            dimension=dimension,
            batch_size=batch_size,
            max_retries=max_retries,
            base_delay_seconds=base_delay_seconds,
        )
        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            from google import genai
        except ImportError as exc:
            raise EmbeddingError(
                "Dépendance 'google-genai' absente. Installez-la via : uv sync --extra gemini"
            ) from exc

        if not self.api_key:
            raise EmbeddingError("Variable d'environnement GEMINI_API_KEY manquante.")

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        client = self._get_client()
        try:
            from google.genai import types

            config = types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=self.dimension,
            )
        except ImportError:
            config = {
                "task_type": "RETRIEVAL_DOCUMENT",
                "output_dimensionality": self.dimension,
            }

        try:
            response = client.models.embed_content(
                model=self.model,
                contents=batch,
                config=config,
            )
            vectors = [list(emb.values) for emb in response.embeddings]
        except Exception as exc:
            message = str(exc).lower()
            if any(token in message for token in TRANSIENT_KEYWORDS):
                raise RetryableEmbeddingError(f"Erreur transitoire Gemini : {exc}") from exc
            raise EmbeddingError(f"Erreur API Gemini Embeddings : {exc}") from exc

        # gemini-embedding-001 requiert une re-normalisation L2 si dimension != 3072
        if self.dimension != 3072:
            return [l2_normalize(vec) for vec in vectors]
        return vectors
