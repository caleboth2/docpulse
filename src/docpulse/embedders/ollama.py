"""Adaptateur d'embeddings local via l'API HTTP d'Ollama (/api/embed)."""

import json
import urllib.error
import urllib.request

from docpulse.core.exceptions import EmbeddingError
from docpulse.embedders.base import (
    BaseBatchEmbedder,
    RetryableEmbeddingError,
    l2_normalize,
)

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class OllamaEmbedder(BaseBatchEmbedder):
    """Appelle un modèle d'embedding hébergé sur Ollama avec gestion de timeout et retries."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
        batch_size: int = 32,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        base_delay_seconds: float = 0.5,
    ) -> None:
        super().__init__(
            dimension=dimension,
            batch_size=batch_size,
            max_retries=max_retries,
            base_delay_seconds=base_delay_seconds,
        )
        self.model = model
        self.endpoint = f"{base_url.rstrip('/')}/api/embed"
        self.timeout_seconds = timeout_seconds

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        payload = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
        request = urllib.request.Request(
            url=self.endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code in RETRYABLE_HTTP_CODES:
                raise RetryableEmbeddingError(
                    f"Erreur HTTP transitoire Ollama ({exc.code}) : {exc.reason}"
                ) from exc
            raise EmbeddingError(f"Erreur HTTP fatale Ollama ({exc.code}) : {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RetryableEmbeddingError(
                f"Erreur réseau ou timeout vers Ollama ({self.endpoint}) : {exc}"
            ) from exc

        try:
            parsed = json.loads(body)
            raw_embeddings = parsed["embeddings"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise EmbeddingError(f"Réponse JSON invalide reçue d'Ollama : {exc}") from exc

        return [l2_normalize([float(x) for x in vec]) for vec in raw_embeddings]
