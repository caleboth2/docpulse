"""Socle commun pour les embedders : découpage par batch, retries et validation."""

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from docpulse.core.exceptions import EmbeddingError


class RetryableEmbeddingError(EmbeddingError):
    """Erreur transitoire (timeout, 429, 5xx) éligible à une nouvelle tentative."""


def l2_normalize(vector: list[float]) -> list[float]:
    """Normalise un vecteur selon sa norme euclidienne L2."""
    norm = math.sqrt(sum(val * val for val in vector))
    if norm == 0.0 or not math.isfinite(norm):
        raise EmbeddingError("Impossible de normaliser un vecteur nul ou non fini.")
    return [val / norm for val in vector]


def validate_vectors(
    vectors: list[list[float]],
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    """Vérifie le nombre de vecteurs, leur dimension exacte et l'absence de NaN/Inf."""
    if len(vectors) != expected_count:
        raise EmbeddingError(
            f"Nombre de vecteurs incohérent : attendu {expected_count}, reçu {len(vectors)}."
        )

    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise EmbeddingError(
                f"Dimension invalide au vecteur {idx} : attendu {expected_dim}, reçu {len(vec)}."
            )
        if not all(math.isfinite(val) for val in vec):
            raise EmbeddingError(f"Valeur non finie (NaN/Inf) détectée au vecteur {idx}.")
        validated.append([float(val) for val in vec])

    return validated


class BaseBatchEmbedder(ABC):
    """Classe de base gérant le batching, le backoff exponentiel et les contrôles."""

    def __init__(
        self,
        dimension: int = 768,
        batch_size: int = 32,
        max_retries: int = 3,
        base_delay_seconds: float = 0.5,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension doit être supérieur ou égal à 1.")
        if batch_size < 1:
            raise ValueError("batch_size doit être supérieur ou égal à 1.")
        if max_retries < 0:
            raise ValueError("max_retries doit être supérieur ou égal à 0.")

        self._dimension = dimension
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._sleep = sleep_fn

    @property
    def dimension(self) -> int:
        return self._dimension

    @abstractmethod
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Implémentation spécifique du fournisseur pour un lot unique de textes."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Vectorise une liste arbitraire de textes par lots avec reprise automatique."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            raw_vectors = self._execute_batch_with_retry(batch)
            checked_vectors = validate_vectors(
                vectors=raw_vectors,
                expected_count=len(batch),
                expected_dim=self._dimension,
            )
            all_vectors.extend(checked_vectors)

        return all_vectors

    def _execute_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        """Exécute un batch avec backoff exponentiel sur RetryableEmbeddingError."""
        attempt = 0
        while True:
            try:
                return self._embed_batch(batch)
            except RetryableEmbeddingError as exc:
                if attempt >= self.max_retries:
                    raise EmbeddingError(
                        f"Échec définitif après {self.max_retries + 1} tentatives : {exc}"
                    ) from exc
                delay = self.base_delay_seconds * (2**attempt)
                self._sleep(delay)
                attempt += 1
