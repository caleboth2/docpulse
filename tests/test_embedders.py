import math
from types import SimpleNamespace

import pytest

from docpulse.core.exceptions import EmbeddingError
from docpulse.core.interfaces import Embedder
from docpulse.embedders.base import BaseBatchEmbedder, RetryableEmbeddingError
from docpulse.embedders.gemini import GeminiEmbedder
from docpulse.embedders.mock import DeterministicMockEmbedder


def test_mock_embedder_satisfies_protocol_and_is_deterministic() -> None:
    embedder = DeterministicMockEmbedder(dimension=768, batch_size=2)
    assert isinstance(embedder, Embedder)
    assert embedder.dimension == 768

    texts = ["Contrat de prestation", "Annexe financière", "Contrat de prestation"]
    vectors = embedder.embed_texts(texts)

    assert len(vectors) == 3
    assert vectors[0] == vectors[2]
    assert vectors[0] != vectors[1]

    norm = math.sqrt(sum(x * x for x in vectors[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_embed_texts_empty_list_returns_empty_without_calling_backend() -> None:
    embedder = DeterministicMockEmbedder(dimension=128)
    assert embedder.embed_texts([]) == []


def test_batch_embedder_retries_on_transient_errors_and_succeeds() -> None:
    sleep_delays: list[float] = []

    class FlakyEmbedder(BaseBatchEmbedder):
        def __init__(self) -> None:
            super().__init__(
                dimension=4,
                batch_size=2,
                max_retries=3,
                base_delay_seconds=0.25,
                sleep_fn=sleep_delays.append,
            )
            self.calls = 0

        def _embed_batch(self, batch: list[str]) -> list[list[float]]:
            self.calls += 1
            if self.calls <= 2:
                raise RetryableEmbeddingError("HTTP 503 Timeout simulé")
            return [[1.0, 0.0, 0.0, 0.0] for _ in batch]

    embedder = FlakyEmbedder()
    result = embedder.embed_texts(["chunk 1", "chunk 2"])

    assert len(result) == 2
    assert embedder.calls == 3
    assert sleep_delays == [0.25, 0.5]


def test_batch_embedder_aborts_after_max_retries() -> None:
    class AlwaysTimeoutEmbedder(BaseBatchEmbedder):
        def __init__(self) -> None:
            super().__init__(
                dimension=4,
                batch_size=2,
                max_retries=2,
                base_delay_seconds=0.1,
                sleep_fn=lambda _: None,
            )

        def _embed_batch(self, batch: list[str]) -> list[list[float]]:
            raise RetryableEmbeddingError("Timeout réseau persistant")

    embedder = AlwaysTimeoutEmbedder()
    with pytest.raises(EmbeddingError, match="Échec définitif après 3 tentatives"):
        embedder.embed_texts(["chunk 1"])


def test_batch_embedder_rejects_wrong_dimension_or_nan() -> None:
    class BadDimEmbedder(BaseBatchEmbedder):
        def _embed_batch(self, batch: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in batch]  # 2 dims au lieu de 4

    with pytest.raises(EmbeddingError, match="Dimension invalide"):
        BadDimEmbedder(dimension=4).embed_texts(["test"])

    class NanEmbedder(BaseBatchEmbedder):
        def _embed_batch(self, batch: list[str]) -> list[list[float]]:
            return [[0.1, float("nan"), 0.3, 0.4] for _ in batch]

    with pytest.raises(EmbeddingError, match="non finie"):
        NanEmbedder(dimension=4).embed_texts(["test"])


def test_gemini_embedder_normalizes_768_matryoshka_vectors() -> None:

    class FakeModelsApi:
        def embed_content(self, model: str, contents: list[str], config: object) -> SimpleNamespace:
            # Vecteur brut non normalisé [3.0, 4.0, 0.0, 0.0] -> norme = 5.0
            embeddings = [SimpleNamespace(values=[3.0, 4.0, 0.0, 0.0]) for _ in contents]
            return SimpleNamespace(embeddings=embeddings)

    fake_client = SimpleNamespace(models=FakeModelsApi())
    embedder = GeminiEmbedder(dimension=4, client=fake_client)
    vectors = embedder.embed_texts(["Document test"])

    assert len(vectors) == 1
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)
