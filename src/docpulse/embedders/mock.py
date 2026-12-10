"""Embedder déterministe sans dépendance externe pour tests CI et mode hors-ligne."""

import hashlib
import struct

from docpulse.embedders.base import BaseBatchEmbedder, l2_normalize


class DeterministicMockEmbedder(BaseBatchEmbedder):
    """Génère des vecteurs unitaires déterministes dérivés du SHA-256 du texte."""

    def __init__(self, dimension: int = 768, batch_size: int = 32) -> None:
        super().__init__(dimension=dimension, batch_size=batch_size, max_retries=0)

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        return [self._text_to_unit_vector(text) for text in batch]

    def _text_to_unit_vector(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        encoded = text.encode("utf-8")

        while len(values) < self._dimension:
            digest = hashlib.sha256(encoded + counter.to_bytes(4, "big")).digest()
            for int_val in struct.unpack(">8I", digest):
                if len(values) >= self._dimension:
                    break
                # Projette chaque entier non signé 32 bits dans [-1.0, 1.0]
                scaled = (int_val / 2147483647.5) - 1.0
                values.append(scaled)
            counter += 1

        return l2_normalize(values)
