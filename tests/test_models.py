from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from docpulse.core.interfaces import VectorSink
from docpulse.core.models import (
    DocumentChunk,
    SourceItem,
    StoredDocument,
    SyncAction,
    compute_chunk_id,
    compute_document_id,
)

VALID_HASH = "a" * 64
OTHER_HASH = "b" * 64


def test_source_item_normalizes_windows_path_and_hash() -> None:
    item = SourceItem(
        source_uri=r"contrats\2026\accord.pdf",
        content_hash=VALID_HASH.upper(),
        size_bytes=2048,
        modified_at=datetime.now(UTC),
    )
    assert item.source_uri == "contrats/2026/accord.pdf"
    assert item.content_hash == VALID_HASH


def test_source_item_rejects_invalid_sha256() -> None:
    with pytest.raises(ValidationError):
        SourceItem(
            source_uri="docs/test.pdf",
            content_hash="hash-invalide",
            size_bytes=100,
            modified_at=datetime.now(UTC),
        )


def test_models_are_immutable() -> None:
    item = SourceItem(
        source_uri="docs/test.pdf",
        content_hash=VALID_HASH,
        size_bytes=100,
        modified_at=datetime.now(UTC),
    )
    with pytest.raises(ValidationError):
        item.size_bytes = 999  # type: ignore[misc]


def test_deterministic_ids_behavior() -> None:
    doc_id_1 = compute_document_id("docs/guide.pdf")
    doc_id_2 = compute_document_id("docs/guide.pdf")
    assert doc_id_1 == doc_id_2

    chunk_v1 = compute_chunk_id("docs/guide.pdf", VALID_HASH, 0)
    chunk_v1_repeat = compute_chunk_id("docs/guide.pdf", VALID_HASH, 0)
    chunk_v2 = compute_chunk_id("docs/guide.pdf", OTHER_HASH, 0)

    assert chunk_v1 == chunk_v1_repeat
    assert chunk_v1 != chunk_v2


def test_document_chunk_rejects_blank_content() -> None:
    doc_id = compute_document_id("docs/guide.pdf")
    chunk_id = compute_chunk_id("docs/guide.pdf", VALID_HASH, 0)
    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id=chunk_id,
            document_id=doc_id,
            source_uri="docs/guide.pdf",
            chunk_index=0,
            content="   \n\t  ",
        )


def test_vector_sink_protocol_structural_typing() -> None:
    class DummySink:
        def initialize(self) -> None:
            pass

        def get_stored_documents(self) -> dict[str, StoredDocument]:
            return {}

        def upsert_document(self, item: SourceItem, chunks: list[DocumentChunk]) -> None:
            pass

        def mark_quarantined(self, item: SourceItem, error_message: str) -> None:
            pass

        def delete_document(self, source_uri: str) -> None:
            pass

    sink = DummySink()
    assert isinstance(sink, VectorSink)
    assert SyncAction.NEW == "NEW"
