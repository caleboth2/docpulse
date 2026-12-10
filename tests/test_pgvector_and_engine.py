from datetime import UTC, datetime
from pathlib import Path

import pytest

from docpulse.connectors.local import LocalDirectoryScanner
from docpulse.core.chunker import HierarchicalDocumentChunker
from docpulse.core.engine import SyncEngine
from docpulse.core.exceptions import SinkError
from docpulse.core.interfaces import VectorSink
from docpulse.core.models import (
    DocumentChunk,
    DocumentStatus,
    SourceItem,
    StoredDocument,
    SyncAction,
)
from docpulse.embedders.mock import DeterministicMockEmbedder
from docpulse.parsers.router import CompositeDocumentParser
from docpulse.sinks.pgvector import PostgresPgvectorSink


class InMemoryVectorSink:
    """Stockage en mémoire respectant le protocole VectorSink pour tests rapides."""

    def __init__(self) -> None:
        self.documents: dict[str, StoredDocument] = {}
        self.chunks_by_uri: dict[str, list[DocumentChunk]] = {}

    def initialize(self) -> None:
        pass

    def get_stored_documents(self) -> dict[str, StoredDocument]:
        return dict(self.documents)

    def upsert_document(self, item: SourceItem, chunks: list[DocumentChunk]) -> None:
        existing = self.documents.get(item.source_uri)
        next_version = (existing.version + 1) if existing else 1
        self.documents[item.source_uri] = StoredDocument(
            id=item.document_id,
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            status=DocumentStatus.ACTIVE,
            version=next_version,
            last_synced_at=datetime.now(UTC),
        )
        self.chunks_by_uri[item.source_uri] = list(chunks)

    def mark_quarantined(self, item: SourceItem, error_message: str) -> None:
        existing = self.documents.get(item.source_uri)
        version = existing.version if existing else 1
        self.documents[item.source_uri] = StoredDocument(
            id=item.document_id,
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            status=DocumentStatus.QUARANTINED,
            version=version,
            last_synced_at=datetime.now(UTC),
        )

    def delete_document(self, source_uri: str) -> None:
        self.documents.pop(source_uri, None)
        self.chunks_by_uri.pop(source_uri, None)


def test_pgvector_sink_satisfies_protocol_and_validates_embeddings() -> None:
    sink = PostgresPgvectorSink(database_url="postgresql://unused", embedding_dim=4)
    assert isinstance(sink, VectorSink)

    item = SourceItem(
        source_uri="doc.md",
        content_hash="a" * 64,
        size_bytes=50,
        modified_at=datetime.now(UTC),
    )
    chunk_without_vec = DocumentChunk(
        chunk_id=item.document_id,
        document_id=item.document_id,
        source_uri="doc.md",
        chunk_index=0,
        content="Texte valide",
        embedding=None,
    )
    with pytest.raises(SinkError, match="Embedding manquant"):
        sink.upsert_document(item, [chunk_without_vec])


def test_pgvector_sink_opens_connection_with_autocommit_true(monkeypatch) -> None:
    captured_kwargs: dict[str, object] = {}

    class DummyConn:
        closed = False
        autocommit = True

        def close(self) -> None:
            self.closed = True

    def fake_connect(dsn: str, **kwargs: object) -> DummyConn:
        captured_kwargs["dsn"] = dsn
        captured_kwargs.update(kwargs)
        return DummyConn()

    monkeypatch.setattr("docpulse.sinks.pgvector.psycopg.connect", fake_connect)
    monkeypatch.setattr("docpulse.sinks.pgvector.register_vector", lambda conn: None)

    sink = PostgresPgvectorSink(database_url="postgresql://user:pass@localhost:5432/db")
    with sink:
        pass

    assert captured_kwargs["autocommit"] is True


def test_pgvector_sink_rolls_back_transaction_on_chunk_insert_failure() -> None:
    state = {"committed": False, "rolled_back": False}

    class FailingCursor:
        def __enter__(self) -> "FailingCursor":
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

        def execute(self, sql: str, params: object = None) -> None:
            pass

        def fetchone(self) -> tuple[str]:
            return ("12345678-1234-5678-1234-567812345678",)

        def executemany(self, sql: str, rows: list[object]) -> None:
            raise RuntimeError("Erreur simulée à l'insertion du chunk #2")

    class FakeTransaction:
        def __enter__(self) -> "FakeTransaction":
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            if exc_type is not None:
                state["rolled_back"] = True
            else:
                state["committed"] = True

    class FakeConnection:
        closed = False

        def transaction(self) -> FakeTransaction:
            return FakeTransaction()

        def cursor(self) -> FailingCursor:
            return FailingCursor()

    sink = PostgresPgvectorSink(
        database_url="postgresql://unused",
        embedding_dim=4,
        conn_factory=FakeConnection,
    )
    item = SourceItem(
        source_uri="contrat.md",
        content_hash="a" * 64,
        size_bytes=120,
        modified_at=datetime.now(UTC),
    )
    chunks = [
        DocumentChunk(
            chunk_id=item.document_id,
            document_id=item.document_id,
            source_uri="contrat.md",
            chunk_index=i,
            content=f"Chunk {i}",
            embedding=[0.1, 0.2, 0.3, 0.4],
        )
        for i in range(2)
    ]

    with pytest.raises(SinkError, match="Échec de la transaction d'upsert"):
        sink.upsert_document(item, chunks)

    assert state["rolled_back"] is True
    assert state["committed"] is False


def test_sync_engine_three_runs_idempotence_and_quarantine(tmp_path: Path) -> None:
    (tmp_path / "guide.md").write_text("# Guide\nProcédure initiale.", encoding="utf-8")
    (tmp_path / "ventes.csv").write_text("mois,total\nJanvier,1000\n", encoding="utf-8")
    (tmp_path / "vide.pdf").write_bytes(b"")

    sink = InMemoryVectorSink()
    engine = SyncEngine(
        scanner=LocalDirectoryScanner(root_dir=tmp_path),
        parser=CompositeDocumentParser.create_default(root_dir=tmp_path),
        chunker=HierarchicalDocumentChunker(max_chars=500, overlap_chars=50),
        embedder=DeterministicMockEmbedder(dimension=64, batch_size=8),
        sink=sink,
    )

    # Dry-run préalable : aucune écriture
    dry_report = engine.run(dry_run=True)
    assert dry_report.dry_run is True
    assert dry_report.new == 3
    assert len(sink.documents) == 0

    # RUN 1 : Ingestion initiale (2 valides + 1 en quarantaine)
    run1 = engine.run()
    assert run1.new == 2
    assert run1.quarantined == 1
    assert run1.chunks_upserted == 2
    assert sink.documents["guide.md"].version == 1
    assert sink.documents["vide.pdf"].status == DocumentStatus.QUARANTINED

    # RUN 2 : Aucun changement -> 0 nouveau chunk, quarantaine inchangée ignorée
    run2 = engine.run()
    assert run2.new == 0
    assert run2.modified == 0
    assert run2.unchanged == 3
    assert run2.chunks_upserted == 0

    # RUN 3 : Modification de guide.md, suppression de ventes.csv, ajout de note.md
    (tmp_path / "guide.md").write_text(
        "# Guide v2\nNouvelle procédure mise à jour.",
        encoding="utf-8",
    )
    (tmp_path / "ventes.csv").unlink()
    (tmp_path / "note.md").write_text("# Note\nNouveau mémo.", encoding="utf-8")

    run3 = engine.run()
    assert run3.new == 1
    assert run3.modified == 1
    assert run3.deleted == 1
    assert run3.unchanged == 1
    assert sink.documents["guide.md"].version == 2
    assert "ventes.csv" not in sink.documents
    assert "ventes.csv" not in sink.chunks_by_uri
    assert any(
        d.action == SyncAction.DELETED and d.source_uri == "ventes.csv" for d in run3.decisions
    )
