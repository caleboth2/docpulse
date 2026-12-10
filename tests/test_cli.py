import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from docpulse.cli import main as cli_module
from docpulse.connectors.local import LocalDirectoryScanner
from docpulse.core.chunker import HierarchicalDocumentChunker
from docpulse.core.config import Settings
from docpulse.core.engine import SyncEngine
from docpulse.core.exceptions import DocPulseError
from docpulse.core.models import DocumentChunk, DocumentStatus, SourceItem, StoredDocument
from docpulse.embedders.mock import DeterministicMockEmbedder
from docpulse.parsers.router import CompositeDocumentParser

runner = CliRunner()


class CliFakeSink:
    """Stockage en mémoire autonome pour tester toutes les commandes CLI."""

    def __init__(self) -> None:
        self.documents: dict[str, StoredDocument] = {}
        self.chunks_by_uri: dict[str, list[DocumentChunk]] = {}
        self.errors_by_uri: dict[str, str] = {}

    def __enter__(self) -> "CliFakeSink":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        pass

    def initialize(self) -> None:
        pass

    def get_stored_documents(self) -> dict[str, StoredDocument]:
        return dict(self.documents)

    def upsert_document(self, item: SourceItem, chunks: list[DocumentChunk]) -> None:
        existing = self.documents.get(item.source_uri)
        version = (existing.version + 1) if existing else 1
        self.documents[item.source_uri] = StoredDocument(
            id=item.document_id,
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            status=DocumentStatus.ACTIVE,
            version=version,
            last_synced_at=datetime.now(UTC),
        )
        self.chunks_by_uri[item.source_uri] = list(chunks)
        self.errors_by_uri.pop(item.source_uri, None)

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
        self.errors_by_uri[item.source_uri] = error_message

    def delete_document(self, source_uri: str) -> None:
        self.documents.pop(source_uri, None)
        self.chunks_by_uri.pop(source_uri, None)
        self.errors_by_uri.pop(source_uri, None)

    def get_index_stats(self) -> dict[str, Any]:
        quarantined_items = [
            {
                "source_uri": doc.source_uri,
                "error_message": self.errors_by_uri.get(doc.source_uri, ""),
                "last_synced_at": doc.last_synced_at.isoformat(),
            }
            for doc in self.documents.values()
            if doc.status == DocumentStatus.QUARANTINED
        ]
        return {
            "active": sum(1 for d in self.documents.values() if d.status == DocumentStatus.ACTIVE),
            "quarantined": len(quarantined_items),
            "deleted": 0,
            "total_chunks": sum(len(chunks) for chunks in self.chunks_by_uri.values()),
            "quarantined_items": quarantined_items,
        }

    def purge_quarantined(self) -> int:
        to_remove = [
            uri for uri, doc in self.documents.items() if doc.status == DocumentStatus.QUARANTINED
        ]
        for uri in to_remove:
            self.documents.pop(uri, None)
            self.errors_by_uri.pop(uri, None)
        return len(to_remove)


def test_cli_version_command() -> None:
    result = runner.invoke(cli_module.app, ["version"])
    assert result.exit_code == 0
    assert "docpulse 0.1.0" in result.stdout


def test_cli_sync_dry_run_json_status_and_purge(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "contrat.md").write_text("# Contrat\nClause principale.", encoding="utf-8")
    (tmp_path / "vide.pdf").write_bytes(b"")

    shared_sink = CliFakeSink()

    def fake_build_runtime(
        settings: Settings,
        source_dir: Path,
        embedder_provider: str,
        enable_ocr: bool,
    ) -> tuple[SyncEngine, CliFakeSink]:
        engine = SyncEngine(
            scanner=LocalDirectoryScanner(root_dir=source_dir),
            parser=CompositeDocumentParser.create_default(
                root_dir=source_dir,
                enable_ocr=enable_ocr,
            ),
            chunker=HierarchicalDocumentChunker(max_chars=500, overlap_chars=50),
            embedder=DeterministicMockEmbedder(dimension=64, batch_size=8),
            sink=shared_sink,
        )
        return engine, shared_sink

    monkeypatch.setattr(cli_module, "build_runtime", fake_build_runtime)
    monkeypatch.setattr(cli_module, "PostgresPgvectorSink", lambda **kwargs: shared_sink)

    # 1. Dry-run humain : simulation sans écriture
    dry_res = runner.invoke(cli_module.app, ["sync", "--source-dir", str(tmp_path), "--dry-run"])
    assert dry_res.exit_code == 0
    assert "SIMULATION (--dry-run)" in dry_res.stdout
    assert "Nouveaux      : 2" in dry_res.stdout
    assert len(shared_sink.documents) == 0

    # 2. Exécution réelle avec sortie JSON stricte
    json_res = runner.invoke(
        cli_module.app,
        ["sync", "--source-dir", str(tmp_path), "--json-output"],
    )
    assert json_res.exit_code == 0
    payload = json.loads(json_res.stdout)
    assert payload["new"] == 1
    assert payload["quarantined"] == 1
    assert payload["chunks_upserted"] == 1

    # 3. Commande status
    status_res = runner.invoke(cli_module.app, ["status"])
    assert status_res.exit_code == 0
    assert "Documents actifs      : 1" in status_res.stdout
    assert "Documents quarantaine : 1" in status_res.stdout
    assert "vide.pdf" in status_res.stdout

    # 4. Commande purge-quarantine
    purge_res = runner.invoke(cli_module.app, ["purge-quarantine"])
    assert purge_res.exit_code == 0
    assert "1 document(s) retiré(s) de la quarantaine." in purge_res.stdout


def test_cli_sync_returns_exit_code_1_on_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "dossier_introuvable"
    result = runner.invoke(cli_module.app, ["sync", "--source-dir", str(missing), "--dry-run"])
    assert result.exit_code == 1
    assert "Erreur :" in result.stderr


def test_cli_build_embedder_rejects_unknown_provider() -> None:
    settings = Settings()
    with pytest.raises(DocPulseError, match="Fournisseur d'embeddings inconnu"):
        cli_module.build_embedder(settings, "fournisseur_inconnu")
