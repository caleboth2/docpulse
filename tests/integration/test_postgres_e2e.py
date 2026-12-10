"""Tests d'intégration End-to-End contre une instance réelle PostgreSQL + pgvector."""

import os
from collections.abc import Generator
from pathlib import Path

import psycopg
import pytest
from pgvector import Vector

from docpulse.connectors.local import LocalDirectoryScanner
from docpulse.core.chunker import HierarchicalDocumentChunker
from docpulse.core.engine import SyncEngine
from docpulse.core.models import DocumentStatus
from docpulse.embedders.mock import DeterministicMockEmbedder
from docpulse.parsers.router import CompositeDocumentParser
from docpulse.sinks.pgvector import PostgresPgvectorSink

TEST_DB_URL = os.getenv("DOCPULSE_TEST_DATABASE_URL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not TEST_DB_URL,
        reason="Définissez DOCPULSE_TEST_DATABASE_URL pour exécuter les tests PostgreSQL réels.",
    ),
]


class SpyEmbedder(DeterministicMockEmbedder):
    """Enveloppe DeterministicMockEmbedder pour compter exactement les appels effectués."""

    def __init__(self, dimension: int = 64, batch_size: int = 8) -> None:
        super().__init__(dimension=dimension, batch_size=batch_size)
        self.embed_calls = 0
        self.embedded_texts_count = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        self.embedded_texts_count += len(texts)
        return super().embed_texts(texts)


@pytest.fixture()
def clean_pgvector_sink() -> Generator[PostgresPgvectorSink]:
    """Réinitialise proprement les tables PostgreSQL avant chaque test d'intégration."""
    assert TEST_DB_URL is not None
    with psycopg.connect(TEST_DB_URL, autocommit=True) as admin_conn:
        admin_conn.execute("DROP TABLE IF EXISTS document_chunks, source_documents CASCADE;")

    sink = PostgresPgvectorSink(database_url=TEST_DB_URL, embedding_dim=64)
    with sink:
        sink.initialize()
        yield sink


def test_e2e_three_runs_idempotence_and_vector_search(
    tmp_path: Path,
    clean_pgvector_sink: PostgresPgvectorSink,
) -> None:
    """Valide les 3 runs d'idempotence, la purge cascade et la recherche cosinus pgvector."""
    (tmp_path / "politique_rh.md").write_text(
        "# Politique RH\n## Télétravail\nDeux jours par semaine autorisés.",
        encoding="utf-8",
    )
    (tmp_path / "budget_2026.csv").write_text(
        "service;budget_xaf\nCloud;4500000\nSecurite;2800000\n",
        encoding="utf-8",
    )
    (tmp_path / "archive_obsolete.md").write_text(
        "# Archive\nAncienne procédure de 2024 à supprimer au Run 3.",
        encoding="utf-8",
    )
    (tmp_path / "corrompu.pdf").write_bytes(b"")

    spy_embedder = SpyEmbedder(dimension=64, batch_size=8)
    engine = SyncEngine(
        scanner=LocalDirectoryScanner(root_dir=tmp_path),
        parser=CompositeDocumentParser.create_default(root_dir=tmp_path),
        chunker=HierarchicalDocumentChunker(max_chars=500, overlap_chars=50),
        embedder=spy_embedder,
        sink=clean_pgvector_sink,
    )

    # -------------------------------------------------------------------------
    # RUN 1 : Ingestion initiale (3 valides + 1 fichier vide mis en quarantaine)
    # -------------------------------------------------------------------------
    run1 = engine.run()
    assert run1.scanned == 4
    assert run1.new == 3
    assert run1.quarantined == 1
    assert run1.chunks_upserted == 4
    assert spy_embedder.embed_calls == 3

    stats1 = clean_pgvector_sink.get_index_stats()
    assert stats1["active"] == 3
    assert stats1["quarantined"] == 1
    assert stats1["total_chunks"] == 4

    # -------------------------------------------------------------------------
    # RUN 2 : Exécution immédiate sans changement -> 0 écriture, 0 appel IA
    # -------------------------------------------------------------------------
    spy_embedder.embed_calls = 0
    spy_embedder.embedded_texts_count = 0

    run2 = engine.run()
    assert run2.scanned == 4
    assert run2.new == 0
    assert run2.modified == 0
    assert run2.unchanged == 4
    assert run2.deleted == 0
    assert run2.chunks_upserted == 0
    assert spy_embedder.embed_calls == 0
    assert spy_embedder.embedded_texts_count == 0

    # -------------------------------------------------------------------------
    # RUN 3 : 1 modifié, 1 ajouté, 1 supprimé, 1 inchangé (+ 1 quarantaine)
    # -------------------------------------------------------------------------
    (tmp_path / "politique_rh.md").write_text(
        "# Politique RH v2\n## Télétravail\nTrois jours par semaine validés.\n"
        "## Équipement\nDotation ordinateur portable.",
        encoding="utf-8",
    )
    (tmp_path / "archive_obsolete.md").unlink()
    (tmp_path / "guide_onboard.md").write_text(
        "# Onboarding\nConfiguration VPN et accès GitLab.",
        encoding="utf-8",
    )

    spy_embedder.embed_calls = 0
    run3 = engine.run()
    assert run3.new == 1
    assert run3.modified == 1
    assert run3.deleted == 1
    assert run3.unchanged == 2  # budget_2026.csv + corrompu.pdf
    assert spy_embedder.embed_calls == 2  # Uniquement le modifié et le nouveau

    stored_after = clean_pgvector_sink.get_stored_documents()
    assert stored_after["politique_rh.md"].version == 2
    assert stored_after["budget_2026.csv"].version == 1
    assert "archive_obsolete.md" not in stored_after

    # Vérification SQL directe de la purge ON DELETE CASCADE et recherche cosinus (<=>)
    conn = clean_pgvector_sink._get_connection()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM document_chunks WHERE metadata->>'source_uri' = %s;",
            ("archive_obsolete.md",),
        )
        orphan_row = cur.fetchone()
        assert orphan_row is not None and orphan_row[0] == 0

        query_vec = Vector(spy_embedder.embed_texts(["Télétravail et équipement"])[0])
        cur.execute(
            """
            SELECT metadata->>'source_uri' AS uri, 1 - (embedding <=> %s) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s
            LIMIT 1;
            """,
            (query_vec, query_vec),
        )
        top_hit = cur.fetchone()
        assert top_hit is not None
        assert top_hit[0] in {"politique_rh.md", "budget_2026.csv", "guide_onboard.md"}
        assert -1.0 <= float(top_hit[1]) <= 1.0


def test_e2e_quarantine_recovery_after_file_repair(
    tmp_path: Path,
    clean_pgvector_sink: PostgresPgvectorSink,
) -> None:
    """Vérifie qu'un fichier en quarantaine repasse ACTIVE dès qu'il est réparé."""
    target_file = tmp_path / "note_client.md"
    target_file.write_text("   \n  ", encoding="utf-8")  # Vide -> Quarantaine

    engine = SyncEngine(
        scanner=LocalDirectoryScanner(root_dir=tmp_path),
        parser=CompositeDocumentParser.create_default(root_dir=tmp_path),
        chunker=HierarchicalDocumentChunker(max_chars=500, overlap_chars=50),
        embedder=DeterministicMockEmbedder(dimension=64, batch_size=8),
        sink=clean_pgvector_sink,
    )

    r1 = engine.run()
    assert r1.quarantined == 1
    assert clean_pgvector_sink.get_stored_documents()["note_client.md"].status == (
        DocumentStatus.QUARANTINED
    )

    # Réparation du fichier sur disque -> son SHA-256 change -> ré-indexation automatique
    target_file.write_text("# Note Client\nCompte rendu validé.", encoding="utf-8")
    r2 = engine.run()
    assert r2.modified == 1
    assert r2.quarantined == 0
    assert r2.chunks_upserted == 1
    assert clean_pgvector_sink.get_stored_documents()["note_client.md"].status == (
        DocumentStatus.ACTIVE
    )
