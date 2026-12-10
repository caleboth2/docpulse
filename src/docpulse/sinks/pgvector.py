"""Adaptateur de persistance transactionnelle PostgreSQL + pgvector."""

from collections.abc import Callable
from typing import Any
from uuid import UUID

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from docpulse.core.exceptions import SinkError
from docpulse.core.models import (
    DocumentChunk,
    DocumentStatus,
    SourceItem,
    StoredDocument,
)
from docpulse.sinks.schema import apply_schema


class PostgresPgvectorSink:
    """Gère l'état des documents et leurs vecteurs dans PostgreSQL de manière ACID."""

    def __init__(
        self,
        database_url: str,
        embedding_dim: int = 768,
        conn_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.database_url = database_url
        self.embedding_dim = embedding_dim
        self._conn_factory = conn_factory
        self._conn: Any | None = None

    def _get_connection(self) -> Any:
        """Ouvre ou réutilise la connexion PostgreSQL en mode autocommit=True."""
        if self._conn is not None and not getattr(self._conn, "closed", False):
            return self._conn

        try:
            if self._conn_factory is not None:
                self._conn = self._conn_factory()
            else:
                # autocommit=True évite qu'un SELECT ouvre une transaction implicite
                # qui transformerait `with conn.transaction():` en simple SAVEPOINT.
                self._conn = psycopg.connect(self.database_url, autocommit=True)
                self._try_register_vector(self._conn)
            return self._conn
        except Exception as exc:
            raise SinkError(f"Impossible de se connecter à PostgreSQL : {exc}") from exc

    def _try_register_vector(self, conn: Any) -> None:
        """Enregistre le codec pgvector si l'extension est déjà active."""
        try:
            register_vector(conn)
        except psycopg.ProgrammingError:
            if not getattr(conn, "autocommit", False):
                conn.rollback()

    def close(self) -> None:
        """Ferme proprement la connexion active si ouverte."""
        if self._conn is not None and not getattr(self._conn, "closed", False):
            self._conn.close()
        self._conn = None

    def __enter__(self) -> "PostgresPgvectorSink":
        self._get_connection()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def initialize(self) -> None:
        """Applique le schéma SQL idempotent puis active l'adaptateur pgvector."""
        conn = self._get_connection()
        apply_schema(conn, embedding_dim=self.embedding_dim)
        if self._conn_factory is None:
            register_vector(conn)

    def get_stored_documents(self) -> dict[str, StoredDocument]:
        """Charge tous les documents connus indexés par source_uri."""
        conn = self._get_connection()
        query = """
            SELECT id, source_uri, content_hash, status, version, last_synced_at
            FROM source_documents;
        """
        try:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(query)
                rows = cur.fetchall()
        except Exception as exc:
            raise SinkError(f"Échec de lecture de source_documents : {exc}") from exc

        documents: dict[str, StoredDocument] = {}
        for row in rows:
            doc = StoredDocument(
                id=UUID(str(row["id"])),
                source_uri=row["source_uri"],
                content_hash=row["content_hash"].strip(),
                status=DocumentStatus(row["status"]),
                version=int(row["version"]),
                last_synced_at=row["last_synced_at"],
            )
            documents[doc.source_uri] = doc
        return documents

    def upsert_document(self, item: SourceItem, chunks: list[DocumentChunk]) -> None:
        """Insère ou remplace atomiquement un document et l'ensemble de ses chunks."""
        if not chunks:
            raise SinkError(f"Aucun chunk fourni pour l'upsert de '{item.source_uri}'.")

        for chunk in chunks:
            if chunk.embedding is None:
                raise SinkError(
                    f"Embedding manquant sur le chunk {chunk.chunk_index} de '{item.source_uri}'."
                )
            if len(chunk.embedding) != self.embedding_dim:
                raise SinkError(
                    f"Dimension invalide ({len(chunk.embedding)} != {self.embedding_dim}) "
                    f"sur le chunk {chunk.chunk_index} de '{item.source_uri}'."
                )

        conn = self._get_connection()
        upsert_doc_sql = """
            INSERT INTO source_documents (
                id, source_uri, content_hash, status, version, size_bytes,
                error_message, last_synced_at
            )
            VALUES (%s, %s, %s, 'ACTIVE', 1, %s, NULL, NOW())
            ON CONFLICT (source_uri) DO UPDATE SET
                content_hash = EXCLUDED.content_hash,
                status = 'ACTIVE',
                version = source_documents.version + 1,
                size_bytes = EXCLUDED.size_bytes,
                error_message = NULL,
                last_synced_at = NOW()
            RETURNING id;
        """
        delete_chunks_sql = "DELETE FROM document_chunks WHERE document_id = %s;"
        insert_chunk_sql = """
            INSERT INTO document_chunks (
                id, document_id, chunk_index, content, metadata, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s);
        """

        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    upsert_doc_sql,
                    (item.document_id, item.source_uri, item.content_hash, item.size_bytes),
                )
                row = cur.fetchone()
                target_doc_id = row[0] if row is not None else item.document_id

                cur.execute(delete_chunks_sql, (target_doc_id,))

                chunk_rows = [
                    (
                        chunk.chunk_id,
                        target_doc_id,
                        chunk.chunk_index,
                        chunk.content,
                        Jsonb(chunk.metadata),
                        Vector(chunk.embedding),
                    )
                    for chunk in chunks
                ]
                cur.executemany(insert_chunk_sql, chunk_rows)
        except Exception as exc:
            raise SinkError(
                f"Échec de la transaction d'upsert pour '{item.source_uri}' : {exc}"
            ) from exc

    def mark_quarantined(self, item: SourceItem, error_message: str) -> None:
        """Enregistre le statut QUARANTINED sans effacer d'éventuels anciens chunks."""
        conn = self._get_connection()
        quarantine_sql = """
            INSERT INTO source_documents (
                id, source_uri, content_hash, status, version, size_bytes,
                error_message, last_synced_at
            )
            VALUES (%s, %s, %s, 'QUARANTINED', 1, %s, %s, NOW())
            ON CONFLICT (source_uri) DO UPDATE SET
                content_hash = EXCLUDED.content_hash,
                status = 'QUARANTINED',
                size_bytes = EXCLUDED.size_bytes,
                error_message = EXCLUDED.error_message,
                last_synced_at = NOW();
        """
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    quarantine_sql,
                    (
                        item.document_id,
                        item.source_uri,
                        item.content_hash,
                        item.size_bytes,
                        error_message[:2000],
                    ),
                )
        except Exception as exc:
            raise SinkError(
                f"Impossible de marquer '{item.source_uri}' en quarantaine : {exc}"
            ) from exc

    def delete_document(self, source_uri: str) -> None:
        """Supprime le document du registre et purge ses chunks via ON DELETE CASCADE."""
        conn = self._get_connection()
        delete_sql = "DELETE FROM source_documents WHERE source_uri = %s;"
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(delete_sql, (source_uri,))
        except Exception as exc:
            raise SinkError(f"Échec de suppression pour '{source_uri}' : {exc}") from exc

    def get_index_stats(self) -> dict[str, Any]:
        """Retourne les métriques globales du registre et le détail des quarantaines."""
        conn = self._get_connection()
        counts_sql = """
            SELECT status, COUNT(*) AS total
            FROM source_documents
            GROUP BY status;
        """
        chunks_sql = "SELECT COUNT(*) AS total_chunks FROM document_chunks;"
        quarantine_sql = """
            SELECT source_uri, error_message, last_synced_at
            FROM source_documents
            WHERE status = 'QUARANTINED'
            ORDER BY source_uri ASC;
        """
        try:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(counts_sql)
                by_status = {row["status"]: int(row["total"]) for row in cur.fetchall()}

                cur.execute(chunks_sql)
                chunk_row = cur.fetchone()
                total_chunks = int(chunk_row["total_chunks"]) if chunk_row else 0

                cur.execute(quarantine_sql)
                quarantined_items = [
                    {
                        "source_uri": row["source_uri"],
                        "error_message": row["error_message"] or "",
                        "last_synced_at": row["last_synced_at"].isoformat(),
                    }
                    for row in cur.fetchall()
                ]
        except Exception as exc:
            raise SinkError(f"Échec de lecture des statistiques d'index : {exc}") from exc

        return {
            "active": by_status.get("ACTIVE", 0),
            "quarantined": by_status.get("QUARANTINED", 0),
            "deleted": by_status.get("DELETED", 0),
            "total_chunks": total_chunks,
            "quarantined_items": quarantined_items,
        }

    def purge_quarantined(self) -> int:
        """Supprime les entrées QUARANTINED pour forcer leur ré-évaluation au prochain sync."""
        conn = self._get_connection()
        purge_sql = "DELETE FROM source_documents WHERE status = 'QUARANTINED';"
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(purge_sql)
                return int(cur.rowcount or 0)
        except Exception as exc:
            raise SinkError(f"Échec de la purge de quarantaine : {exc}") from exc
