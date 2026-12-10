-- ============================================================================
-- DocPulse - Schéma initial PostgreSQL + pgvector (Idempotent)
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Registre de contrôle des documents sources
CREATE TABLE IF NOT EXISTS source_documents (
    id UUID PRIMARY KEY,
    source_uri TEXT NOT NULL UNIQUE,
    content_hash CHAR(64) NOT NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'ACTIVE'
        CHECK (status IN ('ACTIVE', 'QUARANTINED', 'DELETED')),
    version INTEGER NOT NULL DEFAULT 1
        CHECK (version >= 1),
    size_bytes BIGINT NOT NULL DEFAULT 0
        CHECK (size_bytes >= 0),
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_synced_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_source_documents_status
    ON source_documents (status);

-- 2. Table des segments (chunks) et embeddings liés en cascade
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL
        REFERENCES source_documents (id)
        ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL
        CHECK (chunk_index >= 0),
    content TEXT NOT NULL
        CHECK (length(btrim(content)) > 0),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(__EMBEDDING_DIM__),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_document_chunks_doc_idx UNIQUE (document_id, chunk_index)
);

-- Index indispensable pour accélérer les suppressions/mises à jour par document
CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
    ON document_chunks (document_id);

-- Index GIN optimisé pour les requêtes de filtrage sur métadonnées (@>)
CREATE INDEX IF NOT EXISTS idx_document_chunks_metadata_gin
    ON document_chunks USING gin (metadata jsonb_path_ops);

-- Bloc d'indexation vectorielle HNSW (uniquement si dimension <= 2000)
__HNSW_INDEX_BLOCK__