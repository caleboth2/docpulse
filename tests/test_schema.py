from contextlib import nullcontext
from pathlib import Path

import pytest

from docpulse.core.exceptions import SinkError
from docpulse.sinks.schema import apply_schema, render_init_sql


def test_render_init_sql_default_768_includes_hnsw() -> None:
    sql = render_init_sql(embedding_dim=768)
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in sql
    assert "embedding vector(768)" in sql
    assert "ON DELETE CASCADE" in sql
    assert "UNIQUE (document_id, chunk_index)" in sql
    assert "idx_document_chunks_document_id" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql
    assert "__EMBEDDING_DIM__" not in sql
    assert "__HNSW_INDEX_BLOCK__" not in sql


def test_render_init_sql_high_dim_skips_hnsw() -> None:
    sql = render_init_sql(embedding_dim=3072)
    assert "embedding vector(3072)" in sql
    assert "USING hnsw" not in sql
    assert "Index HNSW standard ignoré" in sql


@pytest.mark.parametrize("bad_dim", [0, -128, 32, 8192, True, "768; DROP TABLE users;"])
def test_render_init_sql_rejects_invalid_dimension(bad_dim: object) -> None:
    with pytest.raises(ValueError):
        render_init_sql(embedding_dim=bad_dim)  # type: ignore[arg-type]


def test_render_init_sql_missing_file_raises_sink_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.sql"
    with pytest.raises(SinkError):
        render_init_sql(embedding_dim=768, schema_path=missing)


def test_apply_schema_executes_inside_transaction() -> None:
    executed_queries: list[str] = []

    class FakeConnection:
        def transaction(self):
            return nullcontext()

        def execute(self, query: str) -> None:
            executed_queries.append(query)

    fake_conn = FakeConnection()
    apply_schema(fake_conn, embedding_dim=768)

    assert len(executed_queries) == 1
    assert "CREATE TABLE IF NOT EXISTS source_documents" in executed_queries[0]
