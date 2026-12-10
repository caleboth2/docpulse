"""Chargement et application idempotente du schéma PostgreSQL + pgvector."""

from pathlib import Path
from typing import Any

from docpulse.core.exceptions import SinkError

MIN_EMBEDDING_DIM = 64
MAX_EMBEDDING_DIM = 4096
MAX_HNSW_VECTOR_DIM = 2000


def _resolve_default_schema_path() -> Path:
    """Résout le chemin du fichier SQL en développement local ou en conteneur."""
    candidates = [
        Path(__file__).resolve().parents[3] / "sql" / "001_init_schema.sql",
        Path.cwd() / "sql" / "001_init_schema.sql",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


DEFAULT_SCHEMA_PATH = _resolve_default_schema_path()


def validate_embedding_dim(embedding_dim: int) -> int:
    """Valide strictement la dimension vectorielle pour empêcher toute injection SQL."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int):
        raise ValueError("embedding_dim doit être un entier strict.")
    if not (MIN_EMBEDDING_DIM <= embedding_dim <= MAX_EMBEDDING_DIM):
        raise ValueError(
            f"embedding_dim ({embedding_dim}) doit être compris entre "
            f"{MIN_EMBEDDING_DIM} et {MAX_EMBEDDING_DIM}."
        )
    return embedding_dim


def render_init_sql(
    embedding_dim: int = 768,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> str:
    """Génère le script SQL DDL prêt à exécuter pour la dimension donnée."""
    dim = validate_embedding_dim(embedding_dim)

    if not schema_path.is_file():
        raise SinkError(f"Fichier de schéma SQL introuvable : {schema_path}")

    raw_sql = schema_path.read_text(encoding="utf-8")

    if dim <= MAX_HNSW_VECTOR_DIM:
        hnsw_block = (
            "CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw\n"
            "    ON document_chunks USING hnsw (embedding vector_cosine_ops);"
        )
    else:
        hnsw_block = (
            f"-- Index HNSW standard ignoré car embedding_dim={dim} > {MAX_HNSW_VECTOR_DIM}."
        )

    rendered = raw_sql.replace("__EMBEDDING_DIM__", str(dim))
    rendered = rendered.replace("__HNSW_INDEX_BLOCK__", hnsw_block)
    return rendered


def apply_schema(
    conn: Any,
    embedding_dim: int = 768,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> None:
    """Exécute la migration initiale dans une transaction PostgreSQL atomique."""
    sql_script = render_init_sql(embedding_dim=embedding_dim, schema_path=schema_path)
    try:
        with conn.transaction():
            conn.execute(sql_script)
    except Exception as exc:
        raise SinkError(f"Échec de l'initialisation du schéma PostgreSQL : {exc}") from exc
