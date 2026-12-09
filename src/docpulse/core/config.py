from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration globale du pipeline DocPulse pilotée par l'environnement."""

    model_config = SettingsConfigDict(
        env_prefix="DOCPULSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql://docpulse:docpulse@localhost:5432/docpulse",
        description="URL de connexion PostgreSQL cible",
    )
    source_dir: Path = Field(
        default=Path("./data/input"),
        description="Répertoire racine des documents à synchroniser",
    )
    embedding_dim: int = Field(
        default=768,
        ge=64,
        le=4096,
        description="Dimension des vecteurs d'embedding stockés en base",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        le=512,
        description="Taille des lots envoyés au modèle d'embedding",
    )
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".xlsx", ".csv", ".md")
