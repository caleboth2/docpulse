"""Configuration globale du pipeline DocPulse pilotée par l'environnement."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres d'exécution configurables via variables d'environnement DOCPULSE_*."""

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
    chunk_max_chars: int = Field(
        default=1200,
        ge=200,
        le=16000,
        description="Taille maximale d'un chunk en caractères (fil d'Ariane inclus)",
    )
    chunk_overlap_chars: int = Field(
        default=150,
        ge=0,
        le=4000,
        description="Chevauchement en caractères entre deux chunks consécutifs",
    )
    enable_ocr: bool = Field(
        default=False,
        description="Active l'OCR pour les PDF scannés (désactivé par défaut)",
    )
    embedder_provider: Literal["mock", "ollama", "gemini"] = Field(
        default="mock",
        description="Fournisseur d'embeddings actif (mock, ollama, gemini)",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="URL du serveur Ollama local ou distant",
    )
    ollama_model: str = Field(
        default="nomic-embed-text",
        description="Modèle d'embedding utilisé avec Ollama",
    )
    gemini_model: str = Field(
        default="gemini-embedding-001",
        description="Modèle d'embedding utilisé avec l'API Google Gemini",
    )
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".xlsx", ".csv", ".md")
