"""Modèles de domaine immuables et identifiants déterministes pour DocPulse."""

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, field_validator

SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")


class SyncAction(StrEnum):
    """Décision calculée par le moteur de synchronisation pour une source."""

    NEW = "NEW"
    MODIFIED = "MODIFIED"
    UNCHANGED = "UNCHANGED"
    DELETED = "DELETED"
    QUARANTINED = "QUARANTINED"


class DocumentStatus(StrEnum):
    """État persistant d'un document dans le registre de contrôle."""

    ACTIVE = "ACTIVE"
    QUARANTINED = "QUARANTINED"
    DELETED = "DELETED"


def compute_document_id(source_uri: str) -> UUID:
    """Calcule un UUIDv5 déterministe et stable pour une URI source donnée."""
    normalized = source_uri.strip()
    if not normalized:
        raise ValueError("source_uri ne peut pas être vide.")
    return uuid5(NAMESPACE_URL, f"docpulse:doc:{normalized}")


def compute_chunk_id(source_uri: str, content_hash: str, chunk_index: int) -> UUID:
    """Calcule un UUIDv5 déterministe lié à la version exacte du contenu."""
    if chunk_index < 0:
        raise ValueError("chunk_index doit être supérieur ou égal à 0.")
    key = f"docpulse:chunk:{source_uri.strip()}:{content_hash}:{chunk_index}"
    return uuid5(NAMESPACE_URL, key)


class SourceItem(BaseModel):
    """Représentation d'un fichier détecté dans la source avant traitement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_uri: str = Field(..., min_length=1, description="Chemin relatif POSIX normalisé")
    content_hash: str = Field(..., description="Empreinte SHA-256 hexadécimale sur 64 caractères")
    size_bytes: int = Field(..., ge=0, description="Taille du fichier en octets")
    modified_at: datetime = Field(..., description="Horodatage UTC de dernière modification")

    @field_validator("source_uri")
    @classmethod
    def validate_posix_uri(cls, value: str) -> str:
        cleaned = value.strip().replace("\\", "/")
        if not cleaned:
            raise ValueError("source_uri ne peut pas être vide.")
        return cleaned

    @field_validator("content_hash")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not SHA256_PATTERN.match(normalized):
            raise ValueError("content_hash doit être un SHA-256 hexadécimal valide (64 chars).")
        return normalized

    @property
    def document_id(self) -> UUID:
        return compute_document_id(self.source_uri)


class StoredDocument(BaseModel):
    """État d'un document déjà enregistré dans PostgreSQL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    source_uri: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=64, max_length=64)
    status: DocumentStatus
    version: int = Field(default=1, ge=1)
    last_synced_at: datetime


class SyncDecision(BaseModel):
    """Résultat de la comparaison entre l'état disque et l'état en base."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_uri: str = Field(..., min_length=1)
    action: SyncAction
    source_item: SourceItem | None = None
    stored_document: StoredDocument | None = None
    reason: str = Field(default="")


class ParsedSection(BaseModel):
    """Bloc structurel extrait d'un document (page PDF, feuille Excel, section)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    sheet_name: str | None = Field(default=None)
    headings: list[str] = Field(default_factory=list)


class ParsedDocument(BaseModel):
    """Résultat complet de l'extraction d'un document prêt pour le chunking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_uri: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=64, max_length=64)
    sections: list[ParsedSection] = Field(..., min_length=1)
    doc_metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """Segment de texte prêt à être vectorisé et indexé de façon idempotente."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: UUID
    document_id: UUID
    source_uri: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    content: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = Field(default=None)

    @field_validator("content")
    @classmethod
    def validate_non_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le contenu d'un chunk ne peut pas être uniquement blanc.")
        return value


class SyncReport(BaseModel):
    """Rapport chiffré et auditable d'une exécution du pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dry_run: bool = False
    scanned: int = Field(default=0, ge=0)
    new: int = Field(default=0, ge=0)
    modified: int = Field(default=0, ge=0)
    unchanged: int = Field(default=0, ge=0)
    deleted: int = Field(default=0, ge=0)
    quarantined: int = Field(default=0, ge=0)
    chunks_upserted: int = Field(default=0, ge=0)
    decisions: list[SyncDecision] = Field(default_factory=list)
