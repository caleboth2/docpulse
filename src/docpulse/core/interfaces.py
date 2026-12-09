"""Contrats d'interfaces (Ports) découplant le moteur des adaptateurs techniques."""

from typing import Protocol, runtime_checkable

from docpulse.core.models import (
    DocumentChunk,
    ParsedDocument,
    SourceItem,
    StoredDocument,
)


@runtime_checkable
class SourceScanner(Protocol):
    """Contrat pour tout connecteur capable de lister et hacher des fichiers sources."""

    def scan(self) -> list[SourceItem]:
        """Parcourt la source et retourne la liste des éléments détectés."""
        ...


@runtime_checkable
class DocumentParser(Protocol):
    """Contrat pour tout extracteur de contenu structuré."""

    def supported_extensions(self) -> tuple[str, ...]:
        """Retourne les extensions prises en charge (ex: ('.pdf', '.docx'))."""
        ...

    def parse(self, item: SourceItem) -> ParsedDocument:
        """Extrait le contenu structuré ou lève ParseError si le fichier est illisible."""
        ...


@runtime_checkable
class DocumentChunker(Protocol):
    """Contrat pour toute stratégie de découpage en segments."""

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        """Découpe un document extrait en chunks déterministes."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Contrat pour tout fournisseur de représentations vectorielles."""

    @property
    def dimension(self) -> int:
        """Dimension fixe des vecteurs produits."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Transforme une liste de textes en vecteurs de dimension fixe."""
        ...


@runtime_checkable
class VectorSink(Protocol):
    """Contrat pour tout stockage cible gérant l'état et les vecteurs."""

    def initialize(self) -> None:
        """Crée les tables, extensions ou collections nécessaires si absentes."""
        ...

    def get_stored_documents(self) -> dict[str, StoredDocument]:
        """Retourne les documents connus indexés par source_uri."""
        ...

    def upsert_document(self, item: SourceItem, chunks: list[DocumentChunk]) -> None:
        """Insère ou remplace atomiquement un document et tous ses chunks."""
        ...

    def mark_quarantined(self, item: SourceItem, error_message: str) -> None:
        """Enregistre un document en quarantaine sans supprimer d'éventuels anciens chunks."""
        ...

    def delete_document(self, source_uri: str) -> None:
        """Supprime un document disparu et purge tous ses chunks associés."""
        ...
