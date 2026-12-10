"""Routeur multi-formats garantissant qu'aucun fichier corrompu ne bloque le lot."""

from pathlib import Path

from docpulse.core.exceptions import ParseError
from docpulse.core.interfaces import DocumentParser
from docpulse.core.models import ParsedDocument, SourceItem
from docpulse.parsers.docling_adapter import DoclingDocumentParser
from docpulse.parsers.lightweight import CsvDocumentParser, MarkdownDocumentParser


class CompositeDocumentParser:
    """Délègue chaque fichier au parseur spécialisé et normalise toutes les erreurs."""

    def __init__(self, root_dir: Path, parsers: list[DocumentParser]) -> None:
        self.root_dir = root_dir
        self._registry: dict[str, DocumentParser] = {}
        for parser in parsers:
            for ext in parser.supported_extensions():
                normalized_ext = ext.lower()
                if normalized_ext in self._registry:
                    raise ValueError(f"Extension enregistrée en double : {normalized_ext}")
                self._registry[normalized_ext] = parser

    @classmethod
    def create_default(
        cls,
        root_dir: Path,
        enable_ocr: bool = False,
    ) -> "CompositeDocumentParser":
        """Construit le routeur standard couvrant MD, CSV, PDF, DOCX et XLSX."""
        return cls(
            root_dir=root_dir,
            parsers=[
                MarkdownDocumentParser(root_dir=root_dir),
                CsvDocumentParser(root_dir=root_dir),
                DoclingDocumentParser(root_dir=root_dir, enable_ocr=enable_ocr),
            ],
        )

    def supported_extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._registry.keys()))

    def parse(self, item: SourceItem) -> ParsedDocument:
        if item.size_bytes == 0:
            raise ParseError(f"Fichier vide (0 octet) placé en quarantaine : '{item.source_uri}'.")

        ext = Path(item.source_uri).suffix.lower()
        parser = self._registry.get(ext)
        if parser is None:
            raise ParseError(f"Extension non prise en charge pour '{item.source_uri}' : '{ext}'.")

        try:
            return parser.parse(item)
        except ParseError:
            raise
        except Exception as exc:
            raise ParseError(
                f"Erreur inattendue lors du parsing de '{item.source_uri}' : {exc}"
            ) from exc
