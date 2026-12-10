"""Adaptateur Docling avec chargement paresseux et profil basse mémoire."""

from pathlib import Path
from typing import Any

from docpulse.core.exceptions import ParseError
from docpulse.core.models import ParsedDocument, ParsedSection, SourceItem


class DoclingDocumentParser:
    """Extrait PDF, DOCX et XLSX via Docling avec isolation stricte des erreurs."""

    def __init__(
        self,
        root_dir: Path,
        enable_ocr: bool = False,
        converter: Any | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.enable_ocr = enable_ocr
        self._converter = converter

    def supported_extensions(self) -> tuple[str, ...]:
        return (".pdf", ".docx", ".xlsx")

    def _get_converter(self) -> Any:
        """Initialise le DocumentConverter Docling uniquement au premier appel."""
        if self._converter is not None:
            return self._converter

        try:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
        except ImportError as exc:
            raise ParseError(
                "Dépendance 'docling' absente. Installez-la via : uv sync --extra docling"
            ) from exc

        pdf_options = PdfPipelineOptions(
            do_ocr=self.enable_ocr,
            do_table_structure=True,
        )
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            }
        )
        return self._converter

    def parse(self, item: SourceItem) -> ParsedDocument:
        file_path = self.root_dir / item.source_uri
        converter = self._get_converter()

        try:
            result = converter.convert(file_path)
            doc = result.document
            markdown_text = doc.export_to_markdown()
        except ParseError:
            raise
        except Exception as exc:
            raise ParseError(f"Échec d'extraction Docling sur '{item.source_uri}' : {exc}") from exc

        if not markdown_text or not markdown_text.strip():
            raise ParseError(
                f"Aucun texte extractible dans '{item.source_uri}' "
                "(fichier vide ou PDF scanné sans DOCPULSE_ENABLE_OCR=true)."
            )

        return ParsedDocument(
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            sections=[ParsedSection(text=markdown_text.strip())],
            doc_metadata={
                "parser": "docling",
                "ocr_enabled": self.enable_ocr,
                "_docling_doc": doc,
            },
        )
