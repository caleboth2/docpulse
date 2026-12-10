"""Parseurs légers basés sur la bibliothèque standard pour Markdown et CSV."""

import csv
import re
from pathlib import Path

from docpulse.core.exceptions import ParseError
from docpulse.core.models import ParsedDocument, ParsedSection, SourceItem

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")


class MarkdownDocumentParser:
    """Extrait les fichiers Markdown en préservant la hiérarchie des titres."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir

    def supported_extensions(self) -> tuple[str, ...]:
        return (".md",)

    def parse(self, item: SourceItem) -> ParsedDocument:
        file_path = self.root_dir / item.source_uri
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ParseError(f"Encodage UTF-8 invalide pour '{item.source_uri}' : {exc}") from exc
        except OSError as exc:
            raise ParseError(f"Erreur de lecture sur '{item.source_uri}' : {exc}") from exc

        if not raw_text.strip():
            raise ParseError(f"Le document Markdown '{item.source_uri}' est vide.")

        sections = self._split_by_headings(raw_text)
        return ParsedDocument(
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            sections=sections,
            doc_metadata={"parser": "markdown"},
        )

    def _split_by_headings(self, text: str) -> list[ParsedSection]:
        """Découpe le document par niveaux de titres tout en conservant le fil d'Ariane."""
        sections: list[ParsedSection] = []
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []

        def flush_buffer() -> None:
            joined = "\n".join(buffer).strip()
            if joined:
                sections.append(
                    ParsedSection(
                        text=joined,
                        headings=[title for _, title in heading_stack],
                    )
                )
            buffer.clear()

        for line in text.splitlines():
            match = HEADING_PATTERN.match(line.strip())
            if match:
                flush_buffer()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
            else:
                buffer.append(line)

        flush_buffer()
        return sections


class CsvDocumentParser:
    """Extrait les fichiers CSV en préservant le nom des colonnes sur chaque ligne."""

    def __init__(self, root_dir: Path, rows_per_section: int = 25) -> None:
        self.root_dir = root_dir
        self.rows_per_section = rows_per_section

    def supported_extensions(self) -> tuple[str, ...]:
        return (".csv",)

    def parse(self, item: SourceItem) -> ParsedDocument:
        file_path = self.root_dir / item.source_uri
        try:
            raw_text = file_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ParseError(f"Encodage UTF-8 invalide pour '{item.source_uri}' : {exc}") from exc
        except OSError as exc:
            raise ParseError(f"Erreur de lecture sur '{item.source_uri}' : {exc}") from exc

        if not raw_text.strip():
            raise ParseError(f"Le fichier CSV '{item.source_uri}' est vide.")

        delimiter = self._detect_delimiter(raw_text)
        lines = raw_text.splitlines()

        try:
            reader = csv.DictReader(lines, delimiter=delimiter)
            if not reader.fieldnames:
                raise ParseError(f"En-têtes de colonnes absents dans '{item.source_uri}'.")

            formatted_rows: list[str] = []
            for row_idx, row in enumerate(reader, start=1):
                pairs = [
                    f"{col.strip()}: {(val or '').strip()}"
                    for col, val in row.items()
                    if col is not None and (val or "").strip()
                ]
                if pairs:
                    formatted_rows.append(f"Ligne {row_idx} | " + " ; ".join(pairs))
        except csv.Error as exc:
            raise ParseError(f"Syntaxe CSV invalide dans '{item.source_uri}' : {exc}") from exc

        if not formatted_rows:
            raise ParseError(f"Aucune ligne de données exploitable dans '{item.source_uri}'.")

        sections = [
            ParsedSection(
                text="\n".join(formatted_rows[i : i + self.rows_per_section]),
                sheet_name=file_path.stem,
            )
            for i in range(0, len(formatted_rows), self.rows_per_section)
        ]

        return ParsedDocument(
            source_uri=item.source_uri,
            content_hash=item.content_hash,
            sections=sections,
            doc_metadata={"parser": "csv", "delimiter": delimiter},
        )

    def _detect_delimiter(self, sample_text: str) -> str:
        """Détecte automatiquement ',' ou ';' sur les premières lignes."""
        sample = "\n".join(sample_text.splitlines()[:10])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            return dialect.delimiter
        except csv.Error:
            return ","
