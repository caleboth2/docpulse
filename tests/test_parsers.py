from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from docpulse.connectors.local import compute_file_sha256
from docpulse.core.exceptions import ParseError
from docpulse.core.interfaces import DocumentParser
from docpulse.core.models import SourceItem
from docpulse.parsers.docling_adapter import DoclingDocumentParser
from docpulse.parsers.router import CompositeDocumentParser


def _make_item(root: Path, rel_uri: str) -> SourceItem:
    full_path = root / rel_uri
    return SourceItem(
        source_uri=rel_uri,
        content_hash=compute_file_sha256(full_path),
        size_bytes=full_path.stat().st_size,
        modified_at=datetime.now(UTC),
    )


def test_composite_parser_satisfies_protocol(tmp_path: Path) -> None:
    router = CompositeDocumentParser.create_default(root_dir=tmp_path)
    assert isinstance(router, DocumentParser)
    assert router.supported_extensions() == (".csv", ".docx", ".md", ".pdf", ".xlsx")


def test_markdown_parser_preserves_heading_hierarchy(tmp_path: Path) -> None:
    md_file = tmp_path / "architecture.md"
    md_file.write_text(
        "# Vue globale\nIntro.\n## Base de données\nPostgreSQL.\n## Réseau\nVPC.",
        encoding="utf-8",
    )

    router = CompositeDocumentParser.create_default(root_dir=tmp_path)
    parsed = router.parse(_make_item(tmp_path, "architecture.md"))

    assert len(parsed.sections) == 3
    assert parsed.sections[0].headings == ["Vue globale"]
    assert parsed.sections[1].headings == ["Vue globale", "Base de données"]
    assert parsed.sections[2].headings == ["Vue globale", "Réseau"]


def test_csv_parser_detects_semicolon_and_preserves_headers(tmp_path: Path) -> None:
    csv_file = tmp_path / "budgets.csv"
    csv_file.write_text(
        "departement;montant_xaf;statut\nIT;1500000;VALIDÉ\nRH;450000;EN_COURS\n",
        encoding="utf-8",
    )

    router = CompositeDocumentParser.create_default(root_dir=tmp_path)
    parsed = router.parse(_make_item(tmp_path, "budgets.csv"))

    assert len(parsed.sections) == 1
    assert parsed.doc_metadata["delimiter"] == ";"
    assert "departement: IT ; montant_xaf: 1500000 ; statut: VALIDÉ" in parsed.sections[0].text


def test_corrupt_and_empty_files_raise_parse_error_without_crashing(tmp_path: Path) -> None:
    empty_pdf = tmp_path / "vide.pdf"
    empty_pdf.write_bytes(b"")

    bad_utf8_csv = tmp_path / "corrompu.csv"
    bad_utf8_csv.write_bytes(b"\xff\xfe\xfd\x00invalid_bytes")

    router = CompositeDocumentParser.create_default(root_dir=tmp_path)

    with pytest.raises(ParseError, match="0 octet"):
        router.parse(_make_item(tmp_path, "vide.pdf"))

    with pytest.raises(ParseError, match="UTF-8"):
        router.parse(_make_item(tmp_path, "corrompu.csv"))


def test_docling_adapter_with_fake_converter_and_empty_scan_quarantine(tmp_path: Path) -> None:
    pdf_path = tmp_path / "rapport.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 fake binary")
    item = _make_item(tmp_path, "rapport.pdf")

    class FakeDoclingConverter:
        def __init__(self, output_md: str) -> None:
            self.output_md = output_md

        def convert(self, path: Path) -> SimpleNamespace:
            fake_doc = SimpleNamespace(export_to_markdown=lambda: self.output_md)
            return SimpleNamespace(document=fake_doc)

    # 1. Cas nominal : extraction réussie et stockage du DoclingDocument
    parser_ok = DoclingDocumentParser(
        root_dir=tmp_path,
        converter=FakeDoclingConverter("## Résumé\nChiffre d'affaires en hausse."),
    )
    parsed = parser_ok.parse(item)
    assert "Chiffre d'affaires en hausse." in parsed.sections[0].text
    assert "_docling_doc" in parsed.doc_metadata

    # 2. Cas PDF scanné sans texte : doit lever ParseError pour mise en quarantaine
    parser_empty = DoclingDocumentParser(
        root_dir=tmp_path,
        converter=FakeDoclingConverter("   \n  "),
    )
    with pytest.raises(ParseError, match="Aucun texte extractible"):
        parser_empty.parse(item)
