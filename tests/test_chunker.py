from types import SimpleNamespace

import pytest

from docpulse.core.chunker import HierarchicalDocumentChunker
from docpulse.core.interfaces import DocumentChunker
from docpulse.core.models import ParsedDocument, ParsedSection

HASH_V1 = "a" * 64
HASH_V2 = "b" * 64


def test_hierarchical_chunker_satisfies_protocol() -> None:
    chunker = HierarchicalDocumentChunker(max_chars=500, overlap_chars=50)
    assert isinstance(chunker, DocumentChunker)


def test_chunker_injects_breadcrumbs_and_respects_section_boundaries() -> None:
    doc = ParsedDocument(
        source_uri="manuel/securite.md",
        content_hash=HASH_V1,
        sections=[
            ParsedSection(
                text="Règle générale sur les accès VPN.",
                headings=["Politique IT", "Accès distant"],
                page_number=1,
            ),
            ParsedSection(
                text="Durée minimale de 16 caractères.",
                headings=["Politique IT", "Mots de passe"],
                page_number=2,
            ),
        ],
    )

    chunker = HierarchicalDocumentChunker(max_chars=500, overlap_chars=50)
    chunks = chunker.chunk(doc)

    assert len(chunks) == 2
    assert chunks[0].content.startswith("[Politique IT > Accès distant]\n")
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[0].metadata["total_chunks"] == 2

    assert chunks[1].content.startswith("[Politique IT > Mots de passe]\n")
    assert chunks[1].metadata["page_number"] == 2
    assert chunks[1].chunk_index == 1


def test_long_section_splits_with_overlap_and_retains_heading_on_all_parts() -> None:
    paragraphs = [
        f"Paragraphe numéro {i} contenant des détails contractuels." for i in range(1, 15)
    ]
    doc = ParsedDocument(
        source_uri="contrats/prestataire.pdf",
        content_hash=HASH_V1,
        sections=[
            ParsedSection(
                text="\n\n".join(paragraphs),
                headings=["Article 4", "Pénalités de retard"],
                page_number=4,
            )
        ],
    )

    chunker = HierarchicalDocumentChunker(max_chars=260, overlap_chars=40)
    chunks = chunker.chunk(doc)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.content.startswith("[Article 4 > Pénalités de retard]\n")
        assert len(chunk.content) <= 260


def test_chunk_ids_are_deterministic_and_change_when_hash_changes() -> None:
    section = ParsedSection(text="Ligne 1 | Col: Val", sheet_name="Factures_2026")
    doc_v1 = ParsedDocument(source_uri="data/export.csv", content_hash=HASH_V1, sections=[section])
    doc_v1_bis = ParsedDocument(
        source_uri="data/export.csv",
        content_hash=HASH_V1,
        sections=[section],
    )
    doc_v2 = ParsedDocument(source_uri="data/export.csv", content_hash=HASH_V2, sections=[section])

    chunker = HierarchicalDocumentChunker(max_chars=400, overlap_chars=40)
    c1 = chunker.chunk(doc_v1)
    c1_bis = chunker.chunk(doc_v1_bis)
    c2 = chunker.chunk(doc_v2)

    assert c1[0].content.startswith("[Feuille: Factures_2026]\n")
    assert c1[0].chunk_id == c1_bis[0].chunk_id
    assert c1[0].document_id == c2[0].document_id
    assert c1[0].chunk_id != c2[0].chunk_id


def test_optional_docling_hybrid_chunker_delegation() -> None:
    class FakeDoclingHybridChunker:
        def chunk(self, dl_doc: object) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(meta=SimpleNamespace(headings=["Chapitre 1"])),
                SimpleNamespace(meta=SimpleNamespace(headings=["Chapitre 2"])),
            ]

        def contextualize(self, chunk: SimpleNamespace) -> str:
            return f"{chunk.meta.headings[0]}\nContenu contextualisé."

    doc = ParsedDocument(
        source_uri="rapports/annuel.pdf",
        content_hash=HASH_V1,
        sections=[ParsedSection(text="Brut")],
        doc_metadata={"_docling_doc": object()},
    )

    chunker = HierarchicalDocumentChunker(
        use_docling_chunker=True,
        docling_chunker=FakeDoclingHybridChunker(),
    )
    chunks = chunker.chunk(doc)

    assert len(chunks) == 2
    assert chunks[0].metadata["headings"] == ["Chapitre 1"]
    assert "Contenu contextualisé." in chunks[1].content


def test_chunker_rejects_invalid_budget_configuration() -> None:
    with pytest.raises(ValueError):
        HierarchicalDocumentChunker(max_chars=50, overlap_chars=10)
    with pytest.raises(ValueError):
        HierarchicalDocumentChunker(max_chars=300, overlap_chars=300)
