"""Chunking hiérarchique déterministe avec préservation du contexte structurel."""

from typing import Any

from docpulse.core.exceptions import ChunkingError
from docpulse.core.models import (
    DocumentChunk,
    ParsedDocument,
    ParsedSection,
    compute_chunk_id,
    compute_document_id,
)


class HierarchicalDocumentChunker:
    """Découpe un ParsedDocument en respectant ses sections, titres et tableaux."""

    def __init__(
        self,
        max_chars: int = 1200,
        overlap_chars: int = 150,
        use_docling_chunker: bool = False,
        docling_chunker: Any | None = None,
    ) -> None:
        if max_chars < 100:
            raise ValueError("max_chars doit être supérieur ou égal à 100.")
        if overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("overlap_chars doit être compris entre 0 et max_chars - 1.")

        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.use_docling_chunker = use_docling_chunker
        self._docling_chunker = docling_chunker

    def chunk(self, document: ParsedDocument) -> list[DocumentChunk]:
        """Produit une liste ordonnée et déterministe de DocumentChunk."""
        doc_id = compute_document_id(document.source_uri)
        raw_entries: list[tuple[str, dict[str, Any]]] = []

        if self.use_docling_chunker and "_docling_doc" in document.doc_metadata:
            raw_entries = self._chunk_with_docling(document)
        else:
            for section in document.sections:
                section_slices = self._chunk_section(section)
                for text_slice in section_slices:
                    meta = self._build_section_metadata(section)
                    raw_entries.append((text_slice, meta))

        if not raw_entries:
            raise ChunkingError(f"Aucun segment valide généré pour '{document.source_uri}'.")

        total_chunks = len(raw_entries)
        chunks: list[DocumentChunk] = []

        for idx, (content, section_meta) in enumerate(raw_entries):
            chunk_id = compute_chunk_id(
                source_uri=document.source_uri,
                content_hash=document.content_hash,
                chunk_index=idx,
            )
            full_metadata: dict[str, Any] = {
                "source_uri": document.source_uri,
                "chunk_index": idx,
                "total_chunks": total_chunks,
                **section_meta,
            }
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    source_uri=document.source_uri,
                    chunk_index=idx,
                    content=content,
                    metadata=full_metadata,
                )
            )

        return chunks

    def _build_context_prefix(self, section: ParsedSection) -> str:
        """Construit le fil d'Ariane injecté en tête de chaque segment."""
        if section.headings:
            breadcrumb = " > ".join(section.headings)
            return f"[{breadcrumb}]\n"
        if section.sheet_name:
            return f"[Feuille: {section.sheet_name}]\n"
        return ""

    def _build_section_metadata(self, section: ParsedSection) -> dict[str, Any]:
        """Extrait les métadonnées structurelles non nulles de la section."""
        meta: dict[str, Any] = {}
        if section.headings:
            meta["headings"] = list(section.headings)
        if section.page_number is not None:
            meta["page_number"] = section.page_number
        if section.sheet_name is not None:
            meta["sheet_name"] = section.sheet_name
        return meta

    def _chunk_section(self, section: ParsedSection) -> list[str]:
        """Découpe une section unique sans jamais la mélanger avec d'autres sections."""
        cleaned_text = section.text.strip()
        if not cleaned_text:
            return []

        prefix = self._build_context_prefix(section)
        effective_budget = max(50, self.max_chars - len(prefix))
        effective_overlap = min(self.overlap_chars, effective_budget // 2)

        units = self._split_into_atomic_units(cleaned_text, effective_budget)
        packed_bodies = self._pack_units_with_overlap(units, effective_budget, effective_overlap)

        return [f"{prefix}{body}".strip() for body in packed_bodies if body.strip()]

    def _split_into_atomic_units(self, text: str, budget: int) -> list[str]:
        """Décompose un texte selon ses frontières naturelles (paragraphes -> lignes -> mots)."""
        units: list[str] = []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        for paragraph in paragraphs:
            if len(paragraph) <= budget:
                units.append(paragraph)
                continue

            lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
            for line in lines:
                if len(line) <= budget:
                    units.append(line)
                else:
                    units.extend(self._split_long_line(line, budget))

        return units

    def _split_long_line(self, line: str, budget: int) -> list[str]:
        """Découpe une ligne très longue sur les espaces ou par tranche stricte."""
        words = line.split(" ")
        parts: list[str] = []
        current = ""

        for word in words:
            if not word:
                continue
            if len(word) > budget:
                if current:
                    parts.append(current)
                    current = ""
                for start in range(0, len(word), budget):
                    parts.append(word[start : start + budget])
                continue

            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= budget:
                current = candidate
            else:
                parts.append(current)
                current = word

        if current:
            parts.append(current)
        return parts

    def _pack_units_with_overlap(
        self,
        units: list[str],
        budget: int,
        overlap: int,
    ) -> list[str]:
        """Assemble les unités atomiques jusqu'au budget en conservant un chevauchement."""
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for unit in units:
            separator_len = 1 if current_parts else 0
            if current_len + separator_len + len(unit) <= budget:
                current_parts.append(unit)
                current_len += separator_len + len(unit)
                continue

            closed_chunk = "\n".join(current_parts).strip()
            if closed_chunk:
                chunks.append(closed_chunk)

            if overlap > 0 and closed_chunk:
                tail = self._extract_clean_tail(closed_chunk, overlap)
                if tail and len(tail) + 1 + len(unit) <= budget:
                    current_parts = [tail, unit]
                    current_len = len(tail) + 1 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)

        if current_parts:
            final_chunk = "\n".join(current_parts).strip()
            if final_chunk:
                chunks.append(final_chunk)

        return chunks

    def _extract_clean_tail(self, text: str, overlap: int) -> str:
        """Extrait la fin du chunk précédent en évitant de couper un mot en deux."""
        if len(text) <= overlap:
            return text
        raw_tail = text[-overlap:]
        first_space = raw_tail.find(" ")
        if 0 < first_space < len(raw_tail) - 1:
            return raw_tail[first_space + 1 :].strip()
        return raw_tail.strip()

    def _chunk_with_docling(self, document: ParsedDocument) -> list[tuple[str, dict[str, Any]]]:
        """Délègue optionnellement le découpage au HybridChunker natif de Docling."""
        dl_doc = document.doc_metadata["_docling_doc"]
        chunker = self._docling_chunker
        if chunker is None:
            try:
                from docling.chunking import HybridChunker
            except ImportError as exc:
                raise ChunkingError(
                    "HybridChunker indisponible. Installez 'docling[feat-chunking]'."
                ) from exc
            chunker = HybridChunker(merge_peers=True)

        entries: list[tuple[str, dict[str, Any]]] = []
        try:
            for dl_chunk in chunker.chunk(dl_doc=dl_doc):
                enriched = chunker.contextualize(chunk=dl_chunk).strip()
                if not enriched:
                    continue
                meta: dict[str, Any] = {}
                headings = getattr(getattr(dl_chunk, "meta", None), "headings", None)
                if headings:
                    meta["headings"] = list(headings)
                entries.append((enriched, meta))
        except Exception as exc:
            raise ChunkingError(
                f"Échec du HybridChunker Docling sur '{document.source_uri}' : {exc}"
            ) from exc

        return entries
