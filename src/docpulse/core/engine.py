"""Orchestrateur principal exécutant la synchronisation incrémentale de bout en bout."""

from datetime import UTC, datetime

from docpulse.core.exceptions import ChunkingError, ParseError
from docpulse.core.interfaces import (
    DocumentChunker,
    DocumentParser,
    Embedder,
    SourceScanner,
    VectorSink,
)
from docpulse.core.models import (
    DocumentChunk,
    SyncAction,
    SyncDecision,
    SyncReport,
)
from docpulse.core.planner import build_plan_report, plan_sync


class SyncEngine:
    """Coordonne le scan, le diff, le parsing isolé, la vectorisation et l'upsert."""

    def __init__(
        self,
        scanner: SourceScanner,
        parser: DocumentParser,
        chunker: DocumentChunker,
        embedder: Embedder,
        sink: VectorSink,
    ) -> None:
        self.scanner = scanner
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.sink = sink

    def run(self, dry_run: bool = False) -> SyncReport:
        """Exécute un cycle complet de synchronisation et retourne un rapport chiffré."""
        started_at = datetime.now(UTC)
        scanned_items = self.scanner.scan()
        stored_documents = self.sink.get_stored_documents()
        planned_decisions = plan_sync(
            scanned_items=scanned_items,
            stored_documents=stored_documents,
        )

        if dry_run:
            report = build_plan_report(planned_decisions, dry_run=True)
            return report.model_copy(update={"started_at": started_at})

        new_count = 0
        modified_count = 0
        unchanged_count = 0
        deleted_count = 0
        quarantined_count = 0
        chunks_upserted = 0
        final_decisions: list[SyncDecision] = []

        for decision in planned_decisions:
            if decision.action == SyncAction.UNCHANGED:
                unchanged_count += 1
                final_decisions.append(decision)
                continue

            if decision.action == SyncAction.DELETED:
                self.sink.delete_document(decision.source_uri)
                deleted_count += 1
                final_decisions.append(decision)
                continue

            item = decision.source_item
            if item is None:
                continue

            try:
                parsed_doc = self.parser.parse(item)
                raw_chunks = self.chunker.chunk(parsed_doc)
                texts = [chunk.content for chunk in raw_chunks]
                vectors = self.embedder.embed_texts(texts)

                embedded_chunks: list[DocumentChunk] = [
                    chunk.model_copy(update={"embedding": vec})
                    for chunk, vec in zip(raw_chunks, vectors, strict=True)
                ]
                self.sink.upsert_document(item, embedded_chunks)

                if decision.action == SyncAction.NEW:
                    new_count += 1
                else:
                    modified_count += 1

                chunks_upserted += len(embedded_chunks)
                final_decisions.append(decision)

            except (ParseError, ChunkingError) as exc:
                self.sink.mark_quarantined(item, str(exc))
                quarantined_count += 1
                final_decisions.append(
                    SyncDecision(
                        source_uri=item.source_uri,
                        action=SyncAction.QUARANTINED,
                        source_item=item,
                        stored_document=decision.stored_document,
                        reason=str(exc),
                    )
                )

        return SyncReport(
            started_at=started_at,
            dry_run=False,
            scanned=len(scanned_items),
            new=new_count,
            modified=modified_count,
            unchanged=unchanged_count,
            deleted=deleted_count,
            quarantined=quarantined_count,
            chunks_upserted=chunks_upserted,
            decisions=final_decisions,
        )
