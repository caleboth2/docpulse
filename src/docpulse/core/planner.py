"""Moteur de décision différentielle (Diff Engine) pour synchronisation incrémentale."""

from collections.abc import Mapping, Sequence

from docpulse.core.models import (
    DocumentStatus,
    SourceItem,
    StoredDocument,
    SyncAction,
    SyncDecision,
    SyncReport,
)


def plan_sync(
    scanned_items: Sequence[SourceItem],
    stored_documents: Mapping[str, StoredDocument],
) -> list[SyncDecision]:
    """Calcule la décision de synchronisation pour chaque document détecté ou connu."""
    decisions: list[SyncDecision] = []
    seen_uris: set[str] = set()

    for item in scanned_items:
        if item.source_uri in seen_uris:
            raise ValueError(f"URI dupliquée détectée dans le scan : {item.source_uri}")
        seen_uris.add(item.source_uri)

        stored = stored_documents.get(item.source_uri)

        if stored is None:
            decisions.append(
                SyncDecision(
                    source_uri=item.source_uri,
                    action=SyncAction.NEW,
                    source_item=item,
                    reason="Nouveau document absent du registre.",
                )
            )
            continue

        if stored.status == DocumentStatus.DELETED:
            decisions.append(
                SyncDecision(
                    source_uri=item.source_uri,
                    action=SyncAction.MODIFIED,
                    source_item=item,
                    stored_document=stored,
                    reason="Document réapparu après suppression antérieure.",
                )
            )
            continue

        if item.content_hash != stored.content_hash:
            decisions.append(
                SyncDecision(
                    source_uri=item.source_uri,
                    action=SyncAction.MODIFIED,
                    source_item=item,
                    stored_document=stored,
                    reason="Empreinte SHA-256 modifiée.",
                )
            )
            continue

        if stored.status == DocumentStatus.QUARANTINED:
            decisions.append(
                SyncDecision(
                    source_uri=item.source_uri,
                    action=SyncAction.UNCHANGED,
                    source_item=item,
                    stored_document=stored,
                    reason="Document en quarantaine avec SHA-256 inchangé (ignoré).",
                )
            )
            continue

        decisions.append(
            SyncDecision(
                source_uri=item.source_uri,
                action=SyncAction.UNCHANGED,
                source_item=item,
                stored_document=stored,
                reason="Empreinte SHA-256 identique.",
            )
        )

    for uri, stored in stored_documents.items():
        if uri not in seen_uris and stored.status != DocumentStatus.DELETED:
            decisions.append(
                SyncDecision(
                    source_uri=uri,
                    action=SyncAction.DELETED,
                    stored_document=stored,
                    reason="Fichier supprimé de la source.",
                )
            )

    decisions.sort(key=lambda decision: decision.source_uri)
    return decisions


def build_plan_report(
    decisions: Sequence[SyncDecision],
    dry_run: bool = False,
) -> SyncReport:
    """Agrège les décisions planifiées en un rapport chiffré."""
    scanned = sum(1 for d in decisions if d.source_item is not None)
    new_count = sum(1 for d in decisions if d.action == SyncAction.NEW)
    modified_count = sum(1 for d in decisions if d.action == SyncAction.MODIFIED)
    unchanged_count = sum(1 for d in decisions if d.action == SyncAction.UNCHANGED)
    deleted_count = sum(1 for d in decisions if d.action == SyncAction.DELETED)

    return SyncReport(
        dry_run=dry_run,
        scanned=scanned,
        new=new_count,
        modified=modified_count,
        unchanged=unchanged_count,
        deleted=deleted_count,
        decisions=list(decisions),
    )
