from datetime import UTC, datetime
from pathlib import Path

import pytest

from docpulse.connectors.local import LocalDirectoryScanner
from docpulse.core.exceptions import ScanError
from docpulse.core.interfaces import SourceScanner
from docpulse.core.models import (
    DocumentStatus,
    SourceItem,
    StoredDocument,
    SyncAction,
    compute_document_id,
)
from docpulse.core.planner import build_plan_report, plan_sync


def test_scanner_implements_protocol_and_filters_files(tmp_path: Path) -> None:
    sub = tmp_path / "finance"
    sub.mkdir()
    (sub / "bilan.pdf").write_bytes(b"%PDF-1.4 contenu test")
    (tmp_path / "notes.md").write_text("# Titre\nTexte", encoding="utf-8")

    # Fichiers qui doivent être ignorés
    (sub / "~$bilan.docx").write_bytes(b"verrou office")
    (tmp_path / ".hidden.pdf").write_bytes(b"fichier cache")
    (tmp_path / "image.png").write_bytes(b"extension non autorisee")
    hidden_dir = tmp_path / ".git"
    hidden_dir.mkdir()
    (hidden_dir / "config.md").write_text("ignore", encoding="utf-8")

    scanner = LocalDirectoryScanner(root_dir=tmp_path)
    assert isinstance(scanner, SourceScanner)

    items = scanner.scan()
    uris = [item.source_uri for item in items]

    assert uris == ["finance/bilan.pdf", "notes.md"]
    assert all(len(item.content_hash) == 64 for item in items)


def test_scanner_raises_scan_error_on_missing_directory(tmp_path: Path) -> None:
    scanner = LocalDirectoryScanner(root_dir=tmp_path / "inexistant")
    with pytest.raises(ScanError):
        scanner.scan()


def test_planner_detects_new_modified_unchanged_and_deleted(tmp_path: Path) -> None:
    (tmp_path / "unchanged.md").write_text("contenu stable", encoding="utf-8")
    (tmp_path / "modified.md").write_text("nouvelle version v2", encoding="utf-8")
    (tmp_path / "brand_new.csv").write_text("col1,col2\n1,2", encoding="utf-8")

    scanner = LocalDirectoryScanner(root_dir=tmp_path)
    scanned_items = scanner.scan()
    by_uri = {item.source_uri: item for item in scanned_items}

    now = datetime.now(UTC)
    stored_docs = {
        "unchanged.md": StoredDocument(
            id=compute_document_id("unchanged.md"),
            source_uri="unchanged.md",
            content_hash=by_uri["unchanged.md"].content_hash,
            status=DocumentStatus.ACTIVE,
            version=1,
            last_synced_at=now,
        ),
        "modified.md": StoredDocument(
            id=compute_document_id("modified.md"),
            source_uri="modified.md",
            content_hash="0" * 64,
            status=DocumentStatus.ACTIVE,
            version=1,
            last_synced_at=now,
        ),
        "deleted.pdf": StoredDocument(
            id=compute_document_id("deleted.pdf"),
            source_uri="deleted.pdf",
            content_hash="f" * 64,
            status=DocumentStatus.ACTIVE,
            version=2,
            last_synced_at=now,
        ),
    }

    decisions = plan_sync(scanned_items=scanned_items, stored_documents=stored_docs)
    actions_by_uri = {d.source_uri: d.action for d in decisions}

    assert actions_by_uri == {
        "brand_new.csv": SyncAction.NEW,
        "deleted.pdf": SyncAction.DELETED,
        "modified.md": SyncAction.MODIFIED,
        "unchanged.md": SyncAction.UNCHANGED,
    }

    report = build_plan_report(decisions, dry_run=True)
    assert report.dry_run is True
    assert report.scanned == 3
    assert report.new == 1
    assert report.modified == 1
    assert report.unchanged == 1
    assert report.deleted == 1


def test_planner_quarantine_behavior() -> None:
    now = datetime.now(UTC)
    same_hash = "a" * 64
    updated_hash = "b" * 64

    stored = {
        "corrupt.pdf": StoredDocument(
            id=compute_document_id("corrupt.pdf"),
            source_uri="corrupt.pdf",
            content_hash=same_hash,
            status=DocumentStatus.QUARANTINED,
            version=1,
            last_synced_at=now,
        )
    }

    # 1. Même hash -> reste ignoré (UNCHANGED)
    item_same = SourceItem(
        source_uri="corrupt.pdf",
        content_hash=same_hash,
        size_bytes=512,
        modified_at=now,
    )
    decisions_1 = plan_sync([item_same], stored)
    assert decisions_1[0].action == SyncAction.UNCHANGED

    # 2. Fichier réparé -> hash différent -> passe en MODIFIED pour ré-extraction
    item_fixed = SourceItem(
        source_uri="corrupt.pdf",
        content_hash=updated_hash,
        size_bytes=1024,
        modified_at=now,
    )
    decisions_2 = plan_sync([item_fixed], stored)
    assert decisions_2[0].action == SyncAction.MODIFIED
