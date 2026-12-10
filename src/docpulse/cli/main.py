"""Interface en ligne de commande (CLI) officielle de DocPulse."""

import json
from pathlib import Path
from typing import Annotated, Any

import typer

from docpulse import __version__
from docpulse.connectors.local import LocalDirectoryScanner
from docpulse.core.chunker import HierarchicalDocumentChunker
from docpulse.core.config import Settings
from docpulse.core.engine import SyncEngine
from docpulse.core.exceptions import DocPulseError
from docpulse.core.interfaces import Embedder
from docpulse.core.models import SyncAction, SyncReport
from docpulse.embedders.gemini import GeminiEmbedder
from docpulse.embedders.mock import DeterministicMockEmbedder
from docpulse.embedders.ollama import OllamaEmbedder
from docpulse.parsers.router import CompositeDocumentParser
from docpulse.sinks.pgvector import PostgresPgvectorSink

app = typer.Typer(
    name="docpulse",
    help="Moteur ETL incrémental et idempotent pour bases documentaires RAG.",
    no_args_is_help=True,
    add_completion=False,
)


def build_embedder(settings: Settings, provider: str) -> Embedder:
    """Instancie le fournisseur d'embeddings configuré."""
    normalized = provider.strip().lower()
    if normalized == "mock":
        return DeterministicMockEmbedder(
            dimension=settings.embedding_dim,
            batch_size=settings.batch_size,
        )
    if normalized == "ollama":
        return OllamaEmbedder(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            dimension=settings.embedding_dim,
            batch_size=settings.batch_size,
        )
    if normalized == "gemini":
        return GeminiEmbedder(
            model=settings.gemini_model,
            dimension=settings.embedding_dim,
            batch_size=settings.batch_size,
        )
    raise DocPulseError(
        f"Fournisseur d'embeddings inconnu : '{provider}'. Choix valides : mock, ollama, gemini."
    )


def build_runtime(
    settings: Settings,
    source_dir: Path,
    embedder_provider: str,
    enable_ocr: bool,
) -> tuple[SyncEngine, Any]:
    """Assemble le moteur de synchronisation et son stockage cible."""
    sink = PostgresPgvectorSink(
        database_url=settings.database_url,
        embedding_dim=settings.embedding_dim,
    )
    embedder = build_embedder(settings, embedder_provider)
    engine = SyncEngine(
        scanner=LocalDirectoryScanner(
            root_dir=source_dir,
            allowed_extensions=settings.allowed_extensions,
        ),
        parser=CompositeDocumentParser.create_default(
            root_dir=source_dir,
            enable_ocr=enable_ocr,
        ),
        chunker=HierarchicalDocumentChunker(
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
        ),
        embedder=embedder,
        sink=sink,
    )
    return engine, sink


def _format_human_report(report: SyncReport, source_dir: Path) -> str:
    """Formate un rapport lisible et structuré pour le terminal."""
    mode = "SIMULATION (--dry-run)" if report.dry_run else "SYNCHRONISATION EXÉCUTÉE"
    lines = [
        f"=== DocPulse v{__version__} | {mode} ===",
        f"Source        : {source_dir}",
        f"Scannés       : {report.scanned}",
        f"Nouveaux      : {report.new}",
        f"Modifiés      : {report.modified}",
        f"Inchangés     : {report.unchanged}",
        f"Supprimés     : {report.deleted}",
        f"Quarantaine   : {report.quarantined}",
        f"Chunks écrits : {report.chunks_upserted}",
    ]

    actionable = [d for d in report.decisions if d.action != SyncAction.UNCHANGED]
    if actionable:
        lines.append("\nDétail des opérations :")
        for decision in actionable:
            tag = f"[{decision.action.value:<11}]"
            lines.append(f"  {tag} {decision.source_uri} — {decision.reason}")

    return "\n".join(lines)


@app.command("version")
def version_cmd() -> None:
    """Affiche la version installée de DocPulse."""
    typer.echo(f"docpulse {__version__}")


@app.command("init-db")
def init_db_cmd(
    database_url: Annotated[
        str | None,
        typer.Option(
            "--database-url", help="URL PostgreSQL cible (surcharge DOCPULSE_DATABASE_URL)"
        ),
    ] = None,
) -> None:
    """Initialise ou vérifie le schéma PostgreSQL + pgvector de manière idempotente."""
    settings = Settings()
    effective_url = database_url or settings.database_url
    sink = PostgresPgvectorSink(
        database_url=effective_url,
        embedding_dim=settings.embedding_dim,
    )
    try:
        with sink:
            sink.initialize()
        typer.echo(f"Schéma PostgreSQL + pgvector prêt (dimension={settings.embedding_dim}).")
    except DocPulseError as exc:
        typer.echo(f"Erreur : {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("sync")
def sync_cmd(
    source_dir: Annotated[
        Path | None,
        typer.Option("--source-dir", "-s", help="Dossier racine des documents à synchroniser"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Calcule le diff sans écrire ni appeler l'embedder"),
    ] = False,
    embedder: Annotated[
        str | None,
        typer.Option("--embedder", "-e", help="Fournisseur d'embeddings : mock, ollama, gemini"),
    ] = None,
    ocr: Annotated[
        bool | None,
        typer.Option("--ocr/--no-ocr", help="Active ou désactive l'OCR sur les PDF scannés"),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json-output", help="Émet uniquement le rapport JSON sur stdout"),
    ] = False,
) -> None:
    """Synchronise de façon incrémentale un dossier documentaire vers pgvector."""
    settings = Settings()
    effective_dir = source_dir or settings.source_dir
    effective_embedder = embedder or settings.embedder_provider
    effective_ocr = settings.enable_ocr if ocr is None else ocr

    try:
        engine, sink = build_runtime(
            settings=settings,
            source_dir=effective_dir,
            embedder_provider=effective_embedder,
            enable_ocr=effective_ocr,
        )
        with sink:
            if not dry_run:
                sink.initialize()
            report = engine.run(dry_run=dry_run)
    except DocPulseError as exc:
        typer.echo(f"Erreur : {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        typer.echo(_format_human_report(report, effective_dir))


@app.command("status")
def status_cmd(
    json_output: Annotated[
        bool,
        typer.Option("--json-output", help="Émet les métriques au format JSON"),
    ] = False,
) -> None:
    """Affiche l'état d'indexation de la base et les fichiers en quarantaine."""
    settings = Settings()
    sink = PostgresPgvectorSink(
        database_url=settings.database_url,
        embedding_dim=settings.embedding_dim,
    )
    try:
        with sink:
            stats = sink.get_index_stats()
    except DocPulseError as exc:
        typer.echo(f"Erreur : {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(json.dumps(stats, indent=2, ensure_ascii=False))
        return

    typer.echo("=== État de l'index DocPulse ===")
    typer.echo(f"Documents actifs      : {stats['active']}")
    typer.echo(f"Documents quarantaine : {stats['quarantined']}")
    typer.echo(f"Documents supprimés   : {stats['deleted']}")
    typer.echo(f"Chunks indexés        : {stats['total_chunks']}")

    if stats["quarantined_items"]:
        typer.echo("\nFichiers en quarantaine :")
        for item in stats["quarantined_items"]:
            typer.echo(f"  - {item['source_uri']} : {item['error_message']}")


@app.command("purge-quarantine")
def purge_quarantine_cmd() -> None:
    """Purge les documents en quarantaine pour autoriser une nouvelle tentative."""
    settings = Settings()
    sink = PostgresPgvectorSink(
        database_url=settings.database_url,
        embedding_dim=settings.embedding_dim,
    )
    try:
        with sink:
            deleted_rows = sink.purge_quarantined()
        typer.echo(f"{deleted_rows} document(s) retiré(s) de la quarantaine.")
    except DocPulseError as exc:
        typer.echo(f"Erreur : {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
