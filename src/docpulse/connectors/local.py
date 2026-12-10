"""Connecteur de système de fichiers local avec calcul SHA-256 en streaming."""

import hashlib
from datetime import UTC, datetime
from pathlib import Path

from docpulse.core.exceptions import ScanError
from docpulse.core.models import SourceItem

IGNORED_PREFIXES = ("~$", ".~lock.")


def compute_file_sha256(file_path: Path) -> str:
    """Calcule l'empreinte SHA-256 d'un fichier en streaming sans saturation RAM."""
    try:
        with file_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        return digest.hexdigest()
    except OSError as exc:
        raise ScanError(f"Impossible de lire le fichier '{file_path}' : {exc}") from exc


class LocalDirectoryScanner:
    """Parcourt récursivement un répertoire local et produit des SourceItem normalisés."""

    def __init__(
        self,
        root_dir: Path,
        allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".xlsx", ".csv", ".md"),
    ) -> None:
        self.root_dir = root_dir
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)

    def _is_ignored_path(self, relative_path: Path) -> bool:
        """Ignore les fichiers/dossiers cachés et les fichiers verrous temporaires Office."""
        for part in relative_path.parts:
            if part.startswith(".") or part.startswith(IGNORED_PREFIXES):
                return True
        return False

    def scan(self) -> list[SourceItem]:
        """Scanne le répertoire cible et retourne les éléments triés par URI POSIX."""
        if not self.root_dir.exists():
            raise ScanError(f"Le répertoire source n'existe pas : {self.root_dir}")
        if not self.root_dir.is_dir():
            raise ScanError(f"Le chemin source n'est pas un répertoire : {self.root_dir}")

        resolved_root = self.root_dir.resolve()
        items: list[SourceItem] = []

        try:
            candidates = sorted(resolved_root.rglob("*"))
        except OSError as exc:
            raise ScanError(f"Erreur lors du parcours de '{resolved_root}' : {exc}") from exc

        for candidate in candidates:
            if candidate.is_symlink() or not candidate.is_file():
                continue

            relative_path = candidate.relative_to(resolved_root)
            if self._is_ignored_path(relative_path):
                continue

            if candidate.suffix.lower() not in self.allowed_extensions:
                continue

            try:
                stat = candidate.stat()
            except OSError as exc:
                raise ScanError(
                    f"Impossible de lire les métadonnées de '{candidate}' : {exc}"
                ) from exc

            content_hash = compute_file_sha256(candidate)
            modified_at = datetime.fromtimestamp(stat.st_mtime, tz=UTC)

            items.append(
                SourceItem(
                    source_uri=relative_path.as_posix(),
                    content_hash=content_hash,
                    size_bytes=stat.st_size,
                    modified_at=modified_at,
                )
            )

        items.sort(key=lambda item: item.source_uri)
        return items
