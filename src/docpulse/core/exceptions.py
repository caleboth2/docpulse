"""Exceptions métier typées du pipeline DocPulse."""


class DocPulseError(Exception):
    """Exception racine pour toutes les erreurs contrôlées de DocPulse."""


class ScanError(DocPulseError):
    """Erreur lors de la lecture ou du parcours d'une source de fichiers."""


class ParseError(DocPulseError):
    """Erreur d'extraction sur un document spécifique (déclenche la quarantaine)."""


class ChunkingError(DocPulseError):
    """Erreur lors du découpage structurel d'un document extrait."""


class EmbeddingError(DocPulseError):
    """Erreur lors du calcul ou de la validation dimensionnelle des vecteurs."""


class SinkError(DocPulseError):
    """Erreur d'écriture ou de transaction vers le stockage cible."""
