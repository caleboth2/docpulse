# DocPulse

[![CI](https://github.com/caleboth2/docpulse/actions/workflows/ci.yml/badge.svg)](https://github.com/caleboth2/docpulse/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Moteur ETL incrémental et idempotent pour bases documentaires RAG.**

`DocPulse` agit comme un `rsync` déterministe pour vos pipelines RAG : il surveille un répertoire documentaire, calcule l'empreinte SHA-256 en streaming de chaque fichier et ne ré-extrait, ne re-vectorise et ne met à jour dans **PostgreSQL + `pgvector`** que le strict delta (`NEW`, `MODIFIED`, `DELETED`), tout en isolant les fichiers corrompus (`QUARANTINED`).

---

## Pourquoi DocPulse ?

La majorité des pipelines d'ingestion RAG ré-indexent l'intégralité des documents à chaque exécution ou laissent des vecteurs orphelins lorsqu'un fichier est modifié ou supprimé :

- **Zero calcul inutile (Idempotence SHA-256) :** Un fichier inchangé consomme `0` token d'embedding et `0` écriture SQL.
- **Mises à jour atomiques (ACID) :** Lorsqu'un document évolue, ses anciens chunks sont purgés et remplacés dans une transaction PostgreSQL unique (`BEGIN ... COMMIT`). En cas de crash réseau en plein milieu, l'index reste cohérent.
- **Zéro chunk fantôme :** La suppression d'un fichier source déclenche sa purge immédiate via contrainte `ON DELETE CASCADE`.
- **Isolation des pannes (`QUARANTINED`) :** Un PDF vide, chiffré ou corrompu est consigné en base sans bloquer les autres documents du lot (tout en conservant ses anciens chunks valides s'il existait déjà).
- **Architecture hexagonale (`Protocol`) :** Le cœur métier ne dépend d'aucun fournisseur. Branchez `Mock`, `Ollama` (local) ou `Gemini` (`gemini-embedding-001` avec normalisation L2 Matryoshka), ou implémentez votre propre `VectorSink` (Qdrant, Pinecone, etc.).

---

## Architecture du flux différentiel

```mermaid
flowchart TD
    A[Dossier Source<br/>PDF, DOCX, XLSX, CSV, MD] --> B[LocalDirectoryScanner<br/>Hash SHA-256 en streaming]
    C[(PostgreSQL<br/>source_documents)] --> D[SyncPlanner<br/>Diff Engine O(N)]
    B --> D

    D -->|Hash identique| E[UNCHANGED<br/>Ignoré - 0 coût]
    D -->|Absent du disque| F[DELETED<br/>Purge ON DELETE CASCADE]
    D -->|NEW ou MODIFIED| G[CompositeDocumentParser<br/>Docling / CSV / Markdown]

    G -->|ParseError| H[QUARANTINED<br/>Isolé sans bloquer le lot]
    G -->|ParsedDocument| I[HierarchicalDocumentChunker<br/>Fil d'Ariane + UUIDv5]
    I --> J[Batch Embedder<br/>Mock / Ollama / Gemini + Retries]
    J --> K[(PostgresPgvectorSink<br/>Upsert Transactionnel ACID)]