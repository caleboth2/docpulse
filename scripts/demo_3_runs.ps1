$ErrorActionPreference = "Stop"

Write-Host "`n[0/5] Préparation d'un environnement propre (PostgreSQL + corpus d'exemple)..." -ForegroundColor Cyan
docker compose up -d postgres | Out-Null
Start-Sleep -Seconds 2
docker compose exec -T postgres psql -U docpulse -d docpulse -c "DROP TABLE IF EXISTS document_chunks, source_documents CASCADE;" | Out-Null

Remove-Item -Path "data\input\*" -Exclude ".gitkeep" -ErrorAction SilentlyContinue
Copy-Item "examples\corpus\*" -Destination "data\input\"

Write-Host "`n[1/5] DRY-RUN : Prédiction du plan différentiel (0 écriture, 0 embedding)..." -ForegroundColor Yellow
docker compose run --rm worker sync --dry-run

Write-Host "`n[2/5] RUN 1 : Ingestion initiale (3 fichiers valides + 1 fichier corrompu isolé)..." -ForegroundColor Green
docker compose run --rm worker sync

Write-Host "`n[3/5] RUN 2 : Exécution immédiate sans changement (Preuve d'idempotence SHA-256)..." -ForegroundColor Green
docker compose run --rm worker sync

Write-Host "`n[4/5] RUN 3 : Mutation du dossier (1 fichier modifié, 1 fichier supprimé, 1 nouveau)..." -ForegroundColor Magenta
Add-Content -Path "data\input\politique_securite.md" -Value "`n## 3. Rotation des clés API`nRotation obligatoire tous les 90 jours."
Remove-Item -Path "data\input\guide_onboarding.md"
Set-Content -Path "data\input\note_architecture.md" -Value "# Architecture RAG`nFiltrage hybride par métadonnées JSONB." -Encoding UTF8
docker compose run --rm worker sync

Write-Host "`n[5/5] ÉTAT FINAL EN BASE (Vérification des documents actifs, quarantaine et chunks)..." -ForegroundColor Cyan
docker compose run --rm worker status

# Nettoyage du dossier temporaire data\input
Remove-Item -Path "data\input\*" -Exclude ".gitkeep" -ErrorAction SilentlyContinue