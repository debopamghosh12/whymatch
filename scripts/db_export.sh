#!/usr/bin/env bash
# On the laptop (Git Bash): dump the local compose database (localhost:5433) to whymatch.dump
# in pg_dump custom format: schema, jobs with their embeddings, users, caches, applied migrations.
#   bash scripts/db_export.sh [output-file]
# pg_dump runs inside the local db container, so its version matches the server's (pg16)
# and no Postgres client is needed on Windows.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash: don't rewrite /tmp/... into a Windows path

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-whymatch.dump}"
cd "$REPO_DIR"

env_value() {  # read one variable from .env without sourcing it
  grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}
[[ -f .env ]] || { echo ".env not found in $REPO_DIR" >&2; exit 1; }
PGUSER="$(env_value POSTGRES_USER)"
PGDB="$(env_value POSTGRES_DB)"
[[ -n $PGUSER && -n $PGDB ]] || { echo "POSTGRES_USER / POSTGRES_DB missing in .env" >&2; exit 1; }

if ! docker compose ps --status running --services | grep -qx db; then
  echo "local db container is not running: docker compose up -d db" >&2
  exit 1
fi

echo "dumping database '$PGDB' from the local db container (port ${DB_PORT:-5433} on the host)..."
docker compose exec -T db pg_dump -U "$PGUSER" -d "$PGDB" --format=custom --no-owner --no-privileges \
  --file=/tmp/whymatch.dump
docker compose cp db:/tmp/whymatch.dump "$OUT"
docker compose exec -T db rm -f /tmp/whymatch.dump

jobs="$(docker compose exec -T db psql -U "$PGUSER" -d "$PGDB" -tAc \
  "SELECT count(*) FILTER (WHERE embedding IS NOT NULL) || ' of ' || count(*) FROM jobs" | tr -d '\r')"
echo "wrote $OUT ($(du -h "$OUT" | cut -f1)); jobs with embeddings: $jobs"
echo "next: scp it to the server and run: bash scripts/db_import.sh whymatch.dump"
