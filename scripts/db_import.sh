#!/usr/bin/env bash
# On the server: restore whymatch.dump (from scripts/db_export.sh) into the prod db container.
#   bash scripts/db_import.sh [whymatch.dump] [--yes]
# REPLACES the prod database. bot and worker are stopped during the restore and started
# again after. Embeddings come with the jobs table and are reused: embed.py only embeds
# jobs whose stored model tag differs from the current one, and the tag is in the dump.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DUMP="whymatch.dump"
YES=0
for arg in "$@"; do
  case "$arg" in
    --yes|-y) YES=1 ;;
    *) DUMP="$arg" ;;
  esac
done
DUMP="$(cd "$(dirname "$DUMP")" && pwd)/$(basename "$DUMP")"
cd "$REPO_DIR"
[[ -f $DUMP ]] || { echo "dump not found: $DUMP" >&2; exit 1; }
[[ -f .env ]] || { echo ".env not found in $REPO_DIR" >&2; exit 1; }

env_value() {  # read one variable from .env without sourcing it
  grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d '\r' | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
}
PGUSER="$(env_value POSTGRES_USER)"
PGDB="$(env_value POSTGRES_DB)"
[[ -n $PGUSER && -n $PGDB ]] || { echo "POSTGRES_USER / POSTGRES_DB missing in .env" >&2; exit 1; }

compose() { docker compose -f docker-compose.prod.yml "$@"; }

if [[ $YES -ne 1 ]]; then
  read -r -p "This replaces the prod database '$PGDB' with $(basename "$DUMP"). Type yes to go on: " answer
  [[ $answer == yes ]] || { echo "aborted"; exit 1; }
fi

echo "==> starting db"
compose up -d db
for _ in $(seq 1 60); do
  compose exec -T db pg_isready -U "$PGUSER" -d postgres >/dev/null 2>&1 && break
  sleep 2
done

echo "==> stopping bot and worker"
compose stop bot worker >/dev/null 2>&1 || true

echo "==> recreating database '$PGDB'"
compose exec -T db dropdb -U "$PGUSER" --if-exists --force "$PGDB"
compose exec -T db createdb -U "$PGUSER" "$PGDB"

echo "==> restoring (rebuilds indexes, may take a few minutes)"
compose cp "$DUMP" db:/tmp/whymatch.dump
compose exec -T db pg_restore -U "$PGUSER" -d "$PGDB" --no-owner --no-privileges --exit-on-error \
  /tmp/whymatch.dump
compose exec -T db rm -f /tmp/whymatch.dump

psql() { compose exec -T db psql -U "$PGUSER" -d "$PGDB" -tAc "$1"; }
echo "==> restored: $(psql "SELECT count(*) FROM jobs") jobs," \
  "$(psql "SELECT count(*) FROM jobs WHERE embedding IS NOT NULL") with embeddings," \
  "$(psql "SELECT count(*) FROM schema_migrations") migrations applied"

echo "==> starting bot and worker"
compose up -d bot worker
echo "done. Check: docker compose -f docker-compose.prod.yml logs -f --tail 50 worker"
