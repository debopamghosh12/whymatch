#!/usr/bin/env bash
# Nightly job on the server, run by cron at 01:30 IST (installed by scripts/server_setup.sh):
#   ingest -> embed -> queue the morning matches (scripts/nightly.py)
# Each step runs inside the running worker container. Output is appended to
# logs/nightly.log in the repo (rotated by /etc/logrotate.d/whymatch).
#
# By hand:  bash scripts/cron_nightly.sh
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${WHYMATCH_LOG_DIR:-$REPO_DIR/logs}"
LOG_FILE="$LOG_DIR/nightly.log"
PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
mkdir -p "$LOG_DIR"
exec >>"$LOG_FILE" 2>&1

log() { echo "$(date '+%Y-%m-%d %H:%M:%S %Z') $*"; }

# One run at a time (a slow ingest must not overlap the next night's).
exec 9>"$LOG_DIR/nightly.lock"
if ! flock -n 9; then
  log "another nightly run is still going; skipping"
  exit 0
fi

cd "$REPO_DIR"
compose() { docker compose -f docker-compose.prod.yml "$@"; }
in_worker() { compose exec -T worker "$@"; }

log "nightly start"
if ! compose ps --status running --services | grep -qx worker; then
  log "worker container is not running; start it with: docker compose -f docker-compose.prod.yml up -d"
  exit 1
fi

status=0
log "step 1/3: ingest"
# --skip-embed: embedding is its own step below. A non-zero exit means some boards
# failed; the rest were ingested, so carry on.
in_worker python scripts/ingest.py --skip-embed || { log "ingest reported failures (exit $?)"; status=1; }

log "step 2/3: embed"
in_worker python scripts/embed.py || { log "embed failed (exit $?)"; status=1; }

log "step 3/3: queue morning matches"
in_worker python scripts/nightly.py --skip-ingest || { log "nightly.py failed (exit $?)"; exit 1; }

log "nightly done (status $status)"
exit "$status"
