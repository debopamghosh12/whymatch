#!/bin/sh
# Container entrypoint (Dockerfile): apply pending migrations, then run the command.
# Safe when several containers start together: the runner takes a Postgres advisory lock.
set -eu

case "${RUN_MIGRATIONS_ON_STARTUP:-false}" in
  true|True|TRUE|1|yes)
    echo "entrypoint: applying migrations"
    python -m app.migrate
    ;;
esac

exec "$@"
