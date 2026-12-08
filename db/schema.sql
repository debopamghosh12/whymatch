-- Executed by the postgres image on first init only (empty data volume).
-- Extension only. All tables/indexes live in migrations/ and are applied by
-- `python -m app.migrate` (or on app startup when RUN_MIGRATIONS_ON_STARTUP=true).
CREATE EXTENSION IF NOT EXISTS vector;
