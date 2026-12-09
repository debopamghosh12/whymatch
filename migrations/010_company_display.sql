-- Display name for the company ("Hevodata" -> "Hevo Data", "Rubrik Job Board" -> "Rubrik").
-- jobs.company is kept as the source gave it (it is part of content_hash).
-- Filled by refresh_derived (every ingest, and scripts/backfill.py); see app/ingest/companies.py.

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS company_display TEXT;
