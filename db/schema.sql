-- Executed by the postgres image on first init only (empty data volume).
-- Tables are added alongside the features that use them.
CREATE EXTENSION IF NOT EXISTS vector;
