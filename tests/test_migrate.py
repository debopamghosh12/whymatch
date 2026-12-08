"""Offline tests for the migration runner (no database)."""

import re

import pytest

from app.migrate import DEFAULT_DIR, Migration, MigrationError, discover, main, plan


def _write(tmp_path, name, body="SELECT 1;"):
    (tmp_path / name).write_text(body, encoding="utf-8")


def test_discover_orders_by_version(tmp_path):
    _write(tmp_path, "010_later.sql")
    _write(tmp_path, "002_second.sql")
    _write(tmp_path, "001_first.sql")
    (tmp_path / "README.md").write_text("ignored")

    found = discover(tmp_path)

    assert [m.filename for m in found] == ["001_first.sql", "002_second.sql", "010_later.sql"]
    assert found[0].version == "001" and found[0].name == "first"


@pytest.mark.parametrize("bad", ["1_short.sql", "001-dash.sql", "001_Upper.sql", "abc_x.sql"])
def test_discover_rejects_bad_names(tmp_path, bad):
    _write(tmp_path, bad)
    with pytest.raises(MigrationError, match="bad migration filename"):
        discover(tmp_path)


def test_discover_rejects_duplicate_versions(tmp_path):
    _write(tmp_path, "001_a.sql")
    _write(tmp_path, "001_b.sql")
    with pytest.raises(MigrationError, match="duplicate migration version 001"):
        discover(tmp_path)


def test_discover_missing_dir(tmp_path):
    with pytest.raises(MigrationError, match="not found"):
        discover(tmp_path / "nope")


def _m(version, sql="SELECT 1;"):
    return Migration(version, "x", f"{version}_x.sql", sql)


def test_plan_returns_only_pending():
    migrations = [_m("001"), _m("002"), _m("003")]
    applied = {"001": migrations[0].checksum}
    assert [m.version for m in plan(migrations, applied)] == ["002", "003"]


def test_plan_up_to_date_is_empty():
    migrations = [_m("001"), _m("002")]
    assert plan(migrations, {m.version: m.checksum for m in migrations}) == []


def test_plan_rejects_edited_applied_migration():
    with pytest.raises(MigrationError, match="changed after it was applied"):
        plan([_m("001", "SELECT 2;")], {"001": _m("001", "SELECT 1;").checksum})


def test_plan_tolerates_applied_migration_without_file():
    assert plan([_m("002")], {"001": "abc"}) == [_m("002")]


def test_checksum_ignores_crlf():
    assert _m("001", "A;\r\nB;\r\n").checksum == _m("001", "A;\nB;\n").checksum


def test_main_reports_failure_without_traceback(tmp_path, capsys):
    _write(tmp_path, "bad.sql")
    assert main(["--dsn", "postgresql://unused", "--dir", str(tmp_path)]) == 1
    assert "bad migration filename" in capsys.readouterr().err


# --- static checks on the real migrations ---------------------------------

CREATE_RE = re.compile(
    r"\b(?:CREATE\s+(?:UNIQUE\s+)?(?:TABLE|INDEX|EXTENSION|SCHEMA)|ADD\s+COLUMN)\b(?!\s+IF\s+NOT\s+EXISTS)",
    re.I,
)


def test_repo_migrations_are_well_formed():
    found = discover(DEFAULT_DIR)
    assert [m.filename for m in found][:2] == ["001_jobs.sql", "002_ingest_runs.sql"]


@pytest.mark.parametrize("migration", discover(DEFAULT_DIR), ids=lambda m: m.filename)
def test_repo_migrations_use_if_not_exists(migration):
    offenders = CREATE_RE.findall(migration.sql)
    assert not offenders, f"{migration.filename}: CREATE without IF NOT EXISTS"
