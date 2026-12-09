"""Deployment files (docker-compose.prod.yml, Dockerfile, scripts/*.sh, .env.prod.example).

Static checks plus shell syntax / behaviour checks where a POSIX bash is available. Offline:
nothing is built, started or downloaded.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.config import Settings

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ROOT / "docker-compose.prod.yml"
SCRIPTS = ["cron_nightly.sh", "server_setup.sh", "db_export.sh", "db_import.sh", "docker_entrypoint.sh"]
RAM_MB = 2048


def _bash() -> str | None:
    path = shutil.which("bash")
    # Windows: C:\Windows\System32\bash.exe is WSL, which can't take Windows paths
    if path is None or "system32" in path.lower():
        return None
    return path


needs_bash = pytest.mark.skipif(_bash() is None, reason="no POSIX bash on PATH")


def _mb(value: str) -> int:
    m = re.fullmatch(r"(\d+)([mg])", str(value).lower())
    assert m, f"unexpected memory value {value!r}"
    return int(m.group(1)) * (1024 if m.group(2) == "g" else 1)


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_services_and_commands(compose):
    services = compose["services"]
    assert set(services) == {"db", "bot", "worker"}
    assert services["db"]["image"] == "pgvector/pgvector:pg16"
    assert services["bot"]["command"] == ["python", "scripts/bot.py"]
    assert services["worker"]["command"] == ["python", "scripts/worker.py"]
    assert services["bot"]["environment"]["TELEGRAM_MODE"] == "polling"
    assert services["worker"]["environment"]["HF_HUB_OFFLINE"] == "1"
    for name in ("bot", "worker"):
        assert services[name]["build"] == "."
        assert services[name]["env_file"] == ".env"
        assert services[name]["depends_on"]["db"]["condition"] == "service_healthy"


def test_db_is_private_and_persistent(compose):
    db = compose["services"]["db"]
    assert "ports" not in db  # reachable only on the compose network
    assert any(v.startswith("pgdata:/var/lib/postgresql/data") for v in db["volumes"])
    assert "pgdata" in compose["volumes"]
    for svc in compose["services"].values():
        assert "ports" not in svc  # polling bot: nothing listens publicly


def test_restart_logging_and_memory_fit_the_instance(compose):
    total = 0
    for name, svc in compose["services"].items():
        assert svc["restart"] == "unless-stopped", name
        assert svc["logging"]["driver"] == "json-file"
        assert svc["logging"]["options"] == {"max-size": "10m", "max-file": "3"}
        mem, memswap = _mb(svc["mem_limit"]), _mb(svc["memswap_limit"])
        assert memswap >= mem, name
        assert memswap - mem <= 2048, name  # swap file is 2 GB
        total += mem
    assert total <= RAM_MB - 256, f"limits {total} MB leave no RAM for the OS"
    assert _mb(compose["services"]["worker"]["mem_limit"]) >= 1024  # model + nightly embed


def test_dockerfile_bakes_the_model_and_runs_offline():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert text.startswith("FROM python:3.12-slim")
    assert "download.pytorch.org/whl/cpu" in text
    download = text.index("SentenceTransformer(")
    offline = text.index("HF_HUB_OFFLINE=1")
    assert download < offline  # download at build time, offline afterwards
    for folder in ("app", "migrations", "prompts", "config", "scripts"):
        assert re.search(rf"^COPY .*\b{folder} \./{folder}$", text, re.M), folder
    assert 'ENTRYPOINT ["sh", "/code/scripts/docker_entrypoint.sh"]' in text


def test_dockerignore_keeps_secrets_and_dumps_out():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for pattern in (".env", ".env.*", "*.dump", "tests", "evals"):
        assert pattern in lines


def test_env_prod_example_lists_every_setting():
    text = (ROOT / ".env.prod.example").read_text(encoding="utf-8")
    keys = dict(re.findall(r"^([A-Z0-9_]+)=(.*)$", text, re.M))
    missing = [f.upper() for f in Settings.model_fields if f.upper() not in keys]
    assert not missing, f"missing in .env.prod.example: {missing}"
    for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "GROQ_API_KEY", "GEMINI_API_KEY",
                "TELEGRAM_BOT_TOKEN"):
        assert key in keys
    assert re.fullmatch(r"postgresql://[^@]+@db:5432/\w+", keys["DATABASE_URL"])
    assert keys["RUN_MIGRATIONS_ON_STARTUP"] == "true"
    assert keys["TELEGRAM_MODE"] == "polling"
    assert keys["LLM_PROVIDER"] == "groq"


def test_env_prod_example_is_tracked_but_real_env_files_are_not():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "!.env.prod.example" in gitignore
    assert ".env.*" in gitignore and "*.dump" in gitignore


def test_cron_entry_is_0130_ist_and_runs_the_three_steps():
    setup = (ROOT / "scripts" / "server_setup.sh").read_text(encoding="utf-8")
    assert "timedatectl set-timezone Asia/Kolkata" in setup
    assert re.search(r"^30 1 \* \* \* \$APP_USER /bin/bash \$REPO_DIR/scripts/cron_nightly\.sh$", setup, re.M)
    nightly = (ROOT / "scripts" / "cron_nightly.sh").read_text(encoding="utf-8")
    steps = [nightly.index(s) for s in ("scripts/ingest.py --skip-embed", "scripts/embed.py",
                                        "scripts/nightly.py --skip-ingest")]
    assert steps == sorted(steps)
    assert "exec -T worker" in nightly and "nightly.log" in nightly and "flock -n" in nightly


def test_server_setup_covers_docker_swap_and_upgrades():
    setup = (ROOT / "scripts" / "server_setup.sh").read_text(encoding="utf-8")
    for needle in ("docker-compose-plugin", "fallocate", "mkswap", "/etc/fstab", "unattended-upgrades",
                   'Unattended-Upgrade "1"', "usermod -aG docker"):
        assert needle in setup, needle
    # idempotent guards: nothing re-created when already there
    assert "docker compose version" in setup and "swapon --show" in setup and 'grep -q "^$SWAP_FILE "' in setup


def test_import_reuses_embeddings_via_custom_format_restore():
    export = (ROOT / "scripts" / "db_export.sh").read_text(encoding="utf-8")
    imp = (ROOT / "scripts" / "db_import.sh").read_text(encoding="utf-8")
    assert "--format=custom" in export and "whymatch.dump" in export
    assert "pg_restore" in imp and "docker-compose.prod.yml" in imp
    assert "embed" not in re.sub(r"#.*", "", imp).replace("embedding", "")  # never re-embeds


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_use_lf_line_endings(name):
    assert b"\r\n" not in (ROOT / "scripts" / name).read_bytes()


def test_gitattributes_forces_lf_for_shell_scripts():
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")


@needs_bash
@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_parse(name):
    result = subprocess.run([_bash(), "-n", f"scripts/{name}"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@needs_bash
@pytest.mark.parametrize("flag,migrated", [("true", True), ("false", False)])
def test_entrypoint_migrates_only_when_asked(tmp_path, flag, migrated):
    calls = tmp_path / "calls.txt"
    fake_python = tmp_path / "python"
    fake_python.write_bytes(f'#!/bin/sh\necho "$*" >> "{calls.as_posix()}"\n'.encode())
    fake_python.chmod(0o755)
    env = {**os.environ, "RUN_MIGRATIONS_ON_STARTUP": flag}
    script = f'PATH="$(cygpath -u "{tmp_path}" 2>/dev/null || echo "{tmp_path.as_posix()}"):$PATH"; ' \
             f'sh scripts/docker_entrypoint.sh python scripts/worker.py'
    result = subprocess.run([_bash(), "-c", script], cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = calls.read_text().splitlines()
    assert lines == (["-m app.migrate", "scripts/worker.py"] if migrated else ["scripts/worker.py"])
