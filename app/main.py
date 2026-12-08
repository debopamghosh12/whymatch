import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse

from app import db
from app.api.match import router as match_router
from app.api.search import router as search_router
from app.config import get_settings
from app.migrate import migrate as run_migrations

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    if settings.run_migrations_on_startup:
        # Fail startup rather than serve against an outdated schema.
        applied = run_migrations(settings.database_url)
        logger.info("startup migrations applied: %s", applied or "none")
    yield


def get_db_ping() -> Callable[[], None]:
    """Dependency so tests can swap in a fake DB check."""
    return db.ping


def create_app() -> FastAPI:
    app = FastAPI(title="WhyMatch", lifespan=lifespan)
    app.include_router(search_router)
    app.include_router(match_router)

    @app.get("/health")
    def health(ping: Callable[[], None] = Depends(get_db_ping)) -> JSONResponse:
        try:
            ping()
        except Exception:
            logger.exception("health check: database unreachable")
            return JSONResponse(status_code=503, content={"status": "degraded", "db": "error"})
        return JSONResponse(status_code=200, content={"status": "ok", "db": "ok"})

    return app


app = create_app()
