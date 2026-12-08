import logging
from collections.abc import Callable

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse

from app import db

logger = logging.getLogger(__name__)


def get_db_ping() -> Callable[[], None]:
    """Dependency so tests can swap in a fake DB check."""
    return db.ping


def create_app() -> FastAPI:
    app = FastAPI(title="WhyMatch")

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
