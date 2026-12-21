"""FastAPI app of the v2 API (design: docs/v2/api.md).

Run with: uv run uvicorn renardo_loop_agent.api.app:app --workers 1

Importing renardo_loop_agent.api imports the package first, which loads .env before LangChain /
LangGraph are imported (LangSmith reads its variables once). Routers of later steps are added to
`api_router`; all of them live under /api/v1. create_app() fails at startup without JWT_SECRET.
"""

from __future__ import annotations

from fastapi import APIRouter, FastAPI

from renardo_loop_agent.api import auth as jwt_auth
from renardo_loop_agent.api.errors import register_error_handlers
from renardo_loop_agent.api.routers import arrangement as arrangement_router
from renardo_loop_agent.api.routers import auth as auth_router
from renardo_loop_agent.api.routers import chat as chat_router
from renardo_loop_agent.api.routers import config as config_router
from renardo_loop_agent.api.routers import playback as playback_router
from renardo_loop_agent.api.routers import sessions as sessions_router

API_PREFIX = "/api/v1"
TITLE = "Renardo Loop Agent API"

api_router = APIRouter(prefix=API_PREFIX)
api_router.include_router(auth_router.router)
api_router.include_router(config_router.router)
api_router.include_router(sessions_router.router)
api_router.include_router(chat_router.router)
api_router.include_router(arrangement_router.router)
api_router.include_router(playback_router.router)


@api_router.get("/health")
def health() -> dict[str, str]:
    """Liveness check: the process is up (no DB, no Renardo)."""
    return {"status": "ok"}


def create_app() -> FastAPI:
    jwt_auth.require_jwt_secret()  # Fail fast: no login cookie can be signed without it
    app = FastAPI(
        title=TITLE,
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url=f"{API_PREFIX}/docs",
        redoc_url=None,
    )
    register_error_handlers(app)
    app.include_router(api_router)
    return app


app = create_app()
