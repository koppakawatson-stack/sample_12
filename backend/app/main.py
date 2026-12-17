"""FastAPI application entrypoint with lifespan initialization, middleware, and exception handlers."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import AppContainer, build_app_container
from app.api.routes import advanced, analytics, chat, documents, health, sources
from app.core.config import Settings, get_settings
from app.core.exceptions import AssistantError
from app.core.logging import configure_logging
from app.schemas.common import ErrorResponse

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    container: AppContainer | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_container = container or build_app_container(cfg)
        app.state.container = active_container
        await active_container.db.init_models()
        async with active_container.db.session() as session:
            await active_container.document_service.sync_bm25_from_db(session)
        logger.info("%s v%s initialized.", cfg.app_name, cfg.app_version)
        yield
        await active_container.db.close()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Enterprise Autonomous Knowledge Assistant with Hybrid RAG, Reranking, Citations, and Guardrails",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        active_container: AppContainer | None = getattr(request.app.state, "container", None)
        if active_container is not None and request.url.path.startswith(cfg.api_prefix):
            if request.url.path != f"{cfg.api_prefix}/health":
                client_ip = request.client.host if request.client else "local"
                try:
                    active_container.rate_limiter.check(client_ip)
                except AssistantError as exc:
                    return JSONResponse(
                        status_code=exc.status_code,
                        content=ErrorResponse(
                            error_code=exc.error_code,
                            message=exc.message,
                        ).model_dump(),
                    )
        return await call_next(request)

    @app.exception_handler(AssistantError)
    async def assistant_error_handler(_request: Request, exc: AssistantError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code=exc.error_code,
                message=exc.message,
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error_code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal error occurred.",
            ).model_dump(),
        )

    prefix = cfg.api_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(documents.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(sources.router, prefix=prefix)
    app.include_router(analytics.router, prefix=prefix)
    app.include_router(advanced.router, prefix=prefix)

    return app


app = create_app()
