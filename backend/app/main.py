"""FastAPI application factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

from app.config import Settings
from app.context import load_context
from app.routers import health, meta, models, results, simulations, training


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the trained model and saved results once, before serving requests.
        app.state.ctx = load_context(settings)
        yield

    app = FastAPI(
        title="ScaleMind API",
        description="Reinforcement-learning cloud autoscaling: simulate, train and benchmark.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["*"],
    )
    for module in (health, meta, models, results, simulations, training):
        app.include_router(module.router)
    return app


app = create_app()
