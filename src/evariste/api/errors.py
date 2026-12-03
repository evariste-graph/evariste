"""Map service-layer errors to HTTP responses."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from evariste.services.errors import ServiceError


def install_error_handlers(app: FastAPI) -> None:
    """Answer a :class:`ServiceError` with its status and the same
    ``{"detail": ...}`` body FastAPI uses for ``HTTPException``."""

    @app.exception_handler(ServiceError)
    async def _service_error(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
