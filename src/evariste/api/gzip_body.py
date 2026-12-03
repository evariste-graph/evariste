"""Requests sent with ``Content-Encoding: gzip`` reach the routes unpacked.

A scan upload with file text is ~10 MB of JSON and ~1 MB gzipped; the
bridge re-uploads on every save, so it sends the small one.
"""

from __future__ import annotations

import zlib
from typing import Any, Awaitable, Callable, Dict, List

from starlette.responses import JSONResponse

MAX_COMPRESSED = 64 * 1024 * 1024
MAX_UNPACKED = 256 * 1024 * 1024  # a zip bomb stops here

Scope = Dict[str, Any]
Receive = Callable[[], Awaitable[Dict[str, Any]]]
Send = Callable[[Dict[str, Any]], Awaitable[None]]


class GzipRequestMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers: List[tuple] = list(scope.get("headers") or [])
        encoding = next((v for k, v in headers if k == b"content-encoding"), b"")
        if encoding.strip().lower() != b"gzip":
            await self.app(scope, receive, send)
            return
        packed = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            packed += message.get("body", b"")
            if len(packed) > MAX_COMPRESSED:
                await JSONResponse({"detail": "body_too_large"}, status_code=413)(scope, receive, send)
                return
            if not message.get("more_body"):
                break
        inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        try:
            body = inflate.decompress(bytes(packed), MAX_UNPACKED)
        except zlib.error:
            await JSONResponse({"detail": "bad_gzip_body"}, status_code=400)(scope, receive, send)
            return
        if inflate.unconsumed_tail:
            await JSONResponse({"detail": "body_too_large"}, status_code=413)(scope, receive, send)
            return
        scope = dict(scope)
        scope["headers"] = [(k, v) for k, v in headers
                            if k not in (b"content-encoding", b"content-length")]
        scope["headers"].append((b"content-length", str(len(body)).encode()))
        sent = False

        async def unpacked() -> Dict[str, Any]:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}

        await self.app(scope, unpacked, send)
