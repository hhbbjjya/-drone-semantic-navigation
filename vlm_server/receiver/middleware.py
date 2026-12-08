"""Pure ASGI middleware that stamps ``t2_headers_wall_ms`` (PROTOCOL.md 2.2).

The ASGI server calls the application as soon as the request line and headers have
been parsed, before any body bytes are consumed, so the first line of this callable is
the earliest point the application can observe. It wraps the FastAPI app from the
outside (no Starlette middleware stack in front of it) and writes into
``scope["state"]``, which Starlette exposes as ``request.state``.
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, MutableMapping

from dsn_protocol.timing import wall_ms

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

STATE_KEY = "t2_headers_wall_ms"


class T2HeadersMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            t = wall_ms()
            state = scope.get("state")
            if state is None:
                state = {}
                scope["state"] = state
            state[STATE_KEY] = t
        await self.app(scope, receive, send)
