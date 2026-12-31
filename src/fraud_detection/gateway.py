"""Fixed-upstream HTTP gateway for the single-session lab."""

from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

FORWARD = {
    "authorization",
    "content-type",
    "idempotency-key",
    "x-transaction-pin",
    "user-agent",
    "accept-language",
}
RETURN = {
    "content-type",
    "content-disposition",
    "retry-after",
    "www-authenticate",
    "x-wallet-cache",
    "x-frame-options",
}


def create_gateway(origin="http://wallet:8000"):
    target = httpx.URL(origin)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=httpx.Timeout(15, connect=3, pool=1),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.api_route("/{path:path}", methods=["GET", "HEAD", "POST", "DELETE", "PUT", "PATCH"])
    async def proxy(request: Request):
        headers = {"X-Request-ID": str(uuid4()), "Cache-Control": "no-store"}
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > 65536:
                return JSONResponse({"detail": "Request too large"}, 413, headers=headers)
            body.extend(chunk)
        path = request.scope["raw_path"]
        if path.startswith(b"//"):
            return JSONResponse({"detail": "Invalid path"}, 400, headers=headers)
        if request.scope["query_string"]:
            path += b"?" + request.scope["query_string"]
        try:
            upstream = await app.state.client.request(
                request.method,
                target.copy_with(raw_path=path),
                headers={k: v for k, v in request.headers.items() if k in FORWARD},
                content=bytes(body),
            )
        except httpx.TimeoutException:
            return JSONResponse({"detail": "Wallet timed out"}, 504, headers=headers)
        except httpx.HTTPError:
            return JSONResponse({"detail": "Wallet unavailable"}, 502, headers=headers)
        headers.update({k: v for k, v in upstream.headers.items() if k in RETURN})
        return Response(upstream.content, status_code=upstream.status_code, headers=headers)

    return app
