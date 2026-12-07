"""A local web server for the agent: the page, plus a small JSON API. A conversation is a session: each tab
keeps its own session id, and the server keeps no conversation of its own.

    POST   /api/sessions          → {session_id, created_at, updated_at}     a new, empty session (the server mints the id)
    GET    /api/sessions/{id}     → the session: times, its runs, every item  (404 if there's none)
    DELETE /api/sessions/{id}     → {deleted: true|false}
    POST   /api/chat  {"message": "...", "session_id": "..."}  → {"output", "spans", "steps", "session_id"}
           no session_id → a one-off run: no history, nothing kept
           an unknown session_id → 404 (deleted, or lost in a restart): sessions are made by POST /api/sessions only
"""
from collections import defaultdict
import asyncio
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from agent import Agent, ListTracer, set_tracer

from .timeline import span_json, to_json

STATIC = Path(__file__).resolve().parent / "static"


def build_app(agent: Agent, tracer: ListTracer | None = None) -> Starlette:
    """tracer None → a new ListTracer, set as the process's tracer: the page reads each question's spans from it.
    Sessions live in agent.session_manager; swapping that manager changes nothing here."""
    tracer = tracer or set_tracer(ListTracer())
    sessions = agent.session_manager
    locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)   # one question at a time per session; tabs run in parallel

    def times(s) -> dict:
        return {"session_id": s.session_id, "created_at": s.created_at.isoformat(), "updated_at": s.updated_at.isoformat()}

    async def page(request: Request):
        return FileResponse(STATIC / "index.html")

    async def create(request: Request):
        return JSONResponse(times(await sessions.create()), status_code=201)

    async def read(request: Request):
        s = await sessions.get(request.path_params["session_id"])
        if s is None:
            return JSONResponse({"error": "no such session"}, status_code=404)
        return JSONResponse({**times(s), "user_id": s.user_id, "runs": s.runs(), "state_keys": sorted(s.state),
                             "items": [to_json(i.model_dump(mode="json")) for i in s.items]})

    async def delete(request: Request):
        session_id = request.path_params["session_id"]
        async with locks[session_id]:                             # not while a question is running in it
            deleted = await sessions.delete(session_id)
        locks.pop(session_id, None)
        return JSONResponse({"deleted": deleted})

    async def chat(request: Request):
        body = await request.json()
        message = (body.get("message") or "").strip()
        session_id = body.get("session_id") or None
        if not message:
            return JSONResponse({"error": "empty message"}, status_code=400)
        try:
            if session_id:
                async with locks[session_id]:
                    if await sessions.get(session_id) is None:    # checked under the lock: a delete can't slip in
                        return JSONResponse({"error": "no such session", "session_id": session_id}, status_code=404)
                    result = await agent.run(message, session_id=session_id)
            else:
                result = await agent.run(message)                 # one-off: nothing to protect, nothing kept
        except Exception as e:                                    # e.g. an MCP server that won't start
            return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
        spans = tracer.take(result.trace_id)                      # this question's spans, and the tracer forgets them
        root = next((s.span_id for s in spans if s.parent_id is None), None)
        steps = sum(1 for s in spans if s.operation == "chat" and s.parent_id == root)   # not the summariser's
        return JSONResponse({"output": to_json(result.output), "steps": steps, "session_id": result.session_id,
                             "spans": [span_json(s) for s in spans]})

    return Starlette(routes=[
        Route("/", page),
        Route("/api/sessions", create, methods=["POST"]),
        Route("/api/sessions/{session_id}", read, methods=["GET"]),
        Route("/api/sessions/{session_id}", delete, methods=["DELETE"]),
        Route("/api/chat", chat, methods=["POST"]),
    ])


async def serve(agent: Agent, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Run the server inside the caller's event loop (main.py is already async)."""
    print(f"Agent web UI on http://{host}:{port}  (Ctrl-C to stop)")
    config = uvicorn.Config(build_app(agent), host=host, port=port, log_level="warning")
    await uvicorn.Server(config).serve()
