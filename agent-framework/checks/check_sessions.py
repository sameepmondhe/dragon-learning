"""Sessions: the done-when checks.   python -m checks.check_sessions

Po's spec (2026-12-02): a run belongs to a session; the server mints a uuid on create; CRUD (create · get · update ·
delete), update stamping the last-updated time; in memory for now. Design: each tab keeps its id in sessionStorage;
a one-off toggle sends no id; a lock per session. O1–O2 run offline; S1–S4 go through the web API to the live model;
S5 (a store that survives a restart) is deferred at Po's call, so it reports as not met.

Revision (Po, after review 1): fix a provider failure crashing a session's second run (R1), delete racing a queued
chat (R3: the chat checks the session under its lock, so an unknown id is a 404, never re-created), and a message
sent before the page has its session (R6: the page awaits it; a browser-only fix, not checked here). Later: the lost
update across processes, and session ownership.
"""
import asyncio
from types import SimpleNamespace as NS

import httpx

import agent.llm as llm_module
from agent import Agent, InMemorySessionManager, LlmClient, Message, RunRecord, set_tracer, ListTracer
from main import Answer, build_agent
from web.server import build_app


def check(n, name: str, ok: bool | None, detail: str = "") -> None:
    mark = "⬜" if ok is None else "🟩" if ok else "🟥"
    print(f"{mark} {n} · {name}" + (f"\n     {detail}" if detail else ""))


async def offline() -> None:
    m = InMemorySessionManager()
    s = await m.create(user_id="po")
    dup = False
    try:
        await m.create(s.session_id)
    except ValueError:
        dup = True
    missing = await m.get("nope")
    deleted, again = await m.delete(s.session_id), await m.delete(s.session_id)
    check("O1", "CRUD: a uuid on create, a duplicate id refused, get → None when missing, delete once",
          len(s.session_id) == 36 and dup and missing is None and deleted and not again)

    s = await m.get_or_create("o2")
    record = RunRecord.in_session(s)
    record.add(Message(execution_id=record.execution_id, author="user", content="hi"))
    before = len((await m.get("o2")).items)                     # added to the run, not yet saved
    first = (await m.get("o2")).updated_at
    await m.update(s)
    after = await m.get("o2")
    check("O2", "a run's items reach the store only on update, and update moves updated_at",
          before == 0 and len(after.items) == 1 and after.updated_at > first,
          f"stored before update: {before} · after: {len(after.items)}")


async def revision() -> None:
    real = llm_module.litellm.acompletion
    calls = []

    async def first_ok_then_down(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            return NS(id="r", model="fake", usage=NS(prompt_tokens=10, completion_tokens=2),
                      choices=[NS(message=NS(content="Hi Alice.", tool_calls=None), finish_reason="stop")])
        raise RuntimeError("provider down")

    llm_module.litellm.acompletion = first_ok_then_down
    try:
        agent = Agent(model=LlmClient(model="fake", retries=0))
        await agent.run("Hi, I'm Alice.", session_id="r1")
        try:
            second = await agent.run("What's my name?", session_id="r1")
            crashed, output = None, second.output
        except Exception as e:
            crashed, output = f"{type(e).__name__}: {e}", None
        stored = await agent.session_manager.get("r1")
    finally:
        llm_module.litellm.acompletion = real
    last = stored.items[-1]
    check("R1", "a provider failure in a session's second run is an error reply in that run, not a crash",
          crashed is None and last.content.startswith("Error:") and last.execution_id == stored.runs()[-1]
          and len(stored.runs()) == 2, crashed or f"last item: {last.content[:50]!r}")

    gate = asyncio.Event()

    class SlowAgent(Agent):                                    # holds its run open until the gate opens
        async def run(self, question, record=None, session_id=None):
            await gate.wait()
            return await super().run(question, record, session_id)

    llm_module.litellm.acompletion = first_ok_then_down
    calls.clear()
    try:
        slow = SlowAgent(model=LlmClient(model="fake", retries=0))
        app = build_app(slow, set_tracer(ListTracer()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://lab") as web:
            sid = (await web.post("/api/sessions")).json()["session_id"]
            a = asyncio.create_task(web.post("/api/chat", json={"message": "one", "session_id": sid}))
            await asyncio.sleep(0.05)                          # A holds the session's lock
            d = asyncio.create_task(web.delete(f"/api/sessions/{sid}"))
            await asyncio.sleep(0.05)                          # the delete queues behind A
            b = asyncio.create_task(web.post("/api/chat", json={"message": "two", "session_id": sid}))
            await asyncio.sleep(0.05)                          # and B behind the delete, on the same lock
            gate.set()
            ra, rb, rd = await a, await b, await d
            after = (await web.get(f"/api/sessions/{sid}")).status_code
            unknown = (await web.post("/api/chat", json={"message": "hi", "session_id": "1"})).status_code
    finally:
        llm_module.litellm.acompletion = real
    check("R3", "delete vs queued chats: one runs at a time, a deleted session stays deleted, unknown ids are 404",
          ra.status_code == 200 and rd.json()["deleted"] and rb.status_code == 404 and after == 404 and unknown == 404
          and not await slow.session_manager.get("1"),
          f"A {ra.status_code} · B {rb.status_code} · delete {rd.json()} · GET after {after} · chat to '1' {unknown}")


def text(output) -> str:
    return (output.get("answer", "") if isinstance(output, dict) else str(output or "")).lower()


async def live() -> None:
    agent = build_agent(output_type=Answer)
    app = build_app(agent, set_tracer(ListTracer()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://lab", timeout=300) as web:
        async def ask(message, session_id=None):
            body = {"message": message} | ({"session_id": session_id} if session_id else {})
            r = await web.post("/api/chat", json=body)
            return r.json()

        a = (await web.post("/api/sessions")).json()["session_id"]
        b = (await web.post("/api/sessions")).json()["session_id"]
        await ask("Hi! My name is Alice and I'm a software engineer.", a)
        created_after_1 = (await web.get(f"/api/sessions/{a}")).json()
        r = await ask("What's my name and what do I do?", a)
        check("S1", "same session: the second answer knows the first (name and job)",
              "alice" in text(r["output"]) and "engineer" in text(r["output"]), f"→ {text(r['output'])!r}")

        rb = await ask("What's my name?", b)
        check("S2", "another session (another tab) doesn't see it", "alice" not in text(rb["output"]),
              f"→ {text(rb['output'])!r}")

        count = len(agent.session_manager._sessions)
        r1 = await ask("What's my name?")
        check("S3", "no session id: a one-off, no history, nothing stored",
              "alice" not in text(r1["output"]) and r1["session_id"] is None
              and len(agent.session_manager._sessions) == count, f"→ {text(r1['output'])!r}")

        s = (await web.get(f"/api/sessions/{a}")).json()
        users = [i["content"] for i in s["items"] if i["type"] == "message" and i["author"] == "user"]
        check("S4", "the session holds every run's items, with created and last-updated times",
              len(s["runs"]) == 2 and len(users) == 2 and s["created_at"] < created_after_1["updated_at"] < s["updated_at"],
              f"runs {len(s['runs'])} · items {len(s['items'])} · created {s['created_at']} · updated {s['updated_at']}")

        gone = (await web.delete(f"/api/sessions/{a}")).json()["deleted"]
        check("S4+", "delete: the session is gone", gone and (await web.get(f"/api/sessions/{a}")).status_code == 404)

    check("S5", "a store that survives a restart, no change to the agent", None,
          "deferred at Po's call (Postgres or Mongo to evaluate): the manager is the seam, Agent(session_manager=…)")


async def main():
    await offline()
    await revision()
    await live()


if __name__ == "__main__":
    asyncio.run(main())
